#include "qwen3_tts_runtime.h"

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

namespace {

#ifdef _WIN32
std::string wide_to_utf8(const wchar_t* text) {
    if (!text) return {};
    const int needed = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) return {};
    std::string out(static_cast<size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text, -1, out.data(), needed, nullptr, nullptr);
    return out;
}

std::vector<std::string> windows_command_line_utf8_args(int fallback_argc, char** fallback_argv) {
    int wide_argc = 0;
    LPWSTR* wide_argv = CommandLineToArgvW(GetCommandLineW(), &wide_argc);
    if (!wide_argv || wide_argc <= 0) {
        std::vector<std::string> out;
        out.reserve(static_cast<size_t>(std::max(0, fallback_argc)));
        for (int i = 0; i < fallback_argc; ++i) {
            out.emplace_back(fallback_argv[i] ? fallback_argv[i] : "");
        }
        return out;
    }

    std::vector<std::string> out;
    out.reserve(static_cast<size_t>(wide_argc));
    for (int i = 0; i < wide_argc; ++i) {
        out.push_back(wide_to_utf8(wide_argv[i]));
    }
    LocalFree(wide_argv);
    return out;
}
#endif

struct Args {
    std::string model;
    std::string mode = "voice_clone";
    std::string profile;
    std::string text;
    std::string ref_audio;
    std::string ref_text;
    std::string speaker_id;
    std::string voice_prompt;
    std::string replay_codes;
    std::string replay_speaker_embedding;
    std::string replay_tokenizer_encoder_latent;
    std::string replay_talker_prefill;
    std::string replay_code_predictor;
    std::string replay_talker_generation;
    std::string report_json;
    std::string output = "qwen3_tts_out.wav";
    int threads = 0;
    int max_new_tokens = 2048;
    int top_k = 50;
    float top_p = 1.0f;
    float temperature = 0.9f;
    bool dry_run = false;
    bool no_trim_reference = false;
    bool use_vulkan = false;
    bool streaming = false;
};

void usage(const char* argv0) {
    std::cerr
        << "Usage: " << argv0 << " --model <dir> [--profile <name|alias|auto>] --text <text> --ref-audio <wav> --ref-text <text> --output <wav>\n"
        << "       " << argv0 << " --model <dir> --replay-codes <codes.json> --output <wav>\n"
        << "       " << argv0 << " --model <dir> --replay-speaker-embedding <speaker.bin> [--report-json <report.json>]\n"
        << "       " << argv0 << " --model <dir> --replay-tokenizer-encoder-latent <latent.bin> [--report-json <report.json>]\n"
        << "       " << argv0 << " --model <dir> --replay-talker-prefill <prefill.bin> [--report-json <report.json>]\n"
        << "       " << argv0 << " --model <dir> --replay-code-predictor <codepred.bin> [--report-json <report.json>]\n"
        << "       " << argv0 << " --model <dir> --replay-talker-generation <talker-gen.bin> --output <wav> [--report-json <report.json>]\n"
        << "       " << argv0 << " --model <dir> --dry-run\n"
        << "Options:\n"
        << "  --mode, --tts-mode <mode> selects voice_clone/custom_voice/voice_design/streaming (default: voice_clone)\n"
        << "  --profile <name|alias|auto> optionally overrides the runtime profile; omit it for default/auto selection.\n"
        << "                               Generic aliases such as raw_general and default are accepted when unambiguous.\n"
        << "  --speaker-id <id> and --voice-prompt <text> are future CustomVoice/VoiceDesign inputs.\n";
}

bool need_value(int i, int argc, const std::string& opt) {
    if (i + 1 < argc) return true;
    std::cerr << "Missing value for " << opt << "\n";
    return false;
}

bool parse_args(int argc, char** argv, Args& args) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            usage(argv[0]);
            return false;
        } else if (a == "--model") {
            if (!need_value(i, argc, a)) return false;
            args.model = argv[++i];
        } else if (a == "--profile" || a == "--tts-profile") {
            if (!need_value(i, argc, a)) return false;
            args.profile = argv[++i];
        } else if (a == "--mode" || a == "--tts-mode") {
            if (!need_value(i, argc, a)) return false;
            args.mode = argv[++i];
        } else if (a == "--text") {
            if (!need_value(i, argc, a)) return false;
            args.text = argv[++i];
        } else if (a == "--ref-audio") {
            if (!need_value(i, argc, a)) return false;
            args.ref_audio = argv[++i];
        } else if (a == "--ref-text") {
            if (!need_value(i, argc, a)) return false;
            args.ref_text = argv[++i];
        } else if (a == "--speaker-id") {
            if (!need_value(i, argc, a)) return false;
            args.speaker_id = argv[++i];
        } else if (a == "--voice-prompt" || a == "--style-prompt") {
            if (!need_value(i, argc, a)) return false;
            args.voice_prompt = argv[++i];
        } else if (a == "--replay-codes") {
            if (!need_value(i, argc, a)) return false;
            args.replay_codes = argv[++i];
        } else if (a == "--replay-speaker-embedding") {
            if (!need_value(i, argc, a)) return false;
            args.replay_speaker_embedding = argv[++i];
        } else if (a == "--replay-tokenizer-encoder-latent") {
            if (!need_value(i, argc, a)) return false;
            args.replay_tokenizer_encoder_latent = argv[++i];
        } else if (a == "--replay-talker-prefill") {
            if (!need_value(i, argc, a)) return false;
            args.replay_talker_prefill = argv[++i];
        } else if (a == "--replay-code-predictor") {
            if (!need_value(i, argc, a)) return false;
            args.replay_code_predictor = argv[++i];
        } else if (a == "--replay-talker-generation") {
            if (!need_value(i, argc, a)) return false;
            args.replay_talker_generation = argv[++i];
        } else if (a == "--report-json") {
            if (!need_value(i, argc, a)) return false;
            args.report_json = argv[++i];
        } else if (a == "--output" || a == "--out" || a == "--out-wav") {
            if (!need_value(i, argc, a)) return false;
            args.output = argv[++i];
        } else if (a == "--threads") {
            if (!need_value(i, argc, a)) return false;
            args.threads = std::atoi(argv[++i]);
        } else if (a == "--max-new-tokens") {
            if (!need_value(i, argc, a)) return false;
            args.max_new_tokens = std::atoi(argv[++i]);
        } else if (a == "--top-k") {
            if (!need_value(i, argc, a)) return false;
            args.top_k = std::atoi(argv[++i]);
        } else if (a == "--top-p") {
            if (!need_value(i, argc, a)) return false;
            args.top_p = std::stof(argv[++i]);
        } else if (a == "--temperature") {
            if (!need_value(i, argc, a)) return false;
            args.temperature = std::stof(argv[++i]);
        } else if (a == "--dump") {
            if (!need_value(i, argc, a)) return false;
            ++i;
        } else if (a == "--dry-run") {
            args.dry_run = true;
        } else if (a == "--no-trim-reference") {
            args.no_trim_reference = true;
        } else if (a == "--vulkan" || a == "--use-vulkan") {
            args.use_vulkan = true;
        } else if (a == "--streaming") {
            args.streaming = true;
            args.mode = "streaming";
        } else if (a == "--seed" || a == "--language") {
            if (!need_value(i, argc, a)) return false;
            ++i;
        } else {
            std::cerr << "Unknown option: " << a << "\n";
            return false;
        }
    }
    return true;
}

bool has_replay_mode(const Args& args) {
    return !args.replay_codes.empty() ||
           !args.replay_speaker_embedding.empty() ||
           !args.replay_tokenizer_encoder_latent.empty() ||
           !args.replay_talker_prefill.empty() ||
           !args.replay_code_predictor.empty() ||
           !args.replay_talker_generation.empty();
}

bool is_voice_clone_mode(const std::string& mode) {
    return mode.empty() ||
           mode == "voice_clone" ||
           mode == "voice-clone" ||
           mode == "clone" ||
           mode == "voice_clone_raw";
}

bool write_text_file(const std::string& path, const std::string& content) {
    if (path.empty()) {
        return false;
    }
    std::error_code ec;
    const std::filesystem::path file_path(path);
    const std::filesystem::path parent = file_path.parent_path();
    if (!parent.empty() && !std::filesystem::exists(parent, ec)) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            return false;
        }
    }
    std::ofstream out(path);
    if (!out.is_open()) {
        return false;
    }
    out << content << "\n";
    return out.good();
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    std::vector<std::string> utf8_args = windows_command_line_utf8_args(argc, argv);
    std::vector<char*> utf8_argv;
    utf8_argv.reserve(utf8_args.size());
    for (std::string& arg : utf8_args) {
        utf8_argv.push_back(arg.data());
    }
    argc = static_cast<int>(utf8_argv.size());
    argv = utf8_argv.data();
#endif

    Args args;
    if (!parse_args(argc, argv, args) || args.model.empty()) {
        usage(argv[0]);
        return 1;
    }

    try {
        std::string profile = args.profile;
        const bool auto_profile = profile.empty() || profile == "auto";
        if (auto_profile && is_voice_clone_mode(args.mode) && !args.streaming &&
            !args.dry_run && !has_replay_mode(args) && !args.ref_audio.empty()) {
            WavAudioInfo ref_audio;
            if (read_wav_info(args.ref_audio, ref_audio)) {
                Qwen3TTSProfileSelection selection = select_qwen3_tts_profile_for_input(
                    args.model,
                    static_cast<int>(ref_audio.sample_count),
                    args.max_new_tokens,
                    "auto");
                if (selection.selected && !selection.profile_name.empty()) {
                    profile = selection.profile_name;
                    std::cerr << "Auto-selected TTS profile: " << profile
                              << " (" << selection.reason
                              << ", ref_samples=" << selection.reference_sample_count
                              << ", ref_frames=" << selection.estimated_reference_frames
                              << ", room=" << selection.selected_generation_room << ")\n";
                } else if (!selection.reason.empty()) {
                    std::cerr << "TTS profile auto-selection note: " << selection.reason << "\n";
                }
            }
        }

        ncnn_qwen3_tts model(args.model, args.use_vulkan, args.threads, 0, profile, args.dry_run);
        if (!model.ok()) {
            std::cerr << model.runtime_report() << "\n";
            return 2;
        }
        if (args.dry_run) {
            std::cout << model.runtime_report() << "\n";
            return 0;
        }

        if (!args.replay_codes.empty()) {
            auto out = model.decode_replay_codes_json(args.replay_codes, !args.no_trim_reference);
            if (out.pcm_f32.empty()) {
                std::cerr << "Replay decode produced no waveform.\n";
                return 3;
            }
            if (!write_wav_f32(args.output, out.pcm_f32, out.sample_rate)) {
                std::cerr << "Failed to write wav: " << args.output << "\n";
                return 4;
            }
            std::cout << "Replay wav saved: " << args.output << "\n";
            return 0;
        }

        if (!args.replay_speaker_embedding.empty()) {
            const std::string report = model.replay_speaker_embedding_binary(args.replay_speaker_embedding);
            if (!args.report_json.empty()) {
                if (!write_text_file(args.report_json, report)) {
                    std::cerr << "Failed to write report json: " << args.report_json << "\n";
                    return 4;
                }
            }
            std::cout << report << "\n";
            return 0;
        }

        if (!args.replay_tokenizer_encoder_latent.empty()) {
            const std::string report = model.replay_tokenizer_encoder_latent_binary(args.replay_tokenizer_encoder_latent);
            if (!args.report_json.empty()) {
                if (!write_text_file(args.report_json, report)) {
                    std::cerr << "Failed to write report json: " << args.report_json << "\n";
                    return 4;
                }
            }
            std::cout << report << "\n";
            return 0;
        }

        if (!args.replay_talker_prefill.empty()) {
            const std::string report = model.replay_talker_prefill_binary(args.replay_talker_prefill);
            if (!args.report_json.empty()) {
                if (!write_text_file(args.report_json, report)) {
                    std::cerr << "Failed to write report json: " << args.report_json << "\n";
                    return 4;
                }
            }
            std::cout << report << "\n";
            return 0;
        }

        if (!args.replay_code_predictor.empty()) {
            const std::string report = model.replay_code_predictor_binary(args.replay_code_predictor);
            if (!args.report_json.empty()) {
                if (!write_text_file(args.report_json, report)) {
                    std::cerr << "Failed to write report json: " << args.report_json << "\n";
                    return 4;
                }
            }
            std::cout << report << "\n";
            return 0;
        }

        if (!args.replay_talker_generation.empty()) {
            std::string report;
            auto out_audio = model.replay_talker_generation_binary(args.replay_talker_generation, &report);
            if (!args.report_json.empty()) {
                if (!write_text_file(args.report_json, report)) {
                    std::cerr << "Failed to write report json: " << args.report_json << "\n";
                    return 4;
                }
            }
            if (out_audio.pcm_f32.empty()) {
                std::cerr << "Talker generation replay produced no waveform.\n";
                return 3;
            }
            if (!write_wav_f32(args.output, out_audio.pcm_f32, out_audio.sample_rate)) {
                std::cerr << "Failed to write wav: " << args.output << "\n";
                return 4;
            }
            std::cout << report << "\n";
            std::cout << "Talker generation replay wav saved: " << args.output << "\n";
            return 0;
        }

        Qwen3TTSGenerateConfig cfg;
        cfg.max_new_tokens = args.max_new_tokens;
        cfg.top_k = args.top_k;
        cfg.top_p = args.top_p;
        cfg.temperature = args.temperature;
        cfg.include_report = !args.report_json.empty();

        Qwen3TTSRequest request;
        request.mode = args.streaming ? "streaming" : args.mode;
        request.text = args.text;
        request.ref_audio_path = args.ref_audio;
        request.ref_text = args.ref_text;
        request.speaker_id = args.speaker_id;
        request.voice_prompt = args.voice_prompt;
        request.streaming = args.streaming;

        auto out = model.generate(request, cfg);
        if (out.pcm_f32.empty()) {
            std::cerr << "No waveform produced.\n";
            return 3;
        }
        if (!write_wav_f32(args.output, out.pcm_f32, out.sample_rate)) {
            std::cerr << "Failed to write wav: " << args.output << "\n";
            return 4;
        }
        if (!args.report_json.empty() && !out.report_json.empty()) {
            if (!write_text_file(args.report_json, out.report_json)) {
                std::cerr << "Failed to write report json: " << args.report_json << "\n";
                return 4;
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 2;
    }
}
