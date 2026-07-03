#include "options.h"

#include "util.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <algorithm>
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

void print_usage(const char* argv0) {
    std::cout
        << "Usage: " << (argv0 ? argv0 : "llm_ncnn_run") << " [options]\n"
        << "\n"
        << "Options:\n"
        << "  --model <path>             Model path (default: ./assets/qwen3_0.6b)\n"
        << "  --image <path>             Image path for VL models (optional)\n"
        << "  --use-vulkan               Enable Vulkan backend\n"
        << "  --vulkan-device <index>    Vulkan device index (default: 0)\n"
        << "  --threads <num>            Number of CPU threads (default: auto)\n"
        << "  --no-builtin-tools         Disable built-in tools (random/add)\n"
        << "  --tts                      Enable Qwen3-TTS voice clone flow\n"
        << "  --tts-mode <mode>          Qwen3-TTS mode: voice_clone/custom_voice/voice_design/streaming\n"
        << "  --tts-profile <name|alias|auto> Optional Qwen3-TTS profile override; omit for default/auto selection\n"
        << "                             Generic aliases like raw_general/default work when unambiguous\n"
        << "  --text <text>              Input text for TTS\n"
        << "  --ref-audio <path>         Reference wav file for voice clone\n"
        << "  --ref-text <text>          Transcript for the reference wav\n"
        << "  --speaker-id <id>          Future CustomVoice speaker id input\n"
        << "  --voice-prompt <text>      Future CustomVoice/VoiceDesign instruction input\n"
        << "  --streaming                Request future streaming mode\n"
        << "  --max-new-tokens <num>     TTS generation token budget (default: 2048)\n"
        << "  --top-k <num>              TTS top-k setting recorded in config (default: 50)\n"
        << "  --top-p <float>            TTS top-p setting recorded in config (default: 1.0)\n"
        << "  --temperature <float>      TTS temperature setting recorded in config (default: 0.9)\n"
        << "  --replay-codes <json>      Decode existing time-major codec ids JSON via ncnn tokenizer decoder\n"
        << "  --replay-speaker-embedding <bin>        Verify speaker_encoder replay fixture\n"
        << "  --replay-tokenizer-encoder-latent <bin> Verify tokenizer_encoder_latent replay fixture\n"
        << "  --replay-talker-prefill <bin>           Verify talker prefill replay fixture\n"
        << "  --replay-code-predictor <bin>           Verify code predictor replay fixture\n"
        << "  --replay-talker-generation <bin>        Run prompt-level talker generation replay and write wav\n"
        << "  --report-json <path>      Write replay report JSON\n"
        << "  --out-wav, --output <path> Output wav path (default: qwen3_tts_out.wav)\n"
        << "  --no-trim-reference        Keep reference-audio prefix when using --replay-codes\n"
        << "  --tts-dry-run, --dry-run   Print runtime report and skip synthesis\n"
        << "  --help                     Show this help\n"
        << "\n"
        << "Examples:\n"
        << "  " << (argv0 ? argv0 : "llm_ncnn_run") << "\n"
        << "  " << (argv0 ? argv0 : "llm_ncnn_run") << " --model ./assets/qwen3_0.6b\n"
        << "  " << (argv0 ? argv0 : "llm_ncnn_run") << " --model ./assets/qwen3_0.6b --threads 4\n"
        << "  " << (argv0 ? argv0 : "llm_ncnn_run") << " --model ./assets/qwen2.5_vl_3b --image ./assets/test.jpg\n";
}

} // namespace

Options parse_options(int argc, char** argv) {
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

    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--") {
            break;
        }
        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (a == "--model") {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --model\n";
                std::exit(2);
            }
            opt.model_path = argv[++i];
        } else if (a == "--image") {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --image\n";
                std::exit(2);
            }
            opt.image_path = argv[++i];
        } else if (a == "--use-vulkan") {
            opt.use_vulkan = true;
        } else if (a == "--vulkan-device") {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --vulkan-device\n";
                std::exit(2);
            }
            opt.vulkan_device = std::atoi(argv[++i]);
        } else if (a == "--threads") {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --threads\n";
                std::exit(2);
            }
            opt.num_threads = std::atoi(argv[++i]);
        } else if (a == "--no-builtin-tools") {
            opt.enable_builtin_tools = false;
        } else if (a == "--tts") {
            opt.run_tts = true;
        } else if (a == "--tts-mode" || a == "--mode") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << a << "\n";
                std::exit(2);
            }
            opt.tts_mode = argv[++i];
        } else if (a == "--tts-profile" || a == "--profile") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << a << "\n";
                std::exit(2);
            }
            opt.tts_profile = argv[++i];
        } else if (a == "--text") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --text\n";
                std::exit(2);
            }
            opt.text = argv[++i];
        } else if (a == "--ref-audio") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --ref-audio\n";
                std::exit(2);
            }
            opt.ref_audio_path = argv[++i];
        } else if (a == "--ref-text") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --ref-text\n";
                std::exit(2);
            }
            opt.ref_text = argv[++i];
        } else if (a == "--speaker-id") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --speaker-id\n";
                std::exit(2);
            }
            opt.tts_speaker_id = argv[++i];
        } else if (a == "--voice-prompt" || a == "--style-prompt") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << a << "\n";
                std::exit(2);
            }
            opt.tts_voice_prompt = argv[++i];
        } else if (a == "--max-new-tokens") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --max-new-tokens\n";
                std::exit(2);
            }
            opt.tts_max_new_tokens = std::atoi(argv[++i]);
        } else if (a == "--top-k") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --top-k\n";
                std::exit(2);
            }
            opt.tts_top_k = std::atoi(argv[++i]);
        } else if (a == "--top-p") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --top-p\n";
                std::exit(2);
            }
            opt.tts_top_p = std::stof(argv[++i]);
        } else if (a == "--temperature") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --temperature\n";
                std::exit(2);
            }
            opt.tts_temperature = std::stof(argv[++i]);
        } else if (a == "--replay-codes") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --replay-codes\n";
                std::exit(2);
            }
            opt.replay_codes_path = argv[++i];
        } else if (a == "--replay-speaker-embedding") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --replay-speaker-embedding\n";
                std::exit(2);
            }
            opt.replay_speaker_embedding_path = argv[++i];
        } else if (a == "--replay-tokenizer-encoder-latent") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --replay-tokenizer-encoder-latent\n";
                std::exit(2);
            }
            opt.replay_tokenizer_encoder_latent_path = argv[++i];
        } else if (a == "--replay-talker-prefill") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --replay-talker-prefill\n";
                std::exit(2);
            }
            opt.replay_talker_prefill_path = argv[++i];
        } else if (a == "--replay-code-predictor") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --replay-code-predictor\n";
                std::exit(2);
            }
            opt.replay_code_predictor_path = argv[++i];
        } else if (a == "--replay-talker-generation") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --replay-talker-generation\n";
                std::exit(2);
            }
            opt.replay_talker_generation_path = argv[++i];
        } else if (a == "--report-json") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --report-json\n";
                std::exit(2);
            }
            opt.report_json_path = argv[++i];
        } else if (a == "--out-wav" || a == "--output" || a == "--out") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << a << "\n";
                std::exit(2);
            }
            opt.out_wav = argv[++i];
        } else if (a == "--tts-dry-run" || a == "--dry-run") {
            opt.run_tts = true;
            opt.tts_dry_run = true;
        } else if (a == "--no-trim-reference") {
            opt.run_tts = true;
            opt.tts_no_trim_reference = true;
        } else if (a == "--streaming") {
            opt.run_tts = true;
            opt.tts_streaming = true;
            opt.tts_mode = "streaming";
        } else if (a == "--dump") {
            opt.run_tts = true;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --dump\n";
                std::exit(2);
            }
            ++i;
        } else {
            std::cerr << "Unknown option: " << a << "\n";
            print_usage(argv[0]);
            std::exit(2);
        }
    }
    return opt;
}
