#include "qwen3_tts_runner.h"

#include "audio_wav.h"

#include "qwen3_tts_runtime.h"

#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace {

bool write_report_json(const std::string& path, const std::string& report) {
    if (path.empty()) {
        return true;
    }
    std::error_code ec;
    const std::filesystem::path file_path(path);
    const std::filesystem::path parent = file_path.parent_path();
    if (!parent.empty() && !std::filesystem::exists(parent, ec)) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            std::cerr << "Failed to create report directory: " << parent.string() << "\n";
            return false;
        }
    }
    std::ofstream out(path);
    if (!out.is_open()) {
        std::cerr << "Failed to write report json: " << path << "\n";
        return false;
    }
    out << report << "\n";
    return true;
}

bool has_replay_mode(const Options& opt) {
    return !opt.replay_codes_path.empty() ||
           !opt.replay_speaker_embedding_path.empty() ||
           !opt.replay_tokenizer_encoder_latent_path.empty() ||
           !opt.replay_talker_prefill_path.empty() ||
           !opt.replay_code_predictor_path.empty() ||
           !opt.replay_talker_generation_path.empty();
}

bool is_voice_clone_mode(const std::string& mode) {
    return mode.empty() ||
           mode == "voice_clone" ||
           mode == "voice-clone" ||
           mode == "clone" ||
           mode == "voice_clone_raw";
}

} // namespace

int run_tts_cli(const Options& opt) {
    std::string profile = opt.tts_profile;
    const bool auto_profile = profile.empty() || profile == "auto";
    if (auto_profile && is_voice_clone_mode(opt.tts_mode) && !opt.tts_streaming &&
        !opt.tts_dry_run && !has_replay_mode(opt) && !opt.ref_audio_path.empty()) {
        WavAudioInfo ref_audio;
        if (read_wav_info(opt.ref_audio_path, ref_audio)) {
            Qwen3TTSProfileSelection selection = select_qwen3_tts_profile_for_input(
                opt.model_path,
                static_cast<int>(ref_audio.sample_count),
                opt.tts_max_new_tokens,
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

    ncnn_qwen3_tts model(opt.model_path, opt.use_vulkan, opt.num_threads, opt.vulkan_device, profile, opt.tts_dry_run);
    if (!model.ok()) {
        std::cerr << "TTS runtime init failed.\n" << model.runtime_report() << "\n";
        return 1;
    }

    if (opt.tts_dry_run) {
        std::cout << model.runtime_report() << "\n";
        return 0;
    }

    if (!opt.replay_codes_path.empty()) {
        try {
            Qwen3TTSResult out = model.decode_replay_codes_json(
                opt.replay_codes_path,
                !opt.tts_no_trim_reference);
            if (out.pcm_f32.empty()) {
                std::cerr << "Replay decode produced no PCM.\n";
                return 1;
            }
            if (!write_wav_f32(opt.out_wav, out.pcm_f32, out.sample_rate)) {
                std::cerr << "Failed to write wav output: " << opt.out_wav << "\n";
                return 1;
            }
            std::cout << "Replay wav saved: " << opt.out_wav << "\n";
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "Qwen3-TTS replay decode failed:\n" << e.what() << "\n";
            return 1;
        }
    }

    if (!opt.replay_speaker_embedding_path.empty()) {
        try {
            const std::string report = model.replay_speaker_embedding_binary(opt.replay_speaker_embedding_path);
            if (!write_report_json(opt.report_json_path, report)) {
                return 1;
            }
            std::cout << report << "\n";
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "Qwen3-TTS speaker replay failed:\n" << e.what() << "\n";
            return 1;
        }
    }

    if (!opt.replay_tokenizer_encoder_latent_path.empty()) {
        try {
            const std::string report = model.replay_tokenizer_encoder_latent_binary(opt.replay_tokenizer_encoder_latent_path);
            if (!write_report_json(opt.report_json_path, report)) {
                return 1;
            }
            std::cout << report << "\n";
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "Qwen3-TTS tokenizer encoder latent replay failed:\n" << e.what() << "\n";
            return 1;
        }
    }

    if (!opt.replay_talker_prefill_path.empty()) {
        try {
            const std::string report = model.replay_talker_prefill_binary(opt.replay_talker_prefill_path);
            if (!write_report_json(opt.report_json_path, report)) {
                return 1;
            }
            std::cout << report << "\n";
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "Qwen3-TTS talker prefill replay failed:\n" << e.what() << "\n";
            return 1;
        }
    }

    if (!opt.replay_code_predictor_path.empty()) {
        try {
            const std::string report = model.replay_code_predictor_binary(opt.replay_code_predictor_path);
            if (!write_report_json(opt.report_json_path, report)) {
                return 1;
            }
            std::cout << report << "\n";
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "Qwen3-TTS code predictor replay failed:\n" << e.what() << "\n";
            return 1;
        }
    }

    if (!opt.replay_talker_generation_path.empty()) {
        try {
            std::string report;
            Qwen3TTSResult out = model.replay_talker_generation_binary(opt.replay_talker_generation_path, &report);
            if (!write_report_json(opt.report_json_path, report)) {
                return 1;
            }
            if (out.pcm_f32.empty()) {
                std::cerr << "Talker generation replay produced no PCM.\n";
                return 1;
            }
            if (!write_wav_f32(opt.out_wav, out.pcm_f32, out.sample_rate)) {
                std::cerr << "Failed to write wav output: " << opt.out_wav << "\n";
                return 1;
            }
            std::cout << report << "\n";
            std::cout << "Talker generation replay wav saved: " << opt.out_wav << "\n";
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "Qwen3-TTS talker generation replay failed:\n" << e.what() << "\n";
            return 1;
        }
    }

    Qwen3TTSRequest request;
    request.mode = opt.tts_streaming ? "streaming" : opt.tts_mode;
    request.text = opt.text;
    request.ref_audio_path = opt.ref_audio_path;
    request.ref_text = opt.ref_text;
    request.speaker_id = opt.tts_speaker_id;
    request.voice_prompt = opt.tts_voice_prompt;
    request.streaming = opt.tts_streaming;

    if (request.text.empty()) {
        std::cerr << "Missing --text for TTS mode.\n";
        return 1;
    }
    if (is_voice_clone_mode(request.mode) && !request.streaming) {
        if (request.ref_audio_path.empty()) {
            std::cerr << "Missing --ref-audio for voice_clone TTS mode.\n";
            return 1;
        }
        if (request.ref_text.empty()) {
            std::cerr << "Missing --ref-text for voice_clone TTS mode.\n";
            return 1;
        }
    }

    Qwen3TTSGenerateConfig cfg;
    cfg.dry_run = false;
    cfg.max_new_tokens = opt.tts_max_new_tokens;
    cfg.top_k = opt.tts_top_k;
    cfg.top_p = opt.tts_top_p;
    cfg.temperature = opt.tts_temperature;
    cfg.include_report = !opt.report_json_path.empty();

    Qwen3TTSResult out;
    try {
        out = model.generate(request, cfg);
    } catch (const std::exception& e) {
        std::cerr << "Qwen3-TTS generation failed:\n" << e.what() << "\n";
        return 1;
    }

    if (out.pcm_f32.empty()) {
        std::cout << "Generation requested in scaffold mode; no PCM was produced.\n";
        return 1;
    }

    if (!write_wav_f32(opt.out_wav, out.pcm_f32, out.sample_rate)) {
        std::cerr << "Failed to write wav output: " << opt.out_wav << "\n";
        return 1;
    }
    if (!opt.report_json_path.empty() && !out.report_json.empty()) {
        if (!write_report_json(opt.report_json_path, out.report_json)) {
            std::cerr << "Failed to write report json: " << opt.report_json_path << "\n";
            return 1;
        }
    }

    std::cout << "Wav saved: " << opt.out_wav << "\n";
    return 0;
}
