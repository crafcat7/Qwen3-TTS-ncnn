#pragma once

#include <string>

struct Options {
    std::string model_path = "./assets/qwen3_0.6b";
    std::string image_path;
    bool use_vulkan = false;
    bool enable_builtin_tools = true;
    int num_threads = 0;  // 0 = use ncnn::get_cpu_count()
    int vulkan_device = 0;  // Vulkan device index

    bool run_tts = false;
    std::string tts_mode = "voice_clone";
    std::string tts_profile;
    std::string text;
    std::string ref_audio_path;
    std::string ref_text;
    std::string tts_speaker_id;
    std::string tts_voice_prompt;
    std::string replay_codes_path;
    std::string replay_speaker_embedding_path;
    std::string replay_tokenizer_encoder_latent_path;
    std::string replay_talker_prefill_path;
    std::string replay_code_predictor_path;
    std::string replay_talker_generation_path;
    std::string report_json_path;
    std::string out_wav = "qwen3_tts_out.wav";
    int tts_max_new_tokens = 2048;
    int tts_top_k = 50;
    float tts_top_p = 1.0f;
    float tts_temperature = 0.9f;
    bool tts_dry_run = false;
    bool tts_no_trim_reference = false;
    bool tts_streaming = false;
};

Options parse_options(int argc, char** argv);
