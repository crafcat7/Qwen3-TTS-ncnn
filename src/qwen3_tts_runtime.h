#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <iosfwd>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <mat.h>
#include <net.h>
#include <nlohmann/json.hpp>

#include "audio_wav.h"
#include "utils/tokenizer/bpe_tokenizer.h"

struct Qwen3TTSGenerateConfig {
    int max_new_tokens = 2048;
    float temperature = 0.9f;
    float top_p = 1.0f;
    int top_k = 50;
    bool do_sample = true;
    bool dry_run = false;
    bool include_report = true;
};

struct Qwen3TTSResult {
    std::vector<float> pcm_f32;
    int sample_rate = 24000;
    std::string report_json;
};

struct Qwen3TTSRequest {
    std::string mode = "voice_clone";
    std::string text;
    std::string ref_audio_path;
    std::string ref_text;
    std::string speaker_id;
    std::string voice_prompt;
    bool streaming = false;
};

struct Qwen3TTSCapability {
    std::string name;
    std::string status;
    std::string reason;
    std::string native_frontend;
    std::vector<std::string> profiles;
};

struct Qwen3TTSProfileSelection {
    std::string profile_name;
    std::vector<std::string> available_profiles;
    bool selected = false;
    bool supports_requested_generation = false;
    bool will_cap_generation = false;
    int reference_sample_count = 0;
    int estimated_reference_frames = 0;
    int requested_new_frames = 0;
    int selected_generation_room = 0;
    int tokenizer_encoder_sample_count = 0;
    int talker_window = 0;
    int tokenizer_decoder_window = 0;
    std::string reason;
};

Qwen3TTSProfileSelection select_qwen3_tts_profile_for_input(
    const std::string& model_path,
    int reference_sample_count,
    int max_new_tokens,
    const std::string& requested_profile = std::string());

struct Qwen3TTSManifestNode {
    std::string logical_name;
    std::string param_file;
    std::string bin_file;
    bool required = true;
    bool loaded = false;
};

class ncnn_qwen3_tts {
public:
    ncnn_qwen3_tts(
        const std::string& model_path,
        bool use_vulkan = false,
        int num_threads = 0,
        int vulkan_device = 0,
        const std::string& profile_name = std::string(),
        bool run_smoke_tests = false);

    bool ok() const { return ok_; }
    bool dry_run() const { return dry_run_mode_; }
    const std::string& model_type() const { return model_type_; }
    const std::string& model_path() const { return model_path_; }
    std::string runtime_report() const;
    std::vector<std::string> missing_nodes() const;
    std::vector<std::string> required_nodes() const;
    std::vector<Qwen3TTSCapability> capabilities() const;
    bool capability_ready(const std::string& mode) const;
    std::string capability_status(const std::string& mode) const;

    Qwen3TTSResult generate(
        const Qwen3TTSRequest& request,
        const Qwen3TTSGenerateConfig& cfg = Qwen3TTSGenerateConfig());
    Qwen3TTSResult generate_voice_clone(
        const std::string& text,
        const std::string& ref_audio_path,
        const std::string& ref_text,
        const Qwen3TTSGenerateConfig& cfg = Qwen3TTSGenerateConfig());
    Qwen3TTSResult decode_replay_codes_json(
        const std::string& replay_json_path,
        bool trim_reference = true);
    std::string replay_speaker_embedding_binary(const std::string& replay_bin_path);
    std::string replay_tokenizer_encoder_latent_binary(const std::string& replay_bin_path);
    std::string replay_talker_prefill_binary(const std::string& replay_bin_path);
    std::string replay_code_predictor_binary(const std::string& replay_bin_path);
    Qwen3TTSResult replay_talker_generation_binary(
        const std::string& replay_bin_path,
        std::string* report_json = nullptr);

private:
    void load_model_json(const std::string& model_path);
    void parse_manifest(const nlohmann::json& config);
    void parse_capabilities(const nlohmann::json& config);
    void add_node(const std::string& logical_name,
                  const nlohmann::json& params,
                  bool required);

    std::string resolve_path(const std::string& relative_path) const;
    void ensure_graphs_ready_or_throw() const;
    void load_bpe_tokenizer(const nlohmann::json& config);
    void load_tokenizer_codebook_lookup(const nlohmann::json& config);
    void load_tokenizer_encoder_quantizer(const nlohmann::json& config);
    void load_talker_embedding_lookup(const nlohmann::json& config);
    void prepare_static_generation_inputs();
    std::vector<int> encode_text_as_ids(const std::string& text) const;
    std::string dry_run_report() const;
    bool load_graph(const std::string& logical_name, const std::string& param_path, const std::string& bin_path, bool required);
    void run_talker_stack_smoke_test();
    void run_code_predictor_smoke_test();
    void run_talker_embedding_smoke_test();
    void run_tokenizer_decoder_smoke_test();
    Qwen3TTSResult decode_tokenizer_codes(
        const std::vector<int>& codes_quantizer_major,
        int frame_count,
        int ref_frame_count,
        bool trim_reference);
    ncnn::Mat decode_tokenizer_codebook_lookup(const std::vector<int>& codes, int frame_count) const;
    std::vector<uint32_t> encode_reference_audio_codes(const std::vector<float>& mono_audio, int& frame_count) const;
    std::vector<float> extract_speaker_embedding(const std::vector<float>& mono_audio) const;
    std::pair<std::string, std::shared_ptr<ncnn::Net>> speaker_encoder_for_frame_count(int frame_count) const;
    bool has_loaded_node(const std::string& logical_name) const;
    bool has_loaded_node_prefix(const std::string& prefix) const;
    bool voice_clone_runtime_ready() const;
    void ensure_capability_ready_or_throw(const std::string& mode) const;
    struct talker_generation_payload;
    talker_generation_payload build_raw_prompt_generation_payload(
        const std::vector<int>& input_ids,
        const std::vector<int>& ref_ids,
        const std::vector<uint32_t>& ref_codes,
        int ref_frame_count,
        const std::vector<float>& speaker_embedding,
        int frame_count,
        bool include_report) const;
    Qwen3TTSResult run_talker_generation_payload(
        talker_generation_payload payload,
        const std::string& replay_source,
        std::string* report_json = nullptr);
    Qwen3TTSResult replay_talker_generation_stream(
        std::istream& in,
        const std::string& replay_source,
        std::string* report_json = nullptr);
    ncnn::Mat build_causal_mask(int seq_len) const;
    void build_rotary_inputs(int seq_len, int head_dim, float rope_theta, ncnn::Mat& cos, ncnn::Mat& sin) const;
    void build_tokenizer_decoder_rotary_inputs(int seq_len, ncnn::Mat& cos, ncnn::Mat& sin) const;
    void update_missing_node(const std::string& logical_name);
    void set_runtime_error(std::string_view reason);

    std::string manifest_path_;
    std::string model_path_;
    std::string model_type_ = "qwen3_tts";
    bool ok_ = true;
    bool dry_run_mode_ = true;
    bool run_smoke_tests_ = false;
    bool use_vulkan_ = false;
    int num_threads_ = 4;
    int vulkan_device_ = 0;
    int sample_rate_ = 24000;
    int channels_ = 1;
    int num_quantizers_ = 0;
    int tokenizer_decoder_window_ = 64;
    int talker_window_ = 64;
    int code_predictor_window_ = 64;
    int tokenizer_encoder_sample_count_ = 0;
    int speaker_encoder_frames_ = 0;
    std::string requested_profile_name_;
    std::string active_profile_name_;
    std::vector<std::string> available_profile_names_;
    std::vector<std::string> capability_order_;
    std::unordered_map<std::string, Qwen3TTSCapability> capabilities_;
    std::unordered_map<std::string, Qwen3TTSManifestNode> manifest_nodes_;
    std::vector<std::string> required_node_names_;
    std::vector<std::string> missing_node_names_;
    std::string runtime_error_;

    std::string tokenizer_vocab_path_;
    std::string tokenizer_merges_path_;
    std::string tokenizer_codebook_path_;
    std::string tokenizer_encoder_quantizer_path_;
    std::string talker_stack_smoke_report_;
    std::string code_predictor_smoke_report_;
    std::string talker_embedding_smoke_report_;
    std::string tokenizer_decoder_smoke_report_;
    std::vector<std::string> all_node_names_;

    bool tokenizer_codebook_loaded_ = false;
    int codebook_num_quantizers_ = 0;
    int codebook_size_ = 0;
    int codebook_dim_ = 0;
    int codebook_output_dim_ = 0;
    int codebook_semantic_quantizers_ = 0;
    std::vector<float> codebook_tables_;
    std::vector<float> codebook_first_proj_;
    std::vector<float> codebook_rest_proj_;

    bool tokenizer_encoder_quantizer_loaded_ = false;
    int encoder_quantizer_num_quantizers_ = 0;
    int encoder_quantizer_semantic_quantizers_ = 0;
    int encoder_quantizer_codebook_size_ = 0;
    int encoder_quantizer_input_dim_ = 0;
    int encoder_quantizer_codebook_dim_ = 0;
    int encoder_quantizer_downsample_rate_ = 1920;
    std::vector<float> encoder_quantizer_semantic_proj_;
    std::vector<float> encoder_quantizer_acoustic_proj_;
    std::vector<float> encoder_quantizer_tables_;
    std::vector<float> encoder_quantizer_table_norms_;

    bool talker_embeddings_loaded_ = false;
    std::string talker_codec_embedding_path_;
    std::string talker_text_embedding_path_;
    std::string code_predictor_embedding_path_;
    int talker_codec_vocab_ = 0;
    int talker_codec_dim_ = 0;
    int talker_text_vocab_ = 0;
    int talker_text_dim_ = 0;
    int code_predictor_embedding_groups_ = 0;
    int code_predictor_embedding_vocab_ = 0;
    int code_predictor_embedding_dim_ = 0;
    int tts_bos_token_id_ = 151672;
    int tts_eos_token_id_ = 151673;
    int tts_pad_token_id_ = 151671;
    int codec_bos_id_ = 2149;
    int codec_pad_id_ = 2148;
    int codec_think_id_ = 2154;
    int codec_nothink_id_ = 2155;
    int codec_think_bos_id_ = 2156;
    int codec_think_eos_id_ = 2157;
    std::vector<float> talker_codec_embedding_;
    std::vector<float> talker_text_embedding_;
    std::vector<float> code_predictor_embeddings_;
    std::string reference_audio_cache_key_;
    size_t reference_audio_cache_sample_count_ = 0;
    int reference_audio_cache_sample_rate_ = 0;
    int reference_audio_cache_channels_ = 0;
    int reference_audio_cache_ref_frame_count_ = 0;
    int reference_audio_cache_speaker_mel_frames_ = 0;
    std::string reference_audio_cache_speaker_encoder_node_;
    std::vector<uint32_t> reference_audio_cache_ref_codes_;
    std::vector<float> reference_audio_cache_speaker_embedding_;

    std::shared_ptr<BpeTokenizer> tokenizer_;
    std::shared_ptr<ncnn::Net> speaker_encoder_net_;
    std::shared_ptr<ncnn::Net> talker_net_;
    std::shared_ptr<ncnn::Net> tokenizer_encoder_net_;
    std::shared_ptr<ncnn::Net> tokenizer_decoder_net_;
    std::unordered_map<std::string, std::shared_ptr<ncnn::Net>> extra_nets_;
    ncnn::Mat talker_mask_;
    ncnn::Mat talker_rotary_cos_;
    ncnn::Mat talker_rotary_sin_;
    ncnn::Mat code_predictor_mask_;
    ncnn::Mat code_predictor_rotary_cos_;
    ncnn::Mat code_predictor_rotary_sin_;
    ncnn::Mat tokenizer_decoder_mask_;
    ncnn::Mat tokenizer_decoder_rotary_cos_;
    ncnn::Mat tokenizer_decoder_rotary_sin_;
};
