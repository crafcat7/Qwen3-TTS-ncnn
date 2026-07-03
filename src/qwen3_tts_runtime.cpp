#include "qwen3_tts_runtime.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

using nlohmann::json;

namespace {

bool json_get_int(const nlohmann::json& cfg, const std::string& key, int& out) {
    if (!cfg.is_object() || !cfg.contains(key) || !cfg[key].is_number_integer()) return false;
    out = cfg[key].get<int>();
    return true;
}

void configure_deterministic_fp32_net(ncnn::Net& net, int num_threads, bool use_vulkan, int vulkan_device) {
    net.opt.num_threads = num_threads;
    net.opt.use_packing_layout = false;
    net.opt.use_bf16_storage = false;
    net.opt.use_bf16_packed = false;
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_int8_packed = false;
    net.opt.use_int8_storage = false;
    net.opt.use_int8_arithmetic = false;
    net.opt.flush_denormals = 0;
    if (use_vulkan) {
        if (vulkan_device >= 0) {
            net.opt.vulkan_device_index = vulkan_device;
        }
        net.opt.use_vulkan_compute = true;
    }
}

int speaker_mel_frame_count_for_samples(size_t sample_count) {
    if (sample_count == 0) {
        return 0;
    }
    constexpr int n_fft = 1024;
    constexpr int hop = 256;
    const int pad = (n_fft - hop) / 2;
    const int padded_len = static_cast<int>(sample_count) + pad * 2;
    return 1 + std::max(0, (padded_len - n_fft) / hop);
}

const std::vector<float>& speaker_hann_window() {
    static const std::vector<float> window = []() {
        constexpr int win = 1024;
        constexpr double pi = 3.141592653589793238462643383279502884;
        std::vector<float> out(static_cast<size_t>(win));
        for (int i = 0; i < win; ++i) {
            out[static_cast<size_t>(i)] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * pi * i / win)));
        }
        return out;
    }();
    return window;
}

const std::vector<float>& speaker_mel_basis() {
    static const std::vector<float> basis = []() {
        constexpr int n_fft = 1024;
        constexpr int n_mels = 128;
        constexpr int bins = n_fft / 2 + 1;
        constexpr int sr = 24000;
        auto hz_to_mel = [](double hz) -> double {
            constexpr double f_sp = 200.0 / 3.0;
            constexpr double min_log_hz = 1000.0;
            constexpr double min_log_mel = min_log_hz / f_sp;
            const double logstep = std::log(6.4) / 27.0;
            if (hz < min_log_hz) {
                return hz / f_sp;
            }
            return min_log_mel + std::log(hz / min_log_hz) / logstep;
        };
        auto mel_to_hz = [](double mel) -> double {
            constexpr double f_sp = 200.0 / 3.0;
            constexpr double min_log_hz = 1000.0;
            constexpr double min_log_mel = min_log_hz / f_sp;
            const double logstep = std::log(6.4) / 27.0;
            if (mel < min_log_mel) {
                return mel * f_sp;
            }
            return min_log_hz * std::exp(logstep * (mel - min_log_mel));
        };

        std::vector<double> mel_points(static_cast<size_t>(n_mels + 2));
        const double mel_min = hz_to_mel(0.0);
        const double mel_max = hz_to_mel(12000.0);
        for (int i = 0; i < n_mels + 2; ++i) {
            const double mel = mel_min + (mel_max - mel_min) * static_cast<double>(i) / static_cast<double>(n_mels + 1);
            mel_points[static_cast<size_t>(i)] = mel_to_hz(mel);
        }

        std::vector<float> out(static_cast<size_t>(n_mels) * static_cast<size_t>(bins), 0.f);
        for (int m = 0; m < n_mels; ++m) {
            const double lower = mel_points[static_cast<size_t>(m)];
            const double center = mel_points[static_cast<size_t>(m + 1)];
            const double upper = mel_points[static_cast<size_t>(m + 2)];
            const double enorm = 2.0 / std::max(upper - lower, 1e-20);
            for (int b = 0; b < bins; ++b) {
                const double freq = (static_cast<double>(sr) / 2.0) * static_cast<double>(b) / static_cast<double>(bins - 1);
                const double left = (freq - lower) / std::max(center - lower, 1e-20);
                const double right = (upper - freq) / std::max(upper - center, 1e-20);
                const double weight = std::max(0.0, std::min(left, right)) * enorm;
                out[static_cast<size_t>(m) * static_cast<size_t>(bins) + static_cast<size_t>(b)] =
                    static_cast<float>(weight);
            }
        }
        return out;
    }();
    return basis;
}

bool env_truthy(const char* name) {
    const char* value = std::getenv(name);
    if (!value || !value[0]) {
        return false;
    }
    std::string text(value);
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return text == "1" || text == "true" || text == "on" || text == "yes";
}

bool make_file_cache_key(const std::string& file_path, std::string& key) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path path(file_path);
    if (!fs::exists(path, ec) || ec) {
        return false;
    }
    const uintmax_t file_size = fs::file_size(path, ec);
    if (ec) {
        return false;
    }
    const fs::file_time_type last_write_time = fs::last_write_time(path, ec);
    if (ec) {
        return false;
    }
    fs::path abs_path = fs::absolute(path, ec);
    const std::string normalized = ec ? path.lexically_normal().string() : abs_path.lexically_normal().string();
    std::ostringstream ss;
    ss << normalized << "|" << file_size << "|" << last_write_time.time_since_epoch().count();
    key = ss.str();
    return true;
}

struct model_json_cache_entry {
    uintmax_t file_size = 0;
    std::filesystem::file_time_type last_write_time;
    json config;
};

bool read_model_json_cached(const std::string& manifest_path, json& config, std::string* error) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path path(manifest_path);
    if (!fs::exists(path, ec) || ec) {
        if (error) {
            *error = "model.json not found";
        }
        return false;
    }

    const uintmax_t file_size = fs::file_size(path, ec);
    if (ec) {
        if (error) {
            *error = "failed to stat model.json size";
        }
        return false;
    }
    const fs::file_time_type last_write_time = fs::last_write_time(path, ec);
    if (ec) {
        if (error) {
            *error = "failed to stat model.json mtime";
        }
        return false;
    }

    fs::path abs_path = fs::absolute(path, ec);
    const std::string key = ec ? path.lexically_normal().string() : abs_path.lexically_normal().string();

    static std::mutex cache_lock;
    static std::unordered_map<std::string, model_json_cache_entry> cache;
    {
        std::lock_guard<std::mutex> lock(cache_lock);
        const auto it = cache.find(key);
        if (it != cache.end() &&
            it->second.file_size == file_size &&
            it->second.last_write_time == last_write_time) {
            config = it->second.config;
            return true;
        }
    }

    std::ifstream ifs(manifest_path);
    if (!ifs.is_open()) {
        if (error) {
            *error = "failed to open model.json";
        }
        return false;
    }

    json parsed;
    try {
        ifs >> parsed;
    } catch (const std::exception& e) {
        if (error) {
            *error = e.what();
        }
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(cache_lock);
        cache[key] = model_json_cache_entry{file_size, last_write_time, parsed};
    }
    config = std::move(parsed);
    return true;
}

bool json_get_string(const nlohmann::json& cfg, const std::string& key, std::string& out) {
    if (!cfg.is_object() || !cfg.contains(key) || !cfg[key].is_string()) return false;
    out = cfg[key].get<std::string>();
    return true;
}

bool json_get_bool(const nlohmann::json& cfg, const std::string& key, bool& out) {
    if (!cfg.is_object() || !cfg.contains(key) || !cfg[key].is_boolean()) return false;
    out = cfg[key].get<bool>();
    return true;
}

std::vector<std::string> json_get_string_array(const nlohmann::json& cfg, const std::string& key) {
    std::vector<std::string> out;
    if (!cfg.is_object() || !cfg.contains(key) || !cfg[key].is_array()) {
        return out;
    }
    for (const auto& item : cfg[key]) {
        if (item.is_string()) {
            out.push_back(item.get<std::string>());
        }
    }
    return out;
}

const nlohmann::json* get_object_if_present(const nlohmann::json& cfg, const std::string& key) {
    if (cfg.contains(key) && cfg[key].is_object()) {
        return &cfg[key];
    }
    return nullptr;
}

const nlohmann::json* find_params(const nlohmann::json& config) {
    const nlohmann::json* qwen3 = get_object_if_present(config, "qwen3_tts");
    if (qwen3) {
        if (qwen3->contains("params") && (*qwen3)["params"].is_object()) {
            return &(*qwen3)["params"];
        }
    }

    if (config.contains("params") && config["params"].is_object()) {
        return &config["params"];
    }

    return nullptr;
}

const nlohmann::json* find_setting(const nlohmann::json& config) {
    const nlohmann::json* qwen3 = get_object_if_present(config, "qwen3_tts");
    if (qwen3) {
        if (qwen3->contains("setting") && (*qwen3)["setting"].is_object()) {
            return &(*qwen3)["setting"];
        }
        if (qwen3->contains("settings") && (*qwen3)["settings"].is_object()) {
            return &(*qwen3)["settings"];
        }
    }

    if (config.contains("setting") && config["setting"].is_object()) {
        return &config["setting"];
    }
    return nullptr;
}

const nlohmann::json* find_capabilities(const nlohmann::json& config) {
    const nlohmann::json* qwen3 = get_object_if_present(config, "qwen3_tts");
    if (qwen3 && qwen3->contains("capabilities") && (*qwen3)["capabilities"].is_object()) {
        return &(*qwen3)["capabilities"];
    }
    if (config.contains("capabilities") && config["capabilities"].is_object()) {
        return &config["capabilities"];
    }
    return nullptr;
}

std::string canonicalize_tts_mode(std::string mode) {
    if (mode.empty()) {
        return "voice_clone";
    }
    std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    std::replace(mode.begin(), mode.end(), '-', '_');
    if (mode == "clone" || mode == "voiceclone" || mode == "voice_clone_raw") {
        return "voice_clone";
    }
    if (mode == "custom" || mode == "customvoice") {
        return "custom_voice";
    }
    if (mode == "design" || mode == "voicedesign") {
        return "voice_design";
    }
    return mode;
}

bool capability_status_ready(const std::string& status) {
    return status == "ready" || status == "supported" || status == "experimental";
}

void merge_json_object(nlohmann::json& dst, const nlohmann::json& src) {
    if (!src.is_object()) {
        return;
    }
    if (!dst.is_object()) {
        dst = nlohmann::json::object();
    }
    for (auto it = src.begin(); it != src.end(); ++it) {
        dst[it.key()] = it.value();
    }
}

void set_root_and_qwen3_object(nlohmann::json& config, const std::string& key, const nlohmann::json& value) {
    config[key] = value;
    if (config.contains("qwen3_tts") && config["qwen3_tts"].is_object()) {
        config["qwen3_tts"][key] = value;
    }
}

std::string get_profile_name(const nlohmann::json& profile, int index) {
    std::string name;
    if (json_get_string(profile, "name", name) && !name.empty()) {
        return name;
    }
    if (json_get_string(profile, "id", name) && !name.empty()) {
        return name;
    }
    return "profile_" + std::to_string(index);
}

std::string ascii_lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return text;
}

std::string generic_profile_alias(const std::string& profile_name) {
    if (profile_name.size() < 4 || profile_name[0] != 'v') {
        return {};
    }
    size_t index = 1;
    while (index < profile_name.size() &&
           std::isdigit(static_cast<unsigned char>(profile_name[index]))) {
        ++index;
    }
    if (index <= 1 || index >= profile_name.size() || profile_name[index] != '_') {
        return {};
    }
    const std::string alias = profile_name.substr(index + 1);
    if (alias.empty() || alias == profile_name) {
        return {};
    }
    return alias;
}

std::vector<std::string> profile_aliases_for_name(
        const std::string& profile_name,
        const std::string& default_profile_name) {
    std::vector<std::string> aliases;
    const auto add_alias = [&](const std::string& alias) {
        if (alias.empty()) {
            return;
        }
        if (std::find(aliases.begin(), aliases.end(), alias) == aliases.end()) {
            aliases.push_back(alias);
        }
    };

    add_alias(generic_profile_alias(profile_name));
    if (!default_profile_name.empty() && profile_name == default_profile_name) {
        add_alias("default");
    }
    return aliases;
}

std::string resolve_requested_profile_name(
        const std::string& requested_profile,
        const std::vector<std::string>& available_profiles,
        const std::string& default_profile_name,
        std::string* error_message = nullptr) {
    if (error_message) {
        error_message->clear();
    }
    if (requested_profile.empty() || requested_profile == "auto") {
        return requested_profile;
    }

    for (const auto& name : available_profiles) {
        if (name == requested_profile) {
            return name;
        }
    }

    const std::string requested_key = ascii_lower(requested_profile);
    for (const auto& name : available_profiles) {
        if (ascii_lower(name) == requested_key) {
            return name;
        }
    }

    const std::string effective_default =
        !default_profile_name.empty() ? default_profile_name :
        (!available_profiles.empty() ? available_profiles.front() : std::string());

    std::vector<std::string> alias_matches;
    for (const auto& name : available_profiles) {
        const auto aliases = profile_aliases_for_name(name, effective_default);
        for (const auto& alias : aliases) {
            if (ascii_lower(alias) == requested_key) {
                alias_matches.push_back(name);
                break;
            }
        }
    }

    if (alias_matches.empty()) {
        if (error_message) {
            std::ostringstream ss;
            ss << "Qwen3-TTS profile '" << requested_profile
               << "' not found. Available profiles:";
            for (const auto& name : available_profiles) {
                ss << " " << name;
            }
            error_message->assign(ss.str());
        }
        return {};
    }

    if (alias_matches.size() == 1) {
        return alias_matches.front();
    }

    if (!effective_default.empty()) {
        for (const auto& name : alias_matches) {
            if (name == effective_default) {
                return name;
            }
        }
    }

    if (error_message) {
        std::ostringstream ss;
        ss << "Qwen3-TTS profile alias '" << requested_profile
           << "' is ambiguous. Matching profiles:";
        for (const auto& name : alias_matches) {
            ss << " " << name;
        }
        error_message->assign(ss.str());
    }
    return {};
}

nlohmann::json select_profile_config(
        const nlohmann::json& config,
        const std::string& requested_profile,
        std::string& active_profile,
        std::vector<std::string>& available_profiles) {
    active_profile.clear();
    available_profiles.clear();

    const nlohmann::json* profiles = nullptr;
    if (config.contains("profiles") && config["profiles"].is_array()) {
        profiles = &config["profiles"];
    } else if (const nlohmann::json* qwen3 = get_object_if_present(config, "qwen3_tts")) {
        if (qwen3->contains("profiles") && (*qwen3)["profiles"].is_array()) {
            profiles = &(*qwen3)["profiles"];
        }
    }
    if (!profiles || profiles->empty()) {
        return config;
    }

    for (size_t i = 0; i < profiles->size(); ++i) {
        const auto& profile = (*profiles)[i];
        if (profile.is_object()) {
            available_profiles.push_back(get_profile_name(profile, static_cast<int>(i)));
        }
    }
    if (available_profiles.empty()) {
        return config;
    }

    std::string default_profile_name;
    json_get_string(config, "default_profile", default_profile_name);
    if (default_profile_name.empty()) {
        if (const nlohmann::json* qwen3 = get_object_if_present(config, "qwen3_tts")) {
            json_get_string(*qwen3, "default_profile", default_profile_name);
        }
    }

    std::string selected_name = requested_profile;
    if (selected_name.empty()) {
        selected_name = default_profile_name;
    }
    if (selected_name.empty()) {
        json_get_string(config, "profile", selected_name);
    }
    if (selected_name.empty()) {
        if (const nlohmann::json* qwen3 = get_object_if_present(config, "qwen3_tts")) {
            json_get_string(*qwen3, "default_profile", selected_name);
            if (selected_name.empty()) {
                json_get_string(*qwen3, "profile", selected_name);
            }
        }
    }
    if (selected_name.empty()) {
        selected_name = available_profiles.front();
    }

    if (!requested_profile.empty() && requested_profile != "auto") {
        std::string resolution_error;
        const std::string resolved_name = resolve_requested_profile_name(
            requested_profile,
            available_profiles,
            default_profile_name,
            &resolution_error);
        if (resolved_name.empty()) {
            throw std::runtime_error(resolution_error);
        }
        selected_name = resolved_name;
    }

    const nlohmann::json* selected_profile = nullptr;
    for (size_t i = 0; i < profiles->size(); ++i) {
        const auto& profile = (*profiles)[i];
        if (!profile.is_object()) {
            continue;
        }
        if (get_profile_name(profile, static_cast<int>(i)) == selected_name) {
            selected_profile = &profile;
            break;
        }
    }
    if (!selected_profile) {
        std::ostringstream ss;
        ss << "Qwen3-TTS profile '" << selected_name << "' not found. Available profiles:";
        for (const auto& name : available_profiles) {
            ss << " " << name;
        }
        throw std::runtime_error(ss.str());
    }

    nlohmann::json effective = config;
    nlohmann::json merged_setting = nlohmann::json::object();
    if (const nlohmann::json* base_setting = find_setting(config)) {
        merged_setting = *base_setting;
    }
    if (selected_profile->contains("setting")) {
        merge_json_object(merged_setting, (*selected_profile)["setting"]);
    }
    if (selected_profile->contains("settings")) {
        merge_json_object(merged_setting, (*selected_profile)["settings"]);
    }
    if (!merged_setting.empty()) {
        set_root_and_qwen3_object(effective, "setting", merged_setting);
    }

    nlohmann::json merged_params = nlohmann::json::object();
    if (const nlohmann::json* base_params = find_params(config)) {
        merged_params = *base_params;
    }
    if (selected_profile->contains("params") && (*selected_profile)["params"].is_object()) {
        merge_json_object(merged_params, (*selected_profile)["params"]);
        set_root_and_qwen3_object(effective, "params", merged_params);
    }
    if (selected_profile->contains("modules") && (*selected_profile)["modules"].is_array()) {
        set_root_and_qwen3_object(effective, "modules", (*selected_profile)["modules"]);
    }
    if (selected_profile->contains("artifacts") && (*selected_profile)["artifacts"].is_array()) {
        set_root_and_qwen3_object(effective, "artifacts", (*selected_profile)["artifacts"]);
    }

    active_profile = selected_name;
    return effective;
}

const nlohmann::json* find_tokenizer_config(const nlohmann::json& config) {
    const nlohmann::json* qwen3 = get_object_if_present(config, "qwen3_tts");
    if (qwen3) {
        if (qwen3->contains("tokenizer") && (*qwen3)["tokenizer"].is_object()) {
            return &(*qwen3)["tokenizer"];
        }
        if (qwen3->contains("tokenizer_config") && (*qwen3)["tokenizer_config"].is_object()) {
            return &(*qwen3)["tokenizer_config"];
        }
    }

    if (config.contains("tokenizer") && config["tokenizer"].is_object()) {
        return &config["tokenizer"];
    }

    return nullptr;
}

const nlohmann::json* find_tokenizer_codebook_config(const nlohmann::json& config) {
    const nlohmann::json* qwen3 = get_object_if_present(config, "qwen3_tts");
    if (qwen3) {
        if (qwen3->contains("tokenizer_decoder_codebook_lookup") && (*qwen3)["tokenizer_decoder_codebook_lookup"].is_object()) {
            return &(*qwen3)["tokenizer_decoder_codebook_lookup"];
        }
    }
    if (config.contains("tokenizer_decoder_codebook_lookup") && config["tokenizer_decoder_codebook_lookup"].is_object()) {
        return &config["tokenizer_decoder_codebook_lookup"];
    }
    return nullptr;
}

const nlohmann::json* find_tokenizer_encoder_quantizer_config(const nlohmann::json& config) {
    const nlohmann::json* qwen3 = get_object_if_present(config, "qwen3_tts");
    if (qwen3) {
        if (qwen3->contains("tokenizer_encoder_quantizer") && (*qwen3)["tokenizer_encoder_quantizer"].is_object()) {
            return &(*qwen3)["tokenizer_encoder_quantizer"];
        }
    }
    if (config.contains("tokenizer_encoder_quantizer") && config["tokenizer_encoder_quantizer"].is_object()) {
        return &config["tokenizer_encoder_quantizer"];
    }
    return nullptr;
}

const nlohmann::json* find_talker_embeddings_config(const nlohmann::json& config) {
    const nlohmann::json* qwen3 = get_object_if_present(config, "qwen3_tts");
    if (qwen3) {
        if (qwen3->contains("talker_embeddings") && (*qwen3)["talker_embeddings"].is_object()) {
            return &(*qwen3)["talker_embeddings"];
        }
    }
    if (config.contains("talker_embeddings") && config["talker_embeddings"].is_object()) {
        return &config["talker_embeddings"];
    }
    return nullptr;
}

int infer_tokenizer_decoder_window(const nlohmann::json& config, int fallback) {
    auto scan_artifacts = [&](const nlohmann::json& artifacts) -> int {
        if (!artifacts.is_array()) {
            return 0;
        }
        for (const auto& artifact : artifacts) {
            if (!artifact.is_object() || !artifact.contains("name") || !artifact["name"].is_string()) {
                continue;
            }
            if (artifact["name"].get<std::string>() != "tokenizer_decoder_vocoder_tail") {
                continue;
            }
            if (!artifact.contains("inputs") || !artifact["inputs"].is_array()) {
                continue;
            }
            for (const auto& input : artifact["inputs"]) {
                if (!input.is_object() || !input.contains("shape") || !input["shape"].is_array()) {
                    continue;
                }
                const auto& shape = input["shape"];
                if (shape.size() >= 2 && shape[1].is_number_integer()) {
                    return std::max(1, shape[1].get<int>());
                }
            }
        }
        return 0;
    };

    if (config.contains("artifacts")) {
        const int value = scan_artifacts(config["artifacts"]);
        if (value > 0) return value;
    }
    if (config.contains("modules")) {
        const int value = scan_artifacts(config["modules"]);
        if (value > 0) return value;
    }
    const nlohmann::json* qwen3 = get_object_if_present(config, "qwen3_tts");
    if (qwen3 && qwen3->contains("artifacts")) {
        const int value = scan_artifacts((*qwen3)["artifacts"]);
        if (value > 0) return value;
    }
    if (qwen3 && qwen3->contains("modules")) {
        const int value = scan_artifacts((*qwen3)["modules"]);
        if (value > 0) return value;
    }
    return fallback;
}

int json_positive_int_or(const nlohmann::json& cfg, const std::string& key, int fallback) {
    int value = fallback;
    if (json_get_int(cfg, key, value) && value > 0) {
        return value;
    }
    return fallback;
}

bool read_u32_binary(std::istream& in, uint32_t& out) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&out), sizeof(out)));
}

bool read_f32_vector(std::istream& in, std::vector<float>& out, size_t count) {
    out.resize(count);
    if (count == 0) {
        return true;
    }
    return static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(float))));
}

bool read_u32_vector(std::istream& in, std::vector<uint32_t>& out, size_t count) {
    out.resize(count);
    if (count == 0) {
        return true;
    }
    return static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(uint32_t))));
}

nlohmann::json diff_stats_json(const float* expected, const float* actual, size_t count, float threshold) {
    nlohmann::json out;
    out["threshold"] = threshold;
    if (!expected || !actual || count == 0) {
        out["max_abs"] = 0.0f;
        out["mean_abs"] = 0.0f;
        out["p95_abs"] = 0.0f;
        out["passed"] = count == 0;
        return out;
    }

    std::vector<float> diffs(count);
    double sum = 0.0;
    float max_abs = 0.f;
    for (size_t i = 0; i < count; ++i) {
        const float d = std::fabs(actual[i] - expected[i]);
        diffs[i] = d;
        sum += d;
        max_abs = std::max(max_abs, d);
    }
    std::sort(diffs.begin(), diffs.end());
    const size_t p95_index = std::min(count - 1, static_cast<size_t>(std::floor(static_cast<double>(count - 1) * 0.95)));
    out["max_abs"] = max_abs;
    out["mean_abs"] = static_cast<float>(sum / static_cast<double>(count));
    out["p95_abs"] = diffs[p95_index];
    out["passed"] = max_abs <= threshold;
    return out;
}

int argmax_f32(const float* values, size_t count) {
    if (!values || count == 0) return -1;
    int best = 0;
    float best_value = values[0];
    for (size_t i = 1; i < count; ++i) {
        if (values[i] > best_value) {
            best_value = values[i];
            best = static_cast<int>(i);
        }
    }
    return best;
}

struct named_net {
    std::string name;
    std::shared_ptr<ncnn::Net> net;
};

named_net require_loaded_extra_net(
        const std::unordered_map<std::string, Qwen3TTSManifestNode>& manifest_nodes,
        const std::unordered_map<std::string, std::shared_ptr<ncnn::Net>>& extra_nets,
        const std::string& name,
        const std::string& context) {
    const auto node_it = manifest_nodes.find(name);
    const auto net_it = extra_nets.find(name);
    if (node_it == manifest_nodes.end() || !node_it->second.loaded ||
        net_it == extra_nets.end() || !net_it->second) {
        throw std::runtime_error(context + " missing ncnn module: " + name);
    }
    return named_net{name, net_it->second};
}

ncnn::Mat mat_from_values(int w, int h, const std::vector<float>& values) {
    ncnn::Mat mat(w, h, 1);
    for (int y = 0; y < h; ++y) {
        std::memcpy(mat.channel(0).row(y), values.data() + static_cast<size_t>(y) * w,
                    static_cast<size_t>(w) * sizeof(float));
    }
    return mat;
}

void assign_node_candidates(std::vector<std::string>& param_keys, std::vector<std::string>& bin_keys, const std::string& logical_name) {
    if (logical_name == "speaker_encoder") {
        param_keys = {
            "speaker_encoder_param",
            "speaker_encoder_param_file",
            "speaker_encoder_param_path",
            "spk_encoder_param",
            "spk_encoder_param_file",
            "spk_encoder_param_path"
        };
        bin_keys = {
            "speaker_encoder_bin",
            "speaker_encoder_bin_file",
            "speaker_encoder_bin_path",
            "spk_encoder_bin",
            "spk_encoder_bin_file",
            "spk_encoder_bin_path"
        };
        return;
    }

    if (logical_name == "talker") {
        param_keys = {
            "talker_param",
            "talker_param_file",
            "talker_param_path",
            "tts_param",
            "tts_param_file",
            "tts_param_path",
            "decoder_param",
            "decoder_param_file",
            "decoder_param_path",
            "text_decoder_param",
            "text_decoder_param_file",
            "text_decoder_param_path"
        };
        bin_keys = {
            "talker_bin",
            "talker_bin_file",
            "talker_bin_path",
            "tts_bin",
            "tts_bin_file",
            "tts_bin_path",
            "decoder_bin",
            "decoder_bin_file",
            "decoder_bin_path",
            "text_decoder_bin",
            "text_decoder_bin_file",
            "text_decoder_bin_path"
        };
        return;
    }

    if (logical_name == "tokenizer_encoder") {
        param_keys = {
            "tokenizer_encoder_param",
            "speech_tokenizer_encoder_param",
            "tokenizer_encoder_param_file",
            "tokenizer_encoder_param_path",
            "speech_tokenizer_encoder_param_file",
            "speech_tokenizer_encoder_param_path"
        };
        bin_keys = {
            "tokenizer_encoder_bin",
            "speech_tokenizer_encoder_bin",
            "tokenizer_encoder_bin_file",
            "tokenizer_encoder_bin_path",
            "speech_tokenizer_encoder_bin_file",
            "speech_tokenizer_encoder_bin_path"
        };
        return;
    }

    if (logical_name == "tokenizer_decoder") {
        param_keys = {
            "tokenizer_decoder_param",
            "speech_tokenizer_decoder_param",
            "tokenizer_decoder_param_file",
            "tokenizer_decoder_param_path",
            "speech_tokenizer_decoder_param_file",
            "speech_tokenizer_decoder_param_path"
        };
        bin_keys = {
            "tokenizer_decoder_bin",
            "speech_tokenizer_decoder_bin",
            "tokenizer_decoder_bin_file",
            "tokenizer_decoder_bin_path",
            "speech_tokenizer_decoder_bin_file",
            "speech_tokenizer_decoder_bin_path"
        };
        return;
    }

    if (!param_keys.empty()) param_keys.clear();
    if (!bin_keys.empty()) bin_keys.clear();
}

} // namespace

struct ncnn_qwen3_tts::talker_generation_payload {
    bool build_prompt_replay = false;
    int prompt_len = 0;
    int frame_count = 0;
    int head_count = 0;
    int talker_window = 0;
    int code_predictor_window = 0;
    int hidden_size = 0;
    int talker_vocab = 0;
    int code_predictor_vocab = 0;
    int talker_head_dim = 0;
    int code_predictor_head_dim = 0;
    int talker_layer_count = 0;
    int code_predictor_layer_count = 0;
    int trailing_len = 0;
    int ref_frame_count = 0;
    int quantizer_count = 0;
    int codec_prefill_len = 0;
    ncnn::Mat talker_mask;
    ncnn::Mat talker_cos;
    ncnn::Mat talker_sin;
    ncnn::Mat code_predictor_mask;
    ncnn::Mat code_predictor_cos;
    ncnn::Mat code_predictor_sin;
    std::vector<uint32_t> input_ids;
    std::vector<uint32_t> ref_ids;
    std::vector<uint32_t> codec_prefill_ids;
    std::vector<float> speaker_embedding;
    std::vector<float> prompt_hidden;
    std::vector<float> trailing_hidden;
    std::vector<float> tts_pad_embed;
    std::vector<uint32_t> expected_main_tokens;
    std::vector<uint32_t> expected_frame_codes;
    std::vector<uint32_t> ref_codes;
    std::vector<float> expected_prompt_hidden;
    std::vector<float> expected_trailing_hidden;
    std::vector<float> expected_tts_pad_embed;
    std::vector<float> expected_hidden;
    std::vector<float> expected_logits;
};

Qwen3TTSProfileSelection select_qwen3_tts_profile_for_input(
        const std::string& model_path,
        int reference_sample_count,
        int max_new_tokens,
        const std::string& requested_profile) {
    Qwen3TTSProfileSelection result;
    result.reference_sample_count = std::max(0, reference_sample_count);
    result.requested_new_frames = std::max(1, max_new_tokens - 1);

    json config;
    const std::string manifest_path = (std::filesystem::path(model_path) / "model.json").string();
    std::string error;
    if (!read_model_json_cached(manifest_path, config, &error)) {
        result.reason = error.empty() ? "model.json not found" : error;
        return result;
    }

    const nlohmann::json* profiles = nullptr;
    if (config.contains("profiles") && config["profiles"].is_array()) {
        profiles = &config["profiles"];
    } else if (const nlohmann::json* qwen3 = get_object_if_present(config, "qwen3_tts")) {
        if (qwen3->contains("profiles") && (*qwen3)["profiles"].is_array()) {
            profiles = &(*qwen3)["profiles"];
        }
    }
    if (!profiles || profiles->empty()) {
        result.reason = "model has no profiles[]; runtime will use root setting";
        return result;
    }

    std::string default_profile_name;
    json_get_string(config, "default_profile", default_profile_name);
    if (default_profile_name.empty()) {
        if (const nlohmann::json* qwen3 = get_object_if_present(config, "qwen3_tts")) {
            json_get_string(*qwen3, "default_profile", default_profile_name);
        }
    }

    const nlohmann::json* root_setting = find_setting(config);
    const int root_downsample = root_setting ? json_positive_int_or(*root_setting, "tokenizer_encoder_downsample", 1920) : 1920;

    struct Candidate {
        std::string name;
        int tokenizer_encoder_sample_count = 0;
        int talker_window = 0;
        int tokenizer_decoder_window = 0;
        int downsample = 1920;
        int ref_frames = 0;
        int room = 0;
        bool sample_fits = false;
        bool runnable = false;
        bool supports_requested = false;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(profiles->size());

    for (size_t i = 0; i < profiles->size(); ++i) {
        const auto& profile = (*profiles)[i];
        if (!profile.is_object()) {
            continue;
        }
        result.available_profiles.push_back(get_profile_name(profile, static_cast<int>(i)));

        nlohmann::json setting = nlohmann::json::object();
        if (root_setting) {
            setting = *root_setting;
        }
        if (profile.contains("setting")) {
            merge_json_object(setting, profile["setting"]);
        }
        if (profile.contains("settings")) {
            merge_json_object(setting, profile["settings"]);
        }
        if (profile.contains("limits") && profile["limits"].is_object()) {
            merge_json_object(setting, profile["limits"]);
        }

        Candidate c;
        c.name = result.available_profiles.back();
        c.tokenizer_encoder_sample_count = json_positive_int_or(setting, "tokenizer_encoder_sample_count", 0);
        c.talker_window = json_positive_int_or(setting, "talker_window", 0);
        c.tokenizer_decoder_window = json_positive_int_or(setting, "tokenizer_decoder_window", 0);
        c.downsample = json_positive_int_or(setting, "tokenizer_encoder_downsample", root_downsample);
        if (c.downsample <= 0) {
            c.downsample = 1920;
        }
        c.ref_frames = std::max(1, (result.reference_sample_count + c.downsample - 1) / c.downsample);
        const int prompt_len = c.ref_frames + 3 + 6;
        const int talker_room = c.talker_window > 0 ? c.talker_window - prompt_len : 0;
        const int decoder_room = c.tokenizer_decoder_window > 0 ? c.tokenizer_decoder_window - c.ref_frames : 0;
        c.room = std::min(talker_room, decoder_room);
        c.sample_fits = c.tokenizer_encoder_sample_count <= 0 || result.reference_sample_count <= c.tokenizer_encoder_sample_count;
        c.runnable = c.sample_fits && c.room > 0;
        c.supports_requested = c.runnable && c.room >= result.requested_new_frames;
        candidates.push_back(c);
    }

    auto apply_candidate = [&](const Candidate& c, const std::string& reason) {
        result.profile_name = c.name;
        result.selected = true;
        result.supports_requested_generation = c.supports_requested;
        result.will_cap_generation = c.runnable && !c.supports_requested;
        result.estimated_reference_frames = c.ref_frames;
        result.selected_generation_room = c.room;
        result.tokenizer_encoder_sample_count = c.tokenizer_encoder_sample_count;
        result.talker_window = c.talker_window;
        result.tokenizer_decoder_window = c.tokenizer_decoder_window;
        result.reason = reason;
    };

    if (!requested_profile.empty() && requested_profile != "auto") {
        std::string resolution_error;
        const std::string resolved_name = resolve_requested_profile_name(
            requested_profile,
            result.available_profiles,
            default_profile_name,
            &resolution_error);
        if (resolved_name.empty()) {
            result.reason = resolution_error.empty() ? "requested profile or alias not found" : resolution_error;
            return result;
        }
        for (const auto& c : candidates) {
            if (c.name == resolved_name) {
                apply_candidate(c, c.supports_requested ? "requested profile supports input" : "requested profile selected; input may exceed its limits");
                return result;
            }
        }
        result.reason = "requested profile or alias not found";
        return result;
    }

    const Candidate* best_supporting = nullptr;
    for (const auto& c : candidates) {
        if (!c.supports_requested) {
            continue;
        }
        if (!best_supporting ||
            c.tokenizer_encoder_sample_count < best_supporting->tokenizer_encoder_sample_count ||
            (c.tokenizer_encoder_sample_count == best_supporting->tokenizer_encoder_sample_count && c.room < best_supporting->room) ||
            (c.tokenizer_encoder_sample_count == best_supporting->tokenizer_encoder_sample_count &&
             c.room == best_supporting->room &&
             c.name == default_profile_name &&
             best_supporting->name != default_profile_name)) {
            best_supporting = &c;
        }
    }
    if (best_supporting) {
        apply_candidate(*best_supporting, "auto-selected smallest profile that supports requested input");
        return result;
    }

    const Candidate* best_runnable = nullptr;
    for (const auto& c : candidates) {
        if (!c.runnable) {
            continue;
        }
        if (!best_runnable || c.room > best_runnable->room ||
            (c.room == best_runnable->room && c.tokenizer_encoder_sample_count > best_runnable->tokenizer_encoder_sample_count) ||
            (c.room == best_runnable->room &&
             c.tokenizer_encoder_sample_count == best_runnable->tokenizer_encoder_sample_count &&
             c.name == default_profile_name &&
             best_runnable->name != default_profile_name)) {
            best_runnable = &c;
        }
    }
    if (best_runnable) {
        apply_candidate(*best_runnable, "auto-selected largest runnable profile; generation will be capped by exported windows");
        return result;
    }

    std::string default_profile = default_profile_name;
    if (default_profile.empty() && !result.available_profiles.empty()) {
        default_profile = result.available_profiles.front();
    }
    result.profile_name = default_profile;
    result.reason = "no profile can run the requested input";
    return result;
}

ncnn_qwen3_tts::ncnn_qwen3_tts(
        const std::string& model_path,
        bool use_vulkan,
        int num_threads,
        int vulkan_device,
        const std::string& profile_name,
        bool run_smoke_tests)
    : model_path_(model_path),
      requested_profile_name_(profile_name),
      run_smoke_tests_(run_smoke_tests || env_truthy("NCNN_QWEN3_TTS_RUN_SMOKE")),
      use_vulkan_(use_vulkan),
      num_threads_(num_threads > 0 ? num_threads : 4),
      vulkan_device_(vulkan_device) {
    try {
        speaker_encoder_net_ = std::make_shared<ncnn::Net>();
        talker_net_ = std::make_shared<ncnn::Net>();
        tokenizer_encoder_net_ = std::make_shared<ncnn::Net>();
        tokenizer_decoder_net_ = std::make_shared<ncnn::Net>();

        configure_deterministic_fp32_net(*speaker_encoder_net_, num_threads_, use_vulkan_, vulkan_device_);
        configure_deterministic_fp32_net(*talker_net_, num_threads_, use_vulkan_, vulkan_device_);
        configure_deterministic_fp32_net(*tokenizer_encoder_net_, num_threads_, use_vulkan_, vulkan_device_);
        configure_deterministic_fp32_net(*tokenizer_decoder_net_, num_threads_, use_vulkan_, vulkan_device_);

        load_model_json(model_path_);
    } catch (const std::exception& e) {
        ok_ = false;
        set_runtime_error(std::string("ncnn_qwen3_tts init failed: ") + e.what());
        std::cerr << e.what() << "\n";
    }
}

void ncnn_qwen3_tts::load_model_json(const std::string& model_path) {
    manifest_path_ = (std::filesystem::path(model_path) / "model.json").string();

    json config;
    std::string error;
    if (!read_model_json_cached(manifest_path_, config, &error)) {
        throw std::runtime_error("Failed to read model.json: " + manifest_path_ +
                                 (error.empty() ? std::string() : " (" + error + ")"));
    }

    if (config.contains("type") && config["type"].is_string()) {
        model_type_ = config["type"].get<std::string>();
    }
    if (config.contains("model_type") && config["model_type"].is_string()) {
        model_type_ = config["model_type"].get<std::string>();
    }

    json runtime_config = select_profile_config(
        config,
        requested_profile_name_,
        active_profile_name_,
        available_profile_names_);

    parse_manifest(runtime_config);
    tokenizer_decoder_window_ = infer_tokenizer_decoder_window(runtime_config, tokenizer_decoder_window_);
    prepare_static_generation_inputs();
    load_bpe_tokenizer(runtime_config);
    load_tokenizer_codebook_lookup(runtime_config);
    load_tokenizer_encoder_quantizer(runtime_config);
    load_talker_embedding_lookup(runtime_config);
    if (run_smoke_tests_) {
        run_talker_embedding_smoke_test();
        run_talker_stack_smoke_test();
        run_code_predictor_smoke_test();
        run_tokenizer_decoder_smoke_test();
    }
    parse_capabilities(runtime_config);
}

void ncnn_qwen3_tts::parse_manifest(const json& config) {
    required_node_names_ = {
        "speaker_encoder"
    };
    all_node_names_ = {
        "speaker_encoder",
        "talker",
        "tokenizer_encoder",
        "tokenizer_decoder"
    };
    missing_node_names_.clear();
    manifest_nodes_.clear();
    runtime_error_.clear();

    const nlohmann::json* params = find_params(config);
    const nlohmann::json* setting = find_setting(config);

    if (setting) {
        int sr = sample_rate_;
        if (json_get_int(*setting, "sample_rate", sr)) {
            sample_rate_ = std::max(1, sr);
        }
        if (setting->contains("channels") && (*setting)["channels"].is_number_integer()) {
            channels_ = std::max(1, (*setting)["channels"].get<int>());
        }
        if (setting->contains("num_quantizers") && (*setting)["num_quantizers"].is_number_integer()) {
            num_quantizers_ = std::max(1, (*setting)["num_quantizers"].get<int>());
        }
        if (setting->contains("tokenizer_decoder_window") && (*setting)["tokenizer_decoder_window"].is_number_integer()) {
            tokenizer_decoder_window_ = std::max(1, (*setting)["tokenizer_decoder_window"].get<int>());
        }
        if (setting->contains("talker_window") && (*setting)["talker_window"].is_number_integer()) {
            talker_window_ = std::max(1, (*setting)["talker_window"].get<int>());
        }
        if (setting->contains("code_predictor_window") && (*setting)["code_predictor_window"].is_number_integer()) {
            code_predictor_window_ = std::max(1, (*setting)["code_predictor_window"].get<int>());
        }
        if (setting->contains("tokenizer_encoder_sample_count") && (*setting)["tokenizer_encoder_sample_count"].is_number_integer()) {
            tokenizer_encoder_sample_count_ = std::max(1, (*setting)["tokenizer_encoder_sample_count"].get<int>());
        }
        if (setting->contains("speaker_encoder_frames") && (*setting)["speaker_encoder_frames"].is_number_integer()) {
            speaker_encoder_frames_ = std::max(1, (*setting)["speaker_encoder_frames"].get<int>());
        }
    }

    if (!params) {
        set_runtime_error("model.json missing params / qwen3_tts.params");
        ok_ = false;
        return;
    }

    add_node("speaker_encoder", *params, true);
    add_node("talker", *params, false);
    add_node("tokenizer_encoder", *params, false);
    add_node("tokenizer_decoder", *params, false);

    std::vector<std::string> extra_names;
    for (auto it = params->begin(); it != params->end(); ++it) {
        if (!it.value().is_object()) {
            continue;
        }
        const std::string logical_name = it.key();
        if (manifest_nodes_.find(logical_name) != manifest_nodes_.end()) {
            continue;
        }
        extra_names.push_back(logical_name);
    }
    std::sort(extra_names.begin(), extra_names.end());
    for (const auto& logical_name : extra_names) {
        add_node(logical_name, *params, false);
        all_node_names_.push_back(logical_name);
    }
}

void ncnn_qwen3_tts::parse_capabilities(const json& config) {
    capabilities_.clear();
    capability_order_.clear();

    auto add_capability = [&](Qwen3TTSCapability cap) {
        cap.name = canonicalize_tts_mode(cap.name);
        if (cap.name.empty()) {
            return;
        }
        if (cap.status.empty()) {
            cap.status = "blocked";
        }
        if (cap.name == "voice_clone" && capability_status_ready(cap.status) && !voice_clone_runtime_ready()) {
            cap.status = "missing_modules";
            const std::string suffix = "runtime components for raw voice clone are not fully loaded";
            cap.reason = cap.reason.empty() ? suffix : (cap.reason + "; " + suffix);
        }
        if (cap.profiles.empty() && capability_status_ready(cap.status)) {
            if (!active_profile_name_.empty()) {
                cap.profiles.push_back(active_profile_name_);
            } else {
                cap.profiles = available_profile_names_;
            }
        }
        if (capabilities_.find(cap.name) == capabilities_.end()) {
            capability_order_.push_back(cap.name);
        }
        capabilities_[cap.name] = std::move(cap);
    };

    std::string root_native_frontend;
    if (config.contains("native_frontend")) {
        if (config["native_frontend"].is_string()) {
            root_native_frontend = config["native_frontend"].get<std::string>();
        } else if (config["native_frontend"].is_object()) {
            json_get_string(config["native_frontend"], "path", root_native_frontend);
            if (root_native_frontend.empty()) {
                json_get_string(config["native_frontend"], "name", root_native_frontend);
            }
        }
    }
    if (root_native_frontend.empty()) {
        root_native_frontend = "tokenizer_encoder_latent_plus_cpp_mimi_rvq";
    }

    if (const nlohmann::json* caps = find_capabilities(config)) {
        for (auto it = caps->begin(); it != caps->end(); ++it) {
            if (!it.value().is_object()) {
                continue;
            }
            Qwen3TTSCapability cap;
            cap.name = it.key();
            json_get_string(it.value(), "status", cap.status);
            json_get_string(it.value(), "reason", cap.reason);
            if (cap.reason.empty()) {
                json_get_string(it.value(), "notes", cap.reason);
            }
            json_get_string(it.value(), "native_frontend", cap.native_frontend);
            if (cap.native_frontend.empty()) {
                cap.native_frontend = root_native_frontend;
            }
            cap.profiles = json_get_string_array(it.value(), "profiles");
            add_capability(std::move(cap));
        }
    }

    if (capabilities_.find("voice_clone") == capabilities_.end()) {
        Qwen3TTSCapability cap;
        cap.name = "voice_clone";
        cap.status = voice_clone_runtime_ready() ? "ready" : "missing_modules";
        cap.reason = voice_clone_runtime_ready()
            ? "raw deterministic voice clone is supported for inputs fitting exported profiles"
            : "runtime components for raw voice clone are not fully loaded";
        cap.native_frontend = root_native_frontend;
        if (!active_profile_name_.empty()) {
            cap.profiles.push_back(active_profile_name_);
        } else {
            cap.profiles = available_profile_names_;
        }
        add_capability(std::move(cap));
    }

    auto add_blocked_if_missing = [&](const std::string& name, const std::string& reason) {
        if (capabilities_.find(name) != capabilities_.end()) {
            return;
        }
        Qwen3TTSCapability cap;
        cap.name = name;
        cap.status = "blocked";
        cap.reason = reason;
        cap.native_frontend = root_native_frontend;
        add_capability(std::move(cap));
    };
    add_blocked_if_missing(
        "custom_voice",
        "requires Qwen3-TTS CustomVoice source weights plus export/runtime support for speaker-id and instruct prompt generation");
    add_blocked_if_missing(
        "voice_design",
        "requires Qwen3-TTS VoiceDesign source weights plus export/runtime support for natural-language style instructions");
    add_blocked_if_missing(
        "streaming",
        "true streaming generation is not implemented; current runtime uses fixed-window non-streaming greedy generation");
    add_blocked_if_missing(
        "full_tokenizer_encoder_graph",
        "current native frontend uses tokenizer_encoder_latent plus C++ Mimi RVQ; full pnnx tokenizer encoder graph still needs non-native op removal");
}

void ncnn_qwen3_tts::add_node(const std::string& logical_name,
                              const json& params,
                              bool required) {
    std::vector<std::string> param_keys;
    std::vector<std::string> bin_keys;
    assign_node_candidates(param_keys, bin_keys, logical_name);

    Qwen3TTSManifestNode node;
    node.logical_name = logical_name;
    node.required = required;

    auto assign_by_candidates = [&](std::string& out, const std::vector<std::string>& keys, bool is_param) {
        if (!out.empty()) {
            return;
        }
        for (const auto& key : keys) {
            if (params.contains(key) && params[key].is_string()) {
                out = params[key].get<std::string>();
                return;
            }
        }
        if (params.contains(logical_name) && params[logical_name].is_object()) {
            const auto& logical_params = params[logical_name];
            if (is_param && logical_params.contains("param") && logical_params["param"].is_string()) {
                out = logical_params["param"].get<std::string>();
            }
            if (!is_param && logical_params.contains("bin") && logical_params["bin"].is_string()) {
                out = logical_params["bin"].get<std::string>();
            }
            for (const auto& key : keys) {
                if (logical_params.contains(key) && logical_params[key].is_string()) {
                    out = logical_params[key].get<std::string>();
                    return;
                }
            }
        }
    };

    assign_by_candidates(node.param_file, param_keys, true);
    assign_by_candidates(node.bin_file, bin_keys, false);

    if (node.param_file.empty() || node.bin_file.empty()) {
        node.loaded = false;
    } else {
        const std::string param_path = resolve_path(node.param_file);
        const std::string bin_path = resolve_path(node.bin_file);
        node.loaded = load_graph(logical_name, param_path, bin_path, required);
    }

    if (required && !node.loaded) {
        update_missing_node(logical_name);
    }
    manifest_nodes_[logical_name] = node;
}

bool ncnn_qwen3_tts::load_graph(const std::string& logical_name, const std::string& param_path, const std::string& bin_path, bool required) {
    if (param_path.empty() || bin_path.empty()) {
        if (required) {
            set_runtime_error("Missing param/bin path for node: " + logical_name);
        }
        return false;
    }

    if (!std::filesystem::exists(param_path)) {
        if (required) {
            set_runtime_error("ncnn param missing for " + logical_name + ": " + param_path);
        }
        return false;
    }
    if (!std::filesystem::exists(bin_path)) {
        if (required) {
            set_runtime_error("ncnn bin missing for " + logical_name + ": " + bin_path);
        }
        return false;
    }

    ncnn::Net* target = nullptr;
    if (logical_name == "speaker_encoder") target = speaker_encoder_net_.get();
    else if (logical_name == "talker") target = talker_net_.get();
    else if (logical_name == "tokenizer_encoder") target = tokenizer_encoder_net_.get();
    else if (logical_name == "tokenizer_decoder") target = tokenizer_decoder_net_.get();

    if (!target) {
        auto& extra = extra_nets_[logical_name];
        if (!extra) {
            extra = std::make_shared<ncnn::Net>();
            configure_deterministic_fp32_net(*extra, num_threads_, use_vulkan_, vulkan_device_);
        }
        target = extra.get();
    }

    if (target->load_param(param_path.c_str()) != 0 || target->load_model(bin_path.c_str()) != 0) {
        if (required) {
            set_runtime_error("Failed to load ncnn graph for " + logical_name + " from " + param_path + " / " + bin_path);
        }
        return false;
    }

    return true;
}

void ncnn_qwen3_tts::run_talker_stack_smoke_test() {
    talker_stack_smoke_report_.clear();

    std::vector<std::string> layer_names;
    for (int i = 0; i < 128; i++) {
        char name[64];
        std::snprintf(name, sizeof(name), "talker_decoder_layer_%02d", i);
        const auto node_it = manifest_nodes_.find(name);
        if (node_it == manifest_nodes_.end() || !node_it->second.loaded) {
            break;
        }
        const auto net_it = extra_nets_.find(name);
        if (net_it == extra_nets_.end() || !net_it->second) {
            break;
        }
        layer_names.emplace_back(name);
    }

    if (layer_names.empty()) {
        return;
    }

    const int frames = std::max(1, talker_window_);
    ncnn::Mat hidden(1024, frames);
    ncnn::Mat mask(frames, frames, 1);
    ncnn::Mat cos(128, frames, 1);
    ncnn::Mat sin(128, frames, 1);
    hidden.fill(0.f);
    mask.fill(0.f);
    cos.fill(1.f);
    sin.fill(0.f);

    for (const auto& name : layer_names) {
        auto net_it = extra_nets_.find(name);
        ncnn::Extractor ex = net_it->second->create_extractor();
        ex.input("in0", hidden);
        ex.input("in1", mask);
        ex.input("in2", cos);
        ex.input("in3", sin);
        ncnn::Mat out;
        const int ret = ex.extract("out0", out);
        if (ret != 0 || out.empty()) {
            std::ostringstream ss;
            ss << "Talker stack smoke: failed at " << name << " ret=" << ret;
            talker_stack_smoke_report_ = ss.str();
            return;
        }
        hidden = out;
    }

    bool final_norm_ran = false;
    const auto final_node_it = manifest_nodes_.find("talker_final_norm");
    const auto final_net_it = extra_nets_.find("talker_final_norm");
    if (final_node_it != manifest_nodes_.end() && final_node_it->second.loaded &&
        final_net_it != extra_nets_.end() && final_net_it->second) {
        ncnn::Extractor ex = final_net_it->second->create_extractor();
        ex.input("in0", hidden);
        ncnn::Mat out;
        const int ret = ex.extract("out0", out);
        if (ret != 0 || out.empty()) {
            std::ostringstream ss;
            ss << "Talker stack smoke: failed at talker_final_norm ret=" << ret;
            talker_stack_smoke_report_ = ss.str();
            return;
        }
        hidden = out;
        final_norm_ran = true;
    }

    std::ostringstream ss;
    ss << "Talker stack smoke: ran " << layer_names.size() << " decoder layer(s)";
    if (final_norm_ran) {
        ss << " + final_norm";
    }
    ss << ", output dims=" << hidden.dims
       << " w=" << hidden.w
       << " h=" << hidden.h
       << " c=" << hidden.c;
    talker_stack_smoke_report_ = ss.str();
}

void ncnn_qwen3_tts::run_code_predictor_smoke_test() {
    code_predictor_smoke_report_.clear();

    std::vector<std::string> layer_names;
    for (int i = 0; i < 128; i++) {
        char name[64];
        std::snprintf(name, sizeof(name), "talker_code_predictor_layer_%02d", i);
        const auto node_it = manifest_nodes_.find(name);
        const auto net_it = extra_nets_.find(name);
        if (node_it == manifest_nodes_.end() || !node_it->second.loaded || net_it == extra_nets_.end() || !net_it->second) {
            break;
        }
        layer_names.emplace_back(name);
    }
    if (layer_names.empty()) {
        return;
    }

    std::vector<std::string> head_names;
    for (int i = 0; i < 128; i++) {
        char name[64];
        std::snprintf(name, sizeof(name), "talker_code_predictor_head_%02d", i);
        const auto node_it = manifest_nodes_.find(name);
        const auto net_it = extra_nets_.find(name);
        if (node_it == manifest_nodes_.end() || !node_it->second.loaded || net_it == extra_nets_.end() || !net_it->second) {
            break;
        }
        head_names.emplace_back(name);
    }

    const int frames = std::max(1, code_predictor_window_);
    ncnn::Mat hidden(1024, frames);
    ncnn::Mat mask(frames, frames, 1);
    ncnn::Mat cos(128, frames, 1);
    ncnn::Mat sin(128, frames, 1);
    hidden.fill(0.f);
    mask.fill(0.f);
    cos.fill(1.f);
    sin.fill(0.f);

    ncnn::Mat out;
    for (const auto& name : layer_names) {
        auto net_it = extra_nets_.find(name);
        ncnn::Extractor ex = net_it->second->create_extractor();
        ex.input("in0", hidden);
        ex.input("in1", mask);
        ex.input("in2", cos);
        ex.input("in3", sin);
        const int ret = ex.extract("out0", out);
        if (ret != 0 || out.empty()) {
            std::ostringstream ss;
            ss << "Code predictor smoke: failed at " << name << " ret=" << ret;
            code_predictor_smoke_report_ = ss.str();
            return;
        }
        hidden = out;
    }

    bool final_norm_ran = false;
    const auto final_node_it = manifest_nodes_.find("talker_code_predictor_final_norm");
    const auto final_net_it = extra_nets_.find("talker_code_predictor_final_norm");
    if (final_node_it != manifest_nodes_.end() && final_node_it->second.loaded &&
        final_net_it != extra_nets_.end() && final_net_it->second) {
        ncnn::Extractor ex = final_net_it->second->create_extractor();
        ex.input("in0", hidden);
        const int ret = ex.extract("out0", out);
        if (ret != 0 || out.empty()) {
            std::ostringstream ss;
            ss << "Code predictor smoke: failed at talker_code_predictor_final_norm ret=" << ret;
            code_predictor_smoke_report_ = ss.str();
            return;
        }
        hidden = out;
        final_norm_ran = true;
    }

    ncnn::Mat last_head_out;
    for (const auto& name : head_names) {
        auto net_it = extra_nets_.find(name);
        ncnn::Extractor ex = net_it->second->create_extractor();
        ex.input("in0", hidden);
        const int ret = ex.extract("out0", out);
        if (ret != 0 || out.empty()) {
            std::ostringstream ss;
            ss << "Code predictor smoke: failed at " << name << " ret=" << ret;
            code_predictor_smoke_report_ = ss.str();
            return;
        }
        last_head_out = out;
    }

    std::ostringstream ss;
    ss << "Code predictor smoke: ran " << layer_names.size() << " decoder layer(s)";
    if (final_norm_ran) {
        ss << " + final_norm";
    }
    ss << " + " << head_names.size() << " head(s)";
    if (!last_head_out.empty()) {
        ss << ", last head dims=" << last_head_out.dims
           << " w=" << last_head_out.w
           << " h=" << last_head_out.h
           << " c=" << last_head_out.c;
    } else {
        ss << ", output dims=" << hidden.dims
           << " w=" << hidden.w
           << " h=" << hidden.h
           << " c=" << hidden.c;
    }
    code_predictor_smoke_report_ = ss.str();
}

ncnn::Mat ncnn_qwen3_tts::decode_tokenizer_codebook_lookup(const std::vector<int>& codes, int frame_count) const {
    if (!tokenizer_codebook_loaded_) {
        return {};
    }
    if (frame_count <= 0 || codebook_num_quantizers_ <= 0 || codebook_size_ <= 0 ||
        codebook_dim_ <= 0 || codebook_output_dim_ <= 0) {
        return {};
    }
    if (static_cast<int>(codes.size()) != codebook_num_quantizers_ * frame_count) {
        return {};
    }

    ncnn::Mat quantized(frame_count, codebook_output_dim_);
    quantized.fill(0.f);
    std::vector<float> rest_accum(static_cast<size_t>(codebook_dim_), 0.f);

    auto table_ptr = [&](int quantizer_index, int code) -> const float* {
        const int clamped = std::max(0, std::min(codebook_size_ - 1, code));
        const size_t offset = (static_cast<size_t>(quantizer_index) * codebook_size_ + clamped) * codebook_dim_;
        return codebook_tables_.data() + offset;
    };

    for (int t = 0; t < frame_count; ++t) {
        const int first_code = codes[t];
        const float* first_table = table_ptr(0, first_code);
        std::fill(rest_accum.begin(), rest_accum.end(), 0.f);
        for (int q = codebook_semantic_quantizers_; q < codebook_num_quantizers_; ++q) {
            const int code = codes[q * frame_count + t];
            const float* table = table_ptr(q, code);
            for (int k = 0; k < codebook_dim_; ++k) {
                rest_accum[static_cast<size_t>(k)] += table[k];
            }
        }

        for (int o = 0; o < codebook_output_dim_; ++o) {
            const float* first_w = codebook_first_proj_.data() + static_cast<size_t>(o) * codebook_dim_;
            const float* rest_w = codebook_rest_proj_.data() + static_cast<size_t>(o) * codebook_dim_;
            float value = 0.f;
            for (int k = 0; k < codebook_dim_; ++k) {
                value += first_w[k] * first_table[k] + rest_w[k] * rest_accum[static_cast<size_t>(k)];
            }
            quantized.row(o)[t] = value;
        }
    }

    return quantized;
}

std::vector<uint32_t> ncnn_qwen3_tts::encode_reference_audio_codes(const std::vector<float>& mono_audio, int& frame_count) const {
    frame_count = 0;
    if (mono_audio.empty()) {
        throw std::runtime_error("Reference audio is empty.");
    }
    if (!tokenizer_encoder_quantizer_loaded_) {
        throw std::runtime_error("Tokenizer encoder quantizer is not loaded.\n" + dry_run_report());
    }
    const auto node_it = manifest_nodes_.find("tokenizer_encoder_latent");
    const auto net_it = extra_nets_.find("tokenizer_encoder_latent");
    if (node_it == manifest_nodes_.end() || !node_it->second.loaded ||
        net_it == extra_nets_.end() || !net_it->second) {
        throw std::runtime_error("tokenizer_encoder_latent ncnn graph is not loaded.\n" + dry_run_report());
    }
    if (encoder_quantizer_num_quantizers_ != codebook_num_quantizers_) {
        throw std::runtime_error("Encoder quantizer count does not match decoder quantizer count.");
    }

    const int valid_sample_count = static_cast<int>(mono_audio.size());
    const int sample_count = tokenizer_encoder_sample_count_ > 0
        ? tokenizer_encoder_sample_count_
        : valid_sample_count;
    if (valid_sample_count > sample_count) {
        std::ostringstream ss;
        ss << "Reference audio has " << valid_sample_count
           << " samples, but tokenizer_encoder_latent was exported for "
           << sample_count << " samples. Export a larger tokenizer encoder bucket.";
        throw std::runtime_error(ss.str());
    }
    ncnn::Mat input(sample_count);
    ncnn::Mat mask(sample_count);
    float* input_ptr = reinterpret_cast<float*>(input.data);
    float* mask_ptr = reinterpret_cast<float*>(mask.data);
    for (int i = 0; i < sample_count; ++i) {
        if (i < valid_sample_count) {
            input_ptr[i] = mono_audio[static_cast<size_t>(i)];
            mask_ptr[i] = 1.f;
        } else {
            input_ptr[i] = 0.f;
            mask_ptr[i] = 0.f;
        }
    }

    ncnn::Extractor ex = net_it->second->create_extractor();
    ex.input("in0", input);
    ex.input("in1", mask);
    ncnn::Mat latent;
    ncnn::Mat lengths;
    const int ret0 = ex.extract("out0", latent);
    const int ret1 = ex.extract("out1", lengths);
    if (ret0 != 0 || ret1 != 0 || latent.empty() || lengths.empty()) {
        std::ostringstream ss;
        ss << "tokenizer_encoder_latent ncnn extract failed: ret0=" << ret0 << " ret1=" << ret1;
        throw std::runtime_error(ss.str());
    }

    const int latent_total = static_cast<int>(latent.total());
    if (encoder_quantizer_input_dim_ <= 0 || latent_total % encoder_quantizer_input_dim_ != 0) {
        std::ostringstream ss;
        ss << "tokenizer_encoder_latent output shape is incompatible with quantizer input_dim="
           << encoder_quantizer_input_dim_ << " total=" << latent_total;
        throw std::runtime_error(ss.str());
    }
    int latent_frames = latent_total / encoder_quantizer_input_dim_;
    const float* len_ptr = reinterpret_cast<const float*>(lengths.data);
    int valid_frames = static_cast<int>(std::llround(len_ptr[0]));
    if (valid_frames <= 0) {
        valid_frames = (valid_sample_count + encoder_quantizer_downsample_rate_ - 1) / encoder_quantizer_downsample_rate_;
    }
    frame_count = std::max(1, std::min(latent_frames, valid_frames));

    const float* latent_ptr = reinterpret_cast<const float*>(latent.data);
    const int input_dim = encoder_quantizer_input_dim_;
    const int code_dim = encoder_quantizer_codebook_dim_;
    const int codebook_size = encoder_quantizer_codebook_size_;
    const int quantizers = encoder_quantizer_num_quantizers_;
    std::vector<uint32_t> codes(static_cast<size_t>(frame_count) * static_cast<size_t>(quantizers), 0);
    std::vector<float> projected(static_cast<size_t>(code_dim));
    std::vector<float> residual(static_cast<size_t>(code_dim));

    auto latent_value = [&](int t, int d) -> float {
        return latent_ptr[static_cast<size_t>(d) * static_cast<size_t>(latent_frames) + static_cast<size_t>(t)];
    };
    auto project = [&](const std::vector<float>& weights, int t, std::vector<float>& out) {
        for (int k = 0; k < code_dim; ++k) {
            const float* row = weights.data() + static_cast<size_t>(k) * static_cast<size_t>(input_dim);
            double sum = 0.0;
            for (int d = 0; d < input_dim; ++d) {
                sum += static_cast<double>(row[d]) * static_cast<double>(latent_value(t, d));
            }
            out[static_cast<size_t>(k)] = static_cast<float>(sum);
        }
    };
    auto table_ptr = [&](int q, int code) -> const float* {
        return encoder_quantizer_tables_.data() +
               (static_cast<size_t>(q) * static_cast<size_t>(codebook_size) + static_cast<size_t>(code)) *
                   static_cast<size_t>(code_dim);
    };
    auto nearest_code = [&](int q, const std::vector<float>& vec) -> int {
        double vec_norm = 0.0;
        for (int k = 0; k < code_dim; ++k) {
            vec_norm += static_cast<double>(vec[static_cast<size_t>(k)]) *
                        static_cast<double>(vec[static_cast<size_t>(k)]);
        }
        int best = 0;
        double best_dist = std::numeric_limits<double>::infinity();
        const size_t norm_base = static_cast<size_t>(q) * static_cast<size_t>(codebook_size);
        for (int code = 0; code < codebook_size; ++code) {
            const float* table = table_ptr(q, code);
            double dot = 0.0;
            for (int k = 0; k < code_dim; ++k) {
                dot += static_cast<double>(vec[static_cast<size_t>(k)]) * static_cast<double>(table[k]);
            }
            const double dist = vec_norm + static_cast<double>(encoder_quantizer_table_norms_[norm_base + static_cast<size_t>(code)]) -
                                2.0 * dot;
            if (dist < best_dist) {
                best_dist = dist;
                best = code;
            }
        }
        return best;
    };

    for (int t = 0; t < frame_count; ++t) {
        project(encoder_quantizer_semantic_proj_, t, projected);
        residual = projected;
        for (int q = 0; q < encoder_quantizer_semantic_quantizers_; ++q) {
            const int code = nearest_code(q, residual);
            codes[static_cast<size_t>(t) * static_cast<size_t>(quantizers) + static_cast<size_t>(q)] =
                static_cast<uint32_t>(code);
            const float* table = table_ptr(q, code);
            for (int k = 0; k < code_dim; ++k) {
                residual[static_cast<size_t>(k)] -= table[k];
            }
        }

        project(encoder_quantizer_acoustic_proj_, t, projected);
        residual = projected;
        for (int q = encoder_quantizer_semantic_quantizers_; q < quantizers; ++q) {
            const int code = nearest_code(q, residual);
            codes[static_cast<size_t>(t) * static_cast<size_t>(quantizers) + static_cast<size_t>(q)] =
                static_cast<uint32_t>(code);
            const float* table = table_ptr(q, code);
            for (int k = 0; k < code_dim; ++k) {
                residual[static_cast<size_t>(k)] -= table[k];
            }
        }
    }

    return codes;
}

std::pair<std::string, std::shared_ptr<ncnn::Net>> ncnn_qwen3_tts::speaker_encoder_for_frame_count(int frame_count) const {
    if (frame_count > 0) {
        const std::string exact_name = "speaker_encoder_" + std::to_string(frame_count);
        const auto node_it = manifest_nodes_.find(exact_name);
        const auto net_it = extra_nets_.find(exact_name);
        if (node_it != manifest_nodes_.end() && node_it->second.loaded &&
            net_it != extra_nets_.end() && net_it->second) {
            return {exact_name, net_it->second};
        }
        if (speaker_encoder_frames_ > 0 && frame_count != speaker_encoder_frames_) {
            return {exact_name, std::shared_ptr<ncnn::Net>()};
        }
    }
    return {"speaker_encoder", speaker_encoder_net_};
}

std::vector<float> ncnn_qwen3_tts::extract_speaker_embedding(const std::vector<float>& mono_audio) const {
    if (mono_audio.empty()) {
        throw std::runtime_error("Reference audio is empty.");
    }

    constexpr int n_fft = 1024;
    constexpr int hop = 256;
    constexpr int n_mels = 128;
    constexpr int bins = n_fft / 2 + 1;
    constexpr double pi = 3.141592653589793238462643383279502884;
    const int pad = (n_fft - hop) / 2;
    const int frames = speaker_mel_frame_count_for_samples(mono_audio.size());
    const auto selected_speaker_encoder = speaker_encoder_for_frame_count(frames);
    if (!selected_speaker_encoder.second) {
        throw std::runtime_error(selected_speaker_encoder.first + " ncnn graph is not loaded.\n" + dry_run_report());
    }

    auto reflect_sample = [&](int padded_index) -> float {
        const int n = static_cast<int>(mono_audio.size());
        int idx = padded_index - pad;
        while (idx < 0 || idx >= n) {
            if (idx < 0) {
                idx = -idx;
            } else {
                idx = 2 * n - idx - 2;
            }
        }
        return mono_audio[static_cast<size_t>(idx)];
    };

    const std::vector<float>& window = speaker_hann_window();
    const std::vector<float>& mel_basis = speaker_mel_basis();

    std::vector<float> magnitude(static_cast<size_t>(bins));
    ncnn::Mat mel(n_mels, frames);
    for (int t = 0; t < frames; ++t) {
        const int start = t * hop;
        for (int b = 0; b < bins; ++b) {
            double real = 0.0;
            double imag = 0.0;
            for (int n = 0; n < n_fft; ++n) {
                const double sample = static_cast<double>(reflect_sample(start + n)) *
                                      static_cast<double>(window[static_cast<size_t>(n)]);
                const double angle = -2.0 * pi * static_cast<double>(b) * static_cast<double>(n) /
                                     static_cast<double>(n_fft);
                real += sample * std::cos(angle);
                imag += sample * std::sin(angle);
            }
            magnitude[static_cast<size_t>(b)] = static_cast<float>(std::sqrt(real * real + imag * imag + 1e-9));
        }

        float* row = mel.row(t);
        for (int m = 0; m < n_mels; ++m) {
            double value = 0.0;
            const float* basis = mel_basis.data() + static_cast<size_t>(m) * static_cast<size_t>(bins);
            for (int b = 0; b < bins; ++b) {
                value += static_cast<double>(basis[b]) * static_cast<double>(magnitude[static_cast<size_t>(b)]);
            }
            row[m] = static_cast<float>(std::log(std::max(value, 1e-5)));
        }
    }

    ncnn::Extractor ex = selected_speaker_encoder.second->create_extractor();
    ex.input("in0", mel);
    ncnn::Mat out;
    const int ret = ex.extract("out0", out);
    if (ret != 0 || out.empty()) {
        std::ostringstream ss;
        ss << "speaker_encoder ncnn extract failed: ret=" << ret;
        throw std::runtime_error(ss.str());
    }
    if (talker_codec_dim_ <= 0 || static_cast<int>(out.total()) < talker_codec_dim_) {
        throw std::runtime_error("speaker_encoder output is smaller than expected talker hidden dimension.");
    }
    const float* ptr = reinterpret_cast<const float*>(out.data);
    return std::vector<float>(ptr, ptr + talker_codec_dim_);
}

ncnn_qwen3_tts::talker_generation_payload ncnn_qwen3_tts::build_raw_prompt_generation_payload(
        const std::vector<int>& input_ids,
        const std::vector<int>& ref_ids,
        const std::vector<uint32_t>& ref_codes,
        int ref_frame_count,
        const std::vector<float>& speaker_embedding,
        int frame_count,
        bool include_report) const {
    if (input_ids.empty() || ref_ids.empty()) {
        throw std::runtime_error("Raw prompt replay payload requires non-empty text ids.");
    }
    if (ref_frame_count <= 0 || frame_count <= 0) {
        throw std::runtime_error("Raw prompt replay payload requires positive reference and generation frame counts.");
    }
    const int quantizers = codebook_num_quantizers_;
    const int head_count = quantizers - 1;
    const int hidden_size = talker_codec_dim_;
    const int talker_vocab = talker_codec_vocab_;
    const int code_predictor_vocab = code_predictor_embedding_vocab_;
    if (quantizers <= 0 || hidden_size <= 0 || talker_vocab <= 0 || code_predictor_vocab <= 0) {
        throw std::runtime_error("Raw prompt replay payload requires loaded codebook and embedding metadata.");
    }
    if (static_cast<int>(ref_codes.size()) != ref_frame_count * quantizers) {
        throw std::runtime_error("Raw prompt replay ref_code shape mismatch.");
    }
    if (static_cast<int>(speaker_embedding.size()) != hidden_size) {
        throw std::runtime_error("Raw prompt replay speaker embedding shape mismatch.");
    }

    auto count_modules = [&](const char* fmt) -> int {
        int count = 0;
        for (int i = 0; i < 128; ++i) {
            char name[64];
            std::snprintf(name, sizeof(name), fmt, i);
            const auto node_it = manifest_nodes_.find(name);
            const auto net_it = extra_nets_.find(name);
            if (node_it == manifest_nodes_.end() || !node_it->second.loaded ||
                net_it == extra_nets_.end() || !net_it->second) {
                break;
            }
            ++count;
        }
        return count;
    };

    const int talker_layer_count = count_modules("talker_decoder_layer_%02d");
    const int code_predictor_layer_count = count_modules("talker_code_predictor_layer_%02d");
    const int codec_prefill_len = 3;
    const int codec_lens = ref_frame_count + 1;
    const int prompt_len = ref_frame_count + codec_prefill_len + 6;
    const int ref_text_len = static_cast<int>(ref_ids.size()) - 5;
    const int input_text_len = static_cast<int>(input_ids.size()) - 8;
    if (ref_text_len < 0 || input_text_len < 0) {
        throw std::runtime_error("Raw prompt replay ids are too short for Qwen3-TTS assistant wrappers.");
    }
    const int icl_text_len = ref_text_len + input_text_len + 1;
    const int trailing_len = std::max(1, icl_text_len - codec_lens);
    constexpr int talker_head_dim = 128;
    constexpr int code_predictor_head_dim = 128;
    if (talker_layer_count <= 0 || code_predictor_layer_count <= 0) {
        throw std::runtime_error("Raw prompt replay requires split talker and code-predictor layers.");
    }
    if (prompt_len + frame_count > talker_window_) {
        std::ostringstream ss;
        ss << "Raw prompt length " << prompt_len << " + frames " << frame_count
           << " exceeds exported talker_window " << talker_window_ << ".";
        throw std::runtime_error(ss.str());
    }
    if (code_predictor_window_ < quantizers) {
        throw std::runtime_error("Raw prompt replay code_predictor_window is smaller than quantizer count.");
    }

    ncnn::Mat talker_mask = talker_mask_.empty() ? build_causal_mask(talker_window_) : talker_mask_;
    ncnn::Mat talker_cos = talker_rotary_cos_;
    ncnn::Mat talker_sin = talker_rotary_sin_;
    if (talker_cos.empty() || talker_sin.empty()) {
        build_rotary_inputs(talker_window_, talker_head_dim, 1000000.f, talker_cos, talker_sin);
    }
    ncnn::Mat cp_mask = code_predictor_mask_.empty() ? build_causal_mask(code_predictor_window_) : code_predictor_mask_;
    ncnn::Mat cp_cos = code_predictor_rotary_cos_;
    ncnn::Mat cp_sin = code_predictor_rotary_sin_;
    if (cp_cos.empty() || cp_sin.empty()) {
        build_rotary_inputs(code_predictor_window_, code_predictor_head_dim, 1000000.f, cp_cos, cp_sin);
    }

    std::vector<uint32_t> input_ids_u32;
    input_ids_u32.reserve(input_ids.size());
    for (int id : input_ids) {
        input_ids_u32.push_back(static_cast<uint32_t>(std::max(0, id)));
    }
    std::vector<uint32_t> ref_ids_u32;
    ref_ids_u32.reserve(ref_ids.size());
    for (int id : ref_ids) {
        ref_ids_u32.push_back(static_cast<uint32_t>(std::max(0, id)));
    }
    const std::vector<uint32_t> codec_prefill_ids = {
        static_cast<uint32_t>(codec_nothink_id_),
        static_cast<uint32_t>(codec_think_bos_id_),
        static_cast<uint32_t>(codec_think_eos_id_),
    };

    talker_generation_payload payload;
    payload.build_prompt_replay = true;
    payload.prompt_len = prompt_len;
    payload.frame_count = frame_count;
    payload.head_count = head_count;
    payload.talker_window = talker_window_;
    payload.code_predictor_window = code_predictor_window_;
    payload.hidden_size = hidden_size;
    payload.talker_vocab = talker_vocab;
    payload.code_predictor_vocab = code_predictor_vocab;
    payload.talker_head_dim = talker_head_dim;
    payload.code_predictor_head_dim = code_predictor_head_dim;
    payload.talker_layer_count = talker_layer_count;
    payload.code_predictor_layer_count = code_predictor_layer_count;
    payload.trailing_len = trailing_len;
    payload.ref_frame_count = ref_frame_count;
    payload.quantizer_count = quantizers;
    payload.codec_prefill_len = static_cast<int>(codec_prefill_ids.size());
    payload.talker_mask = talker_mask;
    payload.talker_cos = talker_cos;
    payload.talker_sin = talker_sin;
    payload.code_predictor_mask = cp_mask;
    payload.code_predictor_cos = cp_cos;
    payload.code_predictor_sin = cp_sin;
    payload.input_ids = std::move(input_ids_u32);
    payload.ref_ids = std::move(ref_ids_u32);
    payload.codec_prefill_ids = codec_prefill_ids;
    payload.ref_codes = ref_codes;
    payload.speaker_embedding = speaker_embedding;
    if (include_report) {
        payload.expected_prompt_hidden.assign(
            static_cast<size_t>(prompt_len) * static_cast<size_t>(hidden_size), 0.f);
        payload.expected_trailing_hidden.assign(
            static_cast<size_t>(trailing_len) * static_cast<size_t>(hidden_size), 0.f);
        payload.expected_tts_pad_embed.assign(static_cast<size_t>(hidden_size), 0.f);
        payload.expected_main_tokens.assign(static_cast<size_t>(frame_count + 1), 0);
        payload.expected_frame_codes.assign(
            static_cast<size_t>(frame_count) * static_cast<size_t>(quantizers), 0);
        payload.expected_hidden.assign(
            static_cast<size_t>(frame_count + 1) * static_cast<size_t>(hidden_size), 0.f);
        payload.expected_logits.assign(
            static_cast<size_t>(frame_count + 1) * static_cast<size_t>(talker_vocab), 0.f);
    }
    return payload;
}

ncnn::Mat ncnn_qwen3_tts::build_causal_mask(int seq_len) const {
    ncnn::Mat mask(seq_len, seq_len, 1);
    const float blocked = -std::numeric_limits<float>::max();
    for (int y = 0; y < seq_len; ++y) {
        float* row = mask.channel(0).row(y);
        for (int x = 0; x < seq_len; ++x) {
            row[x] = x > y ? blocked : 0.f;
        }
    }
    return mask;
}

void ncnn_qwen3_tts::build_rotary_inputs(int seq_len, int head_dim, float rope_theta, ncnn::Mat& cos, ncnn::Mat& sin) const {
    cos.create(head_dim, seq_len, 1);
    sin.create(head_dim, seq_len, 1);

    for (int t = 0; t < seq_len; ++t) {
        float* cos_row = cos.channel(0).row(t);
        float* sin_row = sin.channel(0).row(t);
        for (int i = 0; i < head_dim / 2; ++i) {
            const float inv_freq = 1.f / std::pow(rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
            const float angle = static_cast<float>(t) * inv_freq;
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            cos_row[i] = c;
            cos_row[i + head_dim / 2] = c;
            sin_row[i] = s;
            sin_row[i + head_dim / 2] = s;
        }
    }
}

void ncnn_qwen3_tts::build_tokenizer_decoder_rotary_inputs(int seq_len, ncnn::Mat& cos, ncnn::Mat& sin) const {
    build_rotary_inputs(seq_len, 64, 10000.f, cos, sin);
}

void ncnn_qwen3_tts::prepare_static_generation_inputs() {
    constexpr int talker_head_dim = 128;
    constexpr int code_predictor_head_dim = 128;
    talker_mask_ = build_causal_mask(std::max(1, talker_window_));
    build_rotary_inputs(std::max(1, talker_window_), talker_head_dim, 1000000.f,
                        talker_rotary_cos_, talker_rotary_sin_);
    code_predictor_mask_ = build_causal_mask(std::max(1, code_predictor_window_));
    build_rotary_inputs(std::max(1, code_predictor_window_), code_predictor_head_dim, 1000000.f,
                        code_predictor_rotary_cos_, code_predictor_rotary_sin_);
    tokenizer_decoder_mask_ = build_causal_mask(std::max(1, tokenizer_decoder_window_));
    build_tokenizer_decoder_rotary_inputs(std::max(1, tokenizer_decoder_window_),
                                          tokenizer_decoder_rotary_cos_,
                                          tokenizer_decoder_rotary_sin_);
}

Qwen3TTSResult ncnn_qwen3_tts::decode_tokenizer_codes(
        const std::vector<int>& codes_quantizer_major,
        int frame_count,
        int ref_frame_count,
        bool trim_reference) {
    const int exported_decoder_window = std::max(1, tokenizer_decoder_window_);
    if (frame_count <= 0) {
        throw std::runtime_error("Replay codec frame_count must be positive.");
    }
    if (frame_count > exported_decoder_window) {
        std::ostringstream ss;
        ss << "Replay decode currently supports at most " << exported_decoder_window
           << " codec frame(s) because tokenizer_decoder_vocoder_tail was exported with a fixed 64-frame input. "
           << "Regenerate the tail/decoder split with a longer sequence length for this trace (frames="
           << frame_count << ").";
        throw std::runtime_error(ss.str());
    }
    if (!tokenizer_codebook_loaded_) {
        throw std::runtime_error("Tokenizer decoder codebook lookup is not loaded.\n" + dry_run_report());
    }
    if (codebook_num_quantizers_ <= 0) {
        throw std::runtime_error("Tokenizer decoder codebook lookup has invalid quantizer count.");
    }
    if (static_cast<int>(codes_quantizer_major.size()) != codebook_num_quantizers_ * frame_count) {
        std::ostringstream ss;
        ss << "Replay codec shape mismatch: got " << codes_quantizer_major.size()
           << " values, expected " << (codebook_num_quantizers_ * frame_count)
           << " for quantizers=" << codebook_num_quantizers_
           << " frames=" << frame_count << ".";
        throw std::runtime_error(ss.str());
    }
    std::vector<int> window_codes(static_cast<size_t>(codebook_num_quantizers_) *
                                  static_cast<size_t>(exported_decoder_window), 0);
    for (int q = 0; q < codebook_num_quantizers_; ++q) {
        for (int t = 0; t < frame_count; ++t) {
            window_codes[static_cast<size_t>(q) * exported_decoder_window + static_cast<size_t>(t)] =
                codes_quantizer_major[static_cast<size_t>(q) * static_cast<size_t>(frame_count) + static_cast<size_t>(t)];
        }
    }

    const named_net decoder_preconv = require_loaded_extra_net(
        manifest_nodes_, extra_nets_, "tokenizer_decoder_preconv", "Replay decode");
    const named_net decoder_input_proj = require_loaded_extra_net(
        manifest_nodes_, extra_nets_, "tokenizer_decoder_input_proj", "Replay decode");
    const named_net decoder_final_norm = require_loaded_extra_net(
        manifest_nodes_, extra_nets_, "tokenizer_decoder_final_norm", "Replay decode");
    const named_net decoder_output_proj = require_loaded_extra_net(
        manifest_nodes_, extra_nets_, "tokenizer_decoder_output_proj", "Replay decode");
    const named_net decoder_vocoder_tail = require_loaded_extra_net(
        manifest_nodes_, extra_nets_, "tokenizer_decoder_vocoder_tail", "Replay decode");

    std::vector<named_net> decoder_layers;
    for (int i = 0; i < 128; ++i) {
        char name[64];
        std::snprintf(name, sizeof(name), "tokenizer_decoder_layer_%02d", i);
        const auto node_it = manifest_nodes_.find(name);
        const auto net_it = extra_nets_.find(name);
        if (node_it == manifest_nodes_.end() || !node_it->second.loaded ||
            net_it == extra_nets_.end() || !net_it->second) {
            break;
        }
        decoder_layers.push_back(named_net{name, net_it->second});
    }
    if (decoder_layers.empty()) {
        throw std::runtime_error("Replay decode found no tokenizer decoder transformer layers.\n" + dry_run_report());
    }

    auto run_single_input = [](const named_net& module, const ncnn::Mat& in, ncnn::Mat& out) -> int {
        if (!module.net) {
            return -1;
        }
        ncnn::Extractor ex = module.net->create_extractor();
        ex.input("in0", in);
        return ex.extract("out0", out);
    };

    ncnn::Mat hidden = decode_tokenizer_codebook_lookup(window_codes, exported_decoder_window);
    if (hidden.empty()) {
        throw std::runtime_error("Replay decode codebook lookup failed.");
    }

    ncnn::Mat out;
    int ret = run_single_input(decoder_preconv, hidden, out);
    if (ret != 0 || out.empty()) {
        throw std::runtime_error("Replay decode failed at tokenizer_decoder_preconv.");
    }
    hidden = out;

    ret = run_single_input(decoder_input_proj, hidden, out);
    if (ret != 0 || out.empty()) {
        throw std::runtime_error("Replay decode failed at tokenizer_decoder_input_proj.");
    }
    hidden = out;

    ncnn::Mat mask = tokenizer_decoder_mask_;
    ncnn::Mat cos = tokenizer_decoder_rotary_cos_;
    ncnn::Mat sin = tokenizer_decoder_rotary_sin_;
    if (mask.empty() || mask.w != exported_decoder_window || mask.h != exported_decoder_window) {
        mask = build_causal_mask(exported_decoder_window);
    }
    if (cos.empty() || sin.empty() || cos.h != exported_decoder_window || sin.h != exported_decoder_window) {
        build_tokenizer_decoder_rotary_inputs(exported_decoder_window, cos, sin);
    }

    for (const auto& layer : decoder_layers) {
        ncnn::Extractor ex = layer.net->create_extractor();
        ex.input("in0", hidden);
        ex.input("in1", mask);
        ex.input("in2", cos);
        ex.input("in3", sin);
        ret = ex.extract("out0", out);
        if (ret != 0 || out.empty()) {
            throw std::runtime_error("Replay decode failed at " + layer.name + ".");
        }
        hidden = out;
    }

    ret = run_single_input(decoder_final_norm, hidden, out);
    if (ret != 0 || out.empty()) {
        throw std::runtime_error("Replay decode failed at tokenizer_decoder_final_norm.");
    }
    hidden = out;

    ret = run_single_input(decoder_output_proj, hidden, out);
    if (ret != 0 || out.empty()) {
        throw std::runtime_error("Replay decode failed at tokenizer_decoder_output_proj.");
    }
    hidden = out;

    ret = run_single_input(decoder_vocoder_tail, hidden, out);
    if (ret != 0 || out.empty()) {
        throw std::runtime_error("Replay decode failed at tokenizer_decoder_vocoder_tail.");
    }

    const size_t sample_count = out.total();
    const float* ptr = reinterpret_cast<const float*>(out.data);
    const size_t samples_per_frame = static_cast<size_t>(std::max(1, static_cast<int>(sample_count / exported_decoder_window)));
    const size_t wanted_samples = std::min(sample_count, samples_per_frame * static_cast<size_t>(frame_count));
    size_t start_sample = 0;
    if (trim_reference && ref_frame_count > 0 && frame_count > 0 && wanted_samples > 0) {
        start_sample = static_cast<size_t>(static_cast<double>(ref_frame_count) /
                                           static_cast<double>(frame_count) *
                                           static_cast<double>(wanted_samples));
        if (start_sample > wanted_samples) {
            start_sample = wanted_samples;
        }
    }
    std::vector<float> pcm;
    if (wanted_samples > start_sample) {
        pcm.assign(ptr + start_sample, ptr + wanted_samples);
    }

    Qwen3TTSResult result;
    result.sample_rate = sample_rate_;
    result.pcm_f32 = std::move(pcm);
    return result;
}

Qwen3TTSResult ncnn_qwen3_tts::decode_replay_codes_json(
        const std::string& replay_json_path,
        bool trim_reference) {
    std::ifstream in(replay_json_path);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open replay codes json: " + replay_json_path);
    }
    json replay;
    in >> replay;

    const auto codes_it = replay.find("codes");
    if (codes_it == replay.end() || !codes_it->is_array()) {
        throw std::runtime_error("Replay codes json must contain time-major array field `codes`.");
    }
    const int frame_count = replay.value("frames", static_cast<int>(codes_it->size()));
    const int quantizers = replay.value("num_quantizers", codebook_num_quantizers_);
    const int ref_frame_count = replay.value("ref_frames", 0);
    if (frame_count <= 0 || quantizers <= 0) {
        throw std::runtime_error("Replay codes json has invalid frames or num_quantizers.");
    }
    if (quantizers != codebook_num_quantizers_) {
        std::ostringstream ss;
        ss << "Replay quantizer count " << quantizers
           << " does not match model quantizers " << codebook_num_quantizers_ << ".";
        throw std::runtime_error(ss.str());
    }
    if (static_cast<int>(codes_it->size()) != frame_count) {
        throw std::runtime_error("Replay codes json `frames` does not match codes length.");
    }

    std::vector<int> qmajor(static_cast<size_t>(quantizers) * static_cast<size_t>(frame_count));
    for (int t = 0; t < frame_count; ++t) {
        const auto& row = (*codes_it)[static_cast<size_t>(t)];
        if (!row.is_array() || static_cast<int>(row.size()) != quantizers) {
            std::ostringstream ss;
            ss << "Replay codes row " << t << " must contain " << quantizers << " ids.";
            throw std::runtime_error(ss.str());
        }
        for (int q = 0; q < quantizers; ++q) {
            qmajor[static_cast<size_t>(q) * static_cast<size_t>(frame_count) + static_cast<size_t>(t)] =
                row[static_cast<size_t>(q)].get<int>();
        }
    }

    return decode_tokenizer_codes(qmajor, frame_count, ref_frame_count, trim_reference);
}

std::string ncnn_qwen3_tts::replay_speaker_embedding_binary(const std::string& replay_bin_path) {
    std::ifstream in(replay_bin_path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open speaker embedding replay binary: " + replay_bin_path);
    }

    char magic[8] = {};
    if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, "Q3TSPK1\0", 8) != 0) {
        throw std::runtime_error("Speaker embedding replay binary has invalid magic: " + replay_bin_path);
    }

    uint32_t version = 0;
    uint32_t frame_count_u = 0;
    uint32_t mel_dim_u = 0;
    uint32_t speaker_dim_u = 0;
    if (!read_u32_binary(in, version) ||
        !read_u32_binary(in, frame_count_u) ||
        !read_u32_binary(in, mel_dim_u) ||
        !read_u32_binary(in, speaker_dim_u)) {
        throw std::runtime_error("Speaker embedding replay header is truncated.");
    }
    if (version != 1 || frame_count_u == 0 || mel_dim_u == 0 || speaker_dim_u == 0) {
        throw std::runtime_error("Speaker embedding replay header has invalid dimensions.");
    }

    const int frame_count = static_cast<int>(frame_count_u);
    const int mel_dim = static_cast<int>(mel_dim_u);
    const int speaker_dim = static_cast<int>(speaker_dim_u);
    std::vector<float> mel_values;
    std::vector<float> expected_embedding;
    if (!read_f32_vector(in, mel_values, static_cast<size_t>(frame_count) * static_cast<size_t>(mel_dim)) ||
        !read_f32_vector(in, expected_embedding, static_cast<size_t>(speaker_dim))) {
        throw std::runtime_error("Speaker embedding replay payload is truncated.");
    }

    nlohmann::json report;
    report["format"] = "qwen3_tts_speaker_embedding_replay_report_v1";
    report["model_path"] = model_path_;
    report["replay_bin"] = replay_bin_path;
    report["version"] = version;
    report["frame_count"] = frame_count;
    report["mel_dim"] = mel_dim;
    report["speaker_dim"] = speaker_dim;
    report["passed"] = false;

    const auto selected_speaker_encoder = speaker_encoder_for_frame_count(frame_count);
    report["speaker_encoder_node"] = selected_speaker_encoder.first;
    if (!selected_speaker_encoder.second) {
        report["error"] = selected_speaker_encoder.first + " ncnn graph is not loaded";
        return report.dump(2);
    }

    ncnn::Mat mel(mel_dim, frame_count);
    for (int t = 0; t < frame_count; ++t) {
        std::memcpy(mel.row(t),
                    mel_values.data() + static_cast<size_t>(t) * static_cast<size_t>(mel_dim),
                    static_cast<size_t>(mel_dim) * sizeof(float));
    }

    ncnn::Extractor ex = selected_speaker_encoder.second->create_extractor();
    ex.input("in0", mel);
    ncnn::Mat out;
    const int ret = ex.extract("out0", out);
    report["ncnn_ret"] = ret;
    report["ncnn_shape"] = {out.dims, out.w, out.h, out.c};
    if (ret != 0 || out.empty()) {
        report["error"] = "speaker_encoder ncnn extract failed";
        return report.dump(2);
    }

    const size_t out_count = out.total();
    if (out_count < static_cast<size_t>(speaker_dim)) {
        report["error"] = "speaker_encoder output is smaller than expected speaker_dim";
        report["ncnn_total"] = out_count;
        return report.dump(2);
    }

    const float* actual = reinterpret_cast<const float*>(out.data);
    report["embedding"] = diff_stats_json(expected_embedding.data(), actual, static_cast<size_t>(speaker_dim), 5e-3f);
    report["passed"] = report["embedding"]["passed"].get<bool>();
    return report.dump(2);
}

std::string ncnn_qwen3_tts::replay_tokenizer_encoder_latent_binary(const std::string& replay_bin_path) {
    std::ifstream in(replay_bin_path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open tokenizer encoder latent replay binary: " + replay_bin_path);
    }

    char magic[8] = {};
    if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, "Q3TELT1\0", 8) != 0) {
        throw std::runtime_error("Tokenizer encoder latent replay binary has invalid magic: " + replay_bin_path);
    }

    uint32_t version = 0;
    uint32_t sample_count_u = 0;
    uint32_t hidden_size_u = 0;
    uint32_t frame_count_u = 0;
    if (!read_u32_binary(in, version) ||
        !read_u32_binary(in, sample_count_u) ||
        !read_u32_binary(in, hidden_size_u) ||
        !read_u32_binary(in, frame_count_u)) {
        throw std::runtime_error("Tokenizer encoder latent replay header is truncated.");
    }
    if (version != 1 || sample_count_u == 0 || hidden_size_u == 0 || frame_count_u == 0) {
        throw std::runtime_error("Tokenizer encoder latent replay header has invalid dimensions.");
    }

    const int sample_count = static_cast<int>(sample_count_u);
    const int hidden_size = static_cast<int>(hidden_size_u);
    const int frame_count = static_cast<int>(frame_count_u);
    std::vector<float> input_values;
    std::vector<float> padding_mask;
    std::vector<float> expected_latent;
    std::vector<float> expected_lengths;
    if (!read_f32_vector(in, input_values, static_cast<size_t>(sample_count)) ||
        !read_f32_vector(in, padding_mask, static_cast<size_t>(sample_count)) ||
        !read_f32_vector(in, expected_latent, static_cast<size_t>(hidden_size) * static_cast<size_t>(frame_count)) ||
        !read_f32_vector(in, expected_lengths, 1)) {
        throw std::runtime_error("Tokenizer encoder latent replay payload is truncated.");
    }

    nlohmann::json report;
    report["format"] = "qwen3_tts_tokenizer_encoder_latent_replay_report_v1";
    report["model_path"] = model_path_;
    report["replay_bin"] = replay_bin_path;
    report["version"] = version;
    report["sample_count"] = sample_count;
    report["hidden_size"] = hidden_size;
    report["frame_count"] = frame_count;
    report["passed"] = false;

    const auto node_it = manifest_nodes_.find("tokenizer_encoder_latent");
    const auto net_it = extra_nets_.find("tokenizer_encoder_latent");
    if (node_it == manifest_nodes_.end() || !node_it->second.loaded ||
        net_it == extra_nets_.end() || !net_it->second) {
        report["error"] = "tokenizer_encoder_latent ncnn graph is not loaded";
        return report.dump(2);
    }

    ncnn::Mat input(sample_count);
    ncnn::Mat mask(sample_count);
    std::memcpy(reinterpret_cast<float*>(input.data), input_values.data(), static_cast<size_t>(sample_count) * sizeof(float));
    std::memcpy(reinterpret_cast<float*>(mask.data), padding_mask.data(), static_cast<size_t>(sample_count) * sizeof(float));

    ncnn::Extractor ex = net_it->second->create_extractor();
    ex.input("in0", input);
    ex.input("in1", mask);
    ncnn::Mat latent;
    ncnn::Mat lengths;
    const int ret0 = ex.extract("out0", latent);
    const int ret1 = ex.extract("out1", lengths);
    report["ncnn_ret"] = {ret0, ret1};
    report["latent_shape"] = {latent.dims, latent.w, latent.h, latent.c};
    report["length_shape"] = {lengths.dims, lengths.w, lengths.h, lengths.c};
    if (ret0 != 0 || ret1 != 0 || latent.empty() || lengths.empty()) {
        report["error"] = "tokenizer_encoder_latent ncnn extract failed";
        return report.dump(2);
    }

    const size_t latent_count = static_cast<size_t>(hidden_size) * static_cast<size_t>(frame_count);
    if (latent.total() < latent_count) {
        report["error"] = "tokenizer_encoder_latent output is smaller than expected";
        report["ncnn_total"] = latent.total();
        return report.dump(2);
    }

    const float* actual_latent = reinterpret_cast<const float*>(latent.data);
    const float* actual_lengths = reinterpret_cast<const float*>(lengths.data);
    report["latent"] = diff_stats_json(expected_latent.data(), actual_latent, latent_count, 5e-3f);
    report["lengths"] = diff_stats_json(expected_lengths.data(), actual_lengths, 1, 1e-3f);
    report["passed"] = report["latent"]["passed"].get<bool>() && report["lengths"]["passed"].get<bool>();
    return report.dump(2);
}

std::string ncnn_qwen3_tts::replay_talker_prefill_binary(const std::string& replay_bin_path) {
    std::ifstream in(replay_bin_path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open talker prefill replay binary: " + replay_bin_path);
    }

    char magic[8] = {};
    if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, "Q3TTPF1\0", 8) != 0) {
        throw std::runtime_error("Talker prefill replay binary has invalid magic: " + replay_bin_path);
    }

    uint32_t version = 0;
    uint32_t seq_len_u = 0;
    uint32_t hidden_size_u = 0;
    uint32_t vocab_size_u = 0;
    uint32_t head_dim_u = 0;
    uint32_t layer_count_u = 0;
    if (!read_u32_binary(in, version) ||
        !read_u32_binary(in, seq_len_u) ||
        !read_u32_binary(in, hidden_size_u) ||
        !read_u32_binary(in, vocab_size_u) ||
        !read_u32_binary(in, head_dim_u) ||
        !read_u32_binary(in, layer_count_u)) {
        throw std::runtime_error("Talker prefill replay binary header is truncated: " + replay_bin_path);
    }
    if (version != 1 || seq_len_u == 0 || hidden_size_u == 0 || vocab_size_u == 0 ||
        head_dim_u == 0 || layer_count_u == 0) {
        throw std::runtime_error("Talker prefill replay binary has unsupported dimensions: " + replay_bin_path);
    }

    const int seq_len = static_cast<int>(seq_len_u);
    const int hidden_size = static_cast<int>(hidden_size_u);
    const int vocab_size = static_cast<int>(vocab_size_u);
    const int head_dim = static_cast<int>(head_dim_u);
    const int layer_count = static_cast<int>(layer_count_u);
    if (seq_len != talker_window_) {
        std::ostringstream ss;
        ss << "Talker prefill replay seq_len=" << seq_len
           << " does not match exported talker_window=" << talker_window_
           << ". Replay requires an exact-window talker export to avoid padded-position drift.";
        throw std::runtime_error(ss.str());
    }
    const int run_window = seq_len;

    std::vector<float> input_hidden;
    std::vector<float> input_mask;
    std::vector<float> input_cos;
    std::vector<float> input_sin;
    std::vector<float> expected_hidden_last;
    std::vector<float> expected_logits_last;
    if (!read_f32_vector(in, input_hidden, static_cast<size_t>(seq_len) * hidden_size) ||
        !read_f32_vector(in, input_mask, static_cast<size_t>(seq_len) * seq_len) ||
        !read_f32_vector(in, input_cos, static_cast<size_t>(seq_len) * head_dim) ||
        !read_f32_vector(in, input_sin, static_cast<size_t>(seq_len) * head_dim) ||
        !read_f32_vector(in, expected_hidden_last, hidden_size) ||
        !read_f32_vector(in, expected_logits_last, vocab_size)) {
        throw std::runtime_error("Talker prefill replay binary payload is truncated: " + replay_bin_path);
    }

    std::vector<std::string> layer_names;
    for (int i = 0; i < layer_count; ++i) {
        char name[64];
        std::snprintf(name, sizeof(name), "talker_decoder_layer_%02d", i);
        const auto node_it = manifest_nodes_.find(name);
        const auto net_it = extra_nets_.find(name);
        if (node_it == manifest_nodes_.end() || !node_it->second.loaded ||
            net_it == extra_nets_.end() || !net_it->second) {
            throw std::runtime_error("Talker prefill replay missing ncnn module: " + std::string(name));
        }
        layer_names.emplace_back(name);
    }
    for (const auto& name : {"talker_final_norm", "talker_codec_head"}) {
        const auto node_it = manifest_nodes_.find(name);
        const auto net_it = extra_nets_.find(name);
        if (node_it == manifest_nodes_.end() || !node_it->second.loaded ||
            net_it == extra_nets_.end() || !net_it->second) {
            throw std::runtime_error("Talker prefill replay missing ncnn module: " + std::string(name));
        }
    }

    ncnn::Mat hidden(hidden_size, run_window);
    hidden.fill(0.f);
    for (int t = 0; t < seq_len; ++t) {
        float* row = hidden.row(t);
        std::memcpy(row, input_hidden.data() + static_cast<size_t>(t) * hidden_size,
                    static_cast<size_t>(hidden_size) * sizeof(float));
    }

    ncnn::Mat mask(run_window, run_window, 1);
    const float blocked = -std::numeric_limits<float>::max();
    for (int y = 0; y < run_window; ++y) {
        float* row = mask.channel(0).row(y);
        for (int x = 0; x < run_window; ++x) {
            row[x] = x > y ? blocked : 0.f;
        }
    }
    for (int y = 0; y < seq_len; ++y) {
        float* row = mask.channel(0).row(y);
        std::memcpy(row, input_mask.data() + static_cast<size_t>(y) * seq_len,
                    static_cast<size_t>(seq_len) * sizeof(float));
    }

    ncnn::Mat cos(head_dim, run_window, 1);
    ncnn::Mat sin(head_dim, run_window, 1);
    cos.fill(1.f);
    sin.fill(0.f);
    for (int t = 0; t < seq_len; ++t) {
        std::memcpy(cos.channel(0).row(t), input_cos.data() + static_cast<size_t>(t) * head_dim,
                    static_cast<size_t>(head_dim) * sizeof(float));
        std::memcpy(sin.channel(0).row(t), input_sin.data() + static_cast<size_t>(t) * head_dim,
                    static_cast<size_t>(head_dim) * sizeof(float));
    }

    ncnn::Mat out;
    for (const auto& name : layer_names) {
        auto net_it = extra_nets_.find(name);
        ncnn::Extractor ex = net_it->second->create_extractor();
        ex.input("in0", hidden);
        ex.input("in1", mask);
        ex.input("in2", cos);
        ex.input("in3", sin);
        const int ret = ex.extract("out0", out);
        if (ret != 0 || out.empty()) {
            throw std::runtime_error("Talker prefill replay failed at " + name + ".");
        }
        hidden = out;
    }

    auto run_single_input = [&](const std::string& name, const ncnn::Mat& in_mat, ncnn::Mat& out_mat) -> int {
        auto net_it = extra_nets_.find(name);
        if (net_it == extra_nets_.end() || !net_it->second) {
            return -1;
        }
        ncnn::Extractor ex = net_it->second->create_extractor();
        ex.input("in0", in_mat);
        return ex.extract("out0", out_mat);
    };

    int ret = run_single_input("talker_final_norm", hidden, out);
    if (ret != 0 || out.empty()) {
        throw std::runtime_error("Talker prefill replay failed at talker_final_norm.");
    }
    hidden = out;
    if (hidden.dims != 2 || hidden.w != hidden_size || hidden.h < seq_len) {
        std::ostringstream ss;
        ss << "Talker prefill replay final hidden shape mismatch: dims=" << hidden.dims
           << " w=" << hidden.w << " h=" << hidden.h << " expected w=" << hidden_size
           << " h>=" << seq_len;
        throw std::runtime_error(ss.str());
    }
    const float* hidden_last = hidden.row(seq_len - 1);

    ret = run_single_input("talker_codec_head", hidden, out);
    if (ret != 0 || out.empty()) {
        throw std::runtime_error("Talker prefill replay failed at talker_codec_head.");
    }
    if (out.dims != 2 || out.w != vocab_size || out.h < seq_len) {
        std::ostringstream ss;
        ss << "Talker prefill replay logits shape mismatch: dims=" << out.dims
           << " w=" << out.w << " h=" << out.h << " expected w=" << vocab_size
           << " h>=" << seq_len;
        throw std::runtime_error(ss.str());
    }
    const float* logits_last = out.row(seq_len - 1);

    const int torch_first_code = argmax_f32(expected_logits_last.data(), expected_logits_last.size());
    const int ncnn_first_code = argmax_f32(logits_last, static_cast<size_t>(vocab_size));

    nlohmann::json report;
    report["format"] = "qwen3_tts_talker_prefill_replay_report_v1";
    report["replay_bin"] = replay_bin_path;
    report["model_path"] = model_path_;
    report["seq_len"] = seq_len;
    report["run_window"] = run_window;
    report["talker_window"] = talker_window_;
    report["hidden_size"] = hidden_size;
    report["vocab_size"] = vocab_size;
    report["head_dim"] = head_dim;
    report["layer_count"] = layer_count;
    report["ncnn_final_hidden_shape"] = {hidden.dims, hidden.w, hidden.h, hidden.c};
    report["ncnn_logits_shape"] = {out.dims, out.w, out.h, out.c};
    report["hidden"] = diff_stats_json(expected_hidden_last.data(), hidden_last,
                                       static_cast<size_t>(hidden_size), 3e-2f);
    report["logits"] = diff_stats_json(expected_logits_last.data(), logits_last,
                                       static_cast<size_t>(vocab_size), 8e-2f);
    report["torch_first_code_argmax"] = torch_first_code;
    report["ncnn_first_code_argmax"] = ncnn_first_code;
    report["first_code_match"] = torch_first_code == ncnn_first_code;
    report["passed"] = report["hidden"].value("passed", false) &&
                       report["logits"].value("passed", false) &&
                       report["first_code_match"].get<bool>();
    return report.dump(2);
}

std::string ncnn_qwen3_tts::replay_code_predictor_binary(const std::string& replay_bin_path) {
    std::ifstream in(replay_bin_path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open code predictor replay binary: " + replay_bin_path);
    }

    char magic[8] = {};
    if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, "Q3TTCP1\0", 8) != 0) {
        throw std::runtime_error("Code predictor replay binary has invalid magic: " + replay_bin_path);
    }

    uint32_t version = 0;
    uint32_t frame_count_u = 0;
    uint32_t head_count_u = 0;
    uint32_t window_u = 0;
    uint32_t hidden_size_u = 0;
    uint32_t vocab_size_u = 0;
    uint32_t head_dim_u = 0;
    uint32_t layer_count_u = 0;
    if (!read_u32_binary(in, version) ||
        !read_u32_binary(in, frame_count_u) ||
        !read_u32_binary(in, head_count_u) ||
        !read_u32_binary(in, window_u) ||
        !read_u32_binary(in, hidden_size_u) ||
        !read_u32_binary(in, vocab_size_u) ||
        !read_u32_binary(in, head_dim_u) ||
        !read_u32_binary(in, layer_count_u)) {
        throw std::runtime_error("Code predictor replay binary header is truncated: " + replay_bin_path);
    }
    if (version != 1 || frame_count_u == 0 || head_count_u == 0 || window_u == 0 ||
        hidden_size_u == 0 || vocab_size_u == 0 || head_dim_u == 0 || layer_count_u == 0) {
        throw std::runtime_error("Code predictor replay binary has unsupported dimensions: " + replay_bin_path);
    }

    const int frame_count = static_cast<int>(frame_count_u);
    const int head_count = static_cast<int>(head_count_u);
    const int window = static_cast<int>(window_u);
    const int hidden_size = static_cast<int>(hidden_size_u);
    const int vocab_size = static_cast<int>(vocab_size_u);
    const int head_dim = static_cast<int>(head_dim_u);
    const int layer_count = static_cast<int>(layer_count_u);
    if (window != code_predictor_window_) {
        std::ostringstream ss;
        ss << "Code predictor replay window=" << window
           << " does not match exported code_predictor_window=" << code_predictor_window_
           << ". Use a matching code predictor overlay.";
        throw std::runtime_error(ss.str());
    }
    if (!talker_embeddings_loaded_ ||
        code_predictor_embedding_groups_ < head_count ||
        code_predictor_embedding_vocab_ != vocab_size ||
        code_predictor_embedding_dim_ != hidden_size) {
        std::ostringstream ss;
        ss << "Code predictor replay requires loaded code_predictor embeddings with shape at least "
           << head_count << "x" << vocab_size << "x" << hidden_size << ". Runtime has "
           << code_predictor_embedding_groups_ << "x" << code_predictor_embedding_vocab_
           << "x" << code_predictor_embedding_dim_ << ".";
        throw std::runtime_error(ss.str());
    }

    std::vector<float> input_mask;
    std::vector<float> input_cos;
    std::vector<float> input_sin;
    if (!read_f32_vector(in, input_mask, static_cast<size_t>(window) * window) ||
        !read_f32_vector(in, input_cos, static_cast<size_t>(window) * head_dim) ||
        !read_f32_vector(in, input_sin, static_cast<size_t>(window) * head_dim)) {
        throw std::runtime_error("Code predictor replay binary mask/RoPE payload is truncated: " + replay_bin_path);
    }

    std::vector<std::string> layer_names;
    for (int i = 0; i < layer_count; ++i) {
        char name[64];
        std::snprintf(name, sizeof(name), "talker_code_predictor_layer_%02d", i);
        const auto node_it = manifest_nodes_.find(name);
        const auto net_it = extra_nets_.find(name);
        if (node_it == manifest_nodes_.end() || !node_it->second.loaded ||
            net_it == extra_nets_.end() || !net_it->second) {
            throw std::runtime_error("Code predictor replay missing ncnn module: " + std::string(name));
        }
        layer_names.emplace_back(name);
    }
    const auto norm_node_it = manifest_nodes_.find("talker_code_predictor_final_norm");
    const auto norm_net_it = extra_nets_.find("talker_code_predictor_final_norm");
    if (norm_node_it == manifest_nodes_.end() || !norm_node_it->second.loaded ||
        norm_net_it == extra_nets_.end() || !norm_net_it->second) {
        throw std::runtime_error("Code predictor replay missing ncnn module: talker_code_predictor_final_norm");
    }
    for (int i = 0; i < head_count; ++i) {
        char name[64];
        std::snprintf(name, sizeof(name), "talker_code_predictor_head_%02d", i);
        const auto node_it = manifest_nodes_.find(name);
        const auto net_it = extra_nets_.find(name);
        if (node_it == manifest_nodes_.end() || !node_it->second.loaded ||
            net_it == extra_nets_.end() || !net_it->second) {
            throw std::runtime_error("Code predictor replay missing ncnn module: " + std::string(name));
        }
    }

    ncnn::Mat mask(window, window, 1);
    for (int y = 0; y < window; ++y) {
        std::memcpy(mask.channel(0).row(y), input_mask.data() + static_cast<size_t>(y) * window,
                    static_cast<size_t>(window) * sizeof(float));
    }
    ncnn::Mat cos(head_dim, window, 1);
    ncnn::Mat sin(head_dim, window, 1);
    for (int t = 0; t < window; ++t) {
        std::memcpy(cos.channel(0).row(t), input_cos.data() + static_cast<size_t>(t) * head_dim,
                    static_cast<size_t>(head_dim) * sizeof(float));
        std::memcpy(sin.channel(0).row(t), input_sin.data() + static_cast<size_t>(t) * head_dim,
                    static_cast<size_t>(head_dim) * sizeof(float));
    }

    auto run_single_input = [&](const std::string& name, const ncnn::Mat& in_mat, ncnn::Mat& out_mat) -> int {
        auto net_it = extra_nets_.find(name);
        if (net_it == extra_nets_.end() || !net_it->second) {
            return -1;
        }
        ncnn::Extractor ex = net_it->second->create_extractor();
        ex.input("in0", in_mat);
        return ex.extract("out0", out_mat);
    };

    auto append_code_predictor_embedding = [&](std::vector<float>& prefix, int row, int group, int token) {
        if (group < 0 || group >= code_predictor_embedding_groups_ || token < 0 || token >= code_predictor_embedding_vocab_) {
            std::ostringstream ss;
            ss << "Code predictor generated token out of embedding range: group=" << group << " token=" << token;
            throw std::runtime_error(ss.str());
        }
        const size_t src_offset =
            (static_cast<size_t>(group) * static_cast<size_t>(code_predictor_embedding_vocab_) +
             static_cast<size_t>(token)) *
            static_cast<size_t>(hidden_size);
        const size_t dst_offset = static_cast<size_t>(row) * static_cast<size_t>(hidden_size);
        std::memcpy(prefix.data() + dst_offset, code_predictor_embeddings_.data() + src_offset,
                    static_cast<size_t>(hidden_size) * sizeof(float));
    };

    int argmax_matches = 0;
    int value_threshold_passes = 0;
    float max_hidden_abs = 0.f;
    float max_logits_abs = 0.f;
    nlohmann::json records = nlohmann::json::array();
    nlohmann::json frames = nlohmann::json::array();

    for (int frame = 0; frame < frame_count; ++frame) {
        uint32_t base_index_u = 0;
        if (!read_u32_binary(in, base_index_u)) {
            throw std::runtime_error("Code predictor replay frame header is truncated: " + replay_bin_path);
        }
        std::vector<float> base_hidden;
        std::vector<uint32_t> expected_tokens(static_cast<size_t>(head_count));
        std::vector<float> expected_hidden;
        std::vector<float> expected_logits;
        if (!read_f32_vector(in, base_hidden, static_cast<size_t>(2) * hidden_size)) {
            throw std::runtime_error("Code predictor replay base hidden is truncated: " + replay_bin_path);
        }
        for (int i = 0; i < head_count; ++i) {
            if (!read_u32_binary(in, expected_tokens[static_cast<size_t>(i)])) {
                throw std::runtime_error("Code predictor replay expected tokens are truncated: " + replay_bin_path);
            }
        }
        if (!read_f32_vector(in, expected_hidden, static_cast<size_t>(head_count) * hidden_size) ||
            !read_f32_vector(in, expected_logits, static_cast<size_t>(head_count) * vocab_size)) {
            throw std::runtime_error("Code predictor replay expected tensors are truncated: " + replay_bin_path);
        }

        std::vector<float> prefix(static_cast<size_t>(window) * hidden_size, 0.f);
        std::memcpy(prefix.data(), base_hidden.data(), static_cast<size_t>(2) * hidden_size * sizeof(float));
        std::vector<int> generated_tokens;
        generated_tokens.reserve(static_cast<size_t>(head_count));

        nlohmann::json frame_json;
        frame_json["frame"] = frame;
        frame_json["base_forward_index"] = static_cast<int>(base_index_u);
        frame_json["tokens"] = nlohmann::json::array();

        for (int head = 0; head < head_count; ++head) {
            const int valid_len = 2 + head;
            ncnn::Mat hidden(hidden_size, window);
            for (int row = 0; row < window; ++row) {
                std::memcpy(hidden.row(row), prefix.data() + static_cast<size_t>(row) * hidden_size,
                            static_cast<size_t>(hidden_size) * sizeof(float));
            }

            ncnn::Mat out;
            for (const auto& name : layer_names) {
                auto net_it = extra_nets_.find(name);
                ncnn::Extractor ex = net_it->second->create_extractor();
                ex.input("in0", hidden);
                ex.input("in1", mask);
                ex.input("in2", cos);
                ex.input("in3", sin);
                const int ret = ex.extract("out0", out);
                if (ret != 0 || out.empty()) {
                    throw std::runtime_error("Code predictor replay failed at " + name + ".");
                }
                hidden = out;
            }

            int ret = run_single_input("talker_code_predictor_final_norm", hidden, out);
            if (ret != 0 || out.empty()) {
                throw std::runtime_error("Code predictor replay failed at talker_code_predictor_final_norm.");
            }
            hidden = out;
            if (hidden.dims != 2 || hidden.w != hidden_size || hidden.h < valid_len) {
                std::ostringstream ss;
                ss << "Code predictor replay hidden shape mismatch: dims=" << hidden.dims
                   << " w=" << hidden.w << " h=" << hidden.h
                   << " expected w=" << hidden_size << " h>=" << valid_len;
                throw std::runtime_error(ss.str());
            }

            char head_name[64];
            std::snprintf(head_name, sizeof(head_name), "talker_code_predictor_head_%02d", head);
            ret = run_single_input(head_name, hidden, out);
            if (ret != 0 || out.empty()) {
                throw std::runtime_error("Code predictor replay failed at " + std::string(head_name) + ".");
            }
            if (out.dims != 2 || out.w != vocab_size || out.h < valid_len) {
                std::ostringstream ss;
                ss << "Code predictor replay logits shape mismatch: dims=" << out.dims
                   << " w=" << out.w << " h=" << out.h
                   << " expected w=" << vocab_size << " h>=" << valid_len;
                throw std::runtime_error(ss.str());
            }

            const float* hidden_last = hidden.row(valid_len - 1);
            const float* logits_last = out.row(valid_len - 1);
            const float* expected_hidden_last =
                expected_hidden.data() + static_cast<size_t>(head) * hidden_size;
            const float* expected_logits_last =
                expected_logits.data() + static_cast<size_t>(head) * vocab_size;
            nlohmann::json hidden_diff = diff_stats_json(expected_hidden_last, hidden_last,
                                                         static_cast<size_t>(hidden_size), 3e-2f);
            nlohmann::json logits_diff = diff_stats_json(expected_logits_last, logits_last,
                                                         static_cast<size_t>(vocab_size), 5e-2f);
            const int expected_token = static_cast<int>(expected_tokens[static_cast<size_t>(head)]);
            const int generated_token = argmax_f32(logits_last, static_cast<size_t>(vocab_size));
            const bool token_match = expected_token == generated_token;
            const bool value_pass = hidden_diff.value("passed", false) && logits_diff.value("passed", false);
            if (token_match) {
                argmax_matches += 1;
            }
            if (value_pass) {
                value_threshold_passes += 1;
            }
            max_hidden_abs = std::max(max_hidden_abs, hidden_diff.value("max_abs", 0.f));
            max_logits_abs = std::max(max_logits_abs, logits_diff.value("max_abs", 0.f));

            nlohmann::json record;
            record["frame"] = frame;
            record["base_forward_index"] = static_cast<int>(base_index_u);
            record["forward_index"] = static_cast<int>(base_index_u) + head;
            record["head_index"] = head;
            record["prefix_seq_len"] = valid_len;
            record["run_window"] = window;
            record["expected_token"] = expected_token;
            record["ncnn_token"] = generated_token;
            record["argmax_match"] = token_match;
            record["hidden"] = hidden_diff;
            record["logits"] = logits_diff;
            record["value_thresholds_passed"] = value_pass;
            record["token_parity_passed"] = token_match;
            record["passed"] = token_match;
            records.push_back(record);
            frame_json["tokens"].push_back(generated_token);
            generated_tokens.push_back(generated_token);

            if (head + 1 < head_count) {
                append_code_predictor_embedding(prefix, valid_len, head, generated_token);
            }
        }
        frames.push_back(frame_json);
    }

    const int record_count = frame_count * head_count;
    nlohmann::json report;
    report["format"] = "qwen3_tts_code_predictor_replay_report_v1";
    report["replay_bin"] = replay_bin_path;
    report["model_path"] = model_path_;
    report["frame_count"] = frame_count;
    report["head_count"] = head_count;
    report["record_count"] = record_count;
    report["run_window"] = window;
    report["code_predictor_window"] = code_predictor_window_;
    report["hidden_size"] = hidden_size;
    report["vocab_size"] = vocab_size;
    report["head_dim"] = head_dim;
    report["layer_count"] = layer_count;
    report["argmax_matches"] = argmax_matches;
    report["value_threshold_passes"] = value_threshold_passes;
    report["token_parity_passed"] = argmax_matches == record_count;
    report["value_thresholds_passed"] = value_threshold_passes == record_count;
    report["pass_criterion"] = "token_parity";
    report["max_hidden_max_abs"] = max_hidden_abs;
    report["max_logits_max_abs"] = max_logits_abs;
    report["frames"] = frames;
    report["records"] = records;
    report["passed"] = report["token_parity_passed"].get<bool>();
    return report.dump(2);
}

Qwen3TTSResult ncnn_qwen3_tts::replay_talker_generation_binary(
        const std::string& replay_bin_path,
        std::string* report_json) {
    std::ifstream in(replay_bin_path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open talker generation replay binary: " + replay_bin_path);
    }
    return replay_talker_generation_stream(in, replay_bin_path, report_json);
}

Qwen3TTSResult ncnn_qwen3_tts::replay_talker_generation_stream(
        std::istream& in,
        const std::string& replay_bin_path,
        std::string* report_json) {
    char magic[8] = {};
    if (!in.read(magic, sizeof(magic))) {
        throw std::runtime_error("Talker generation replay binary has invalid magic: " + replay_bin_path);
    }
    const bool direct_prompt_replay = std::memcmp(magic, "Q3TTG1\0\0", 8) == 0;
    const bool build_prompt_replay = std::memcmp(magic, "Q3TGP1\0\0", 8) == 0;
    if (!direct_prompt_replay && !build_prompt_replay) {
        throw std::runtime_error("Talker generation replay binary has unsupported magic: " + replay_bin_path);
    }

    uint32_t version = 0;
    uint32_t prompt_len_u = 0;
    uint32_t frame_count_u = 0;
    uint32_t head_count_u = 0;
    uint32_t talker_window_u = 0;
    uint32_t code_predictor_window_u = 0;
    uint32_t hidden_size_u = 0;
    uint32_t talker_vocab_u = 0;
    uint32_t code_predictor_vocab_u = 0;
    uint32_t talker_head_dim_u = 0;
    uint32_t code_predictor_head_dim_u = 0;
    uint32_t talker_layer_count_u = 0;
    uint32_t code_predictor_layer_count_u = 0;
    uint32_t trailing_len_u = 0;
    uint32_t ref_frame_count_u = 0;
    uint32_t quantizer_count_u = 0;
    uint32_t input_len_u = 0;
    uint32_t ref_id_len_u = 0;
    uint32_t speaker_dim_u = 0;
    uint32_t codec_prefill_len_u = 0;
    if (!read_u32_binary(in, version) ||
        !read_u32_binary(in, prompt_len_u) ||
        !read_u32_binary(in, frame_count_u) ||
        !read_u32_binary(in, head_count_u) ||
        !read_u32_binary(in, talker_window_u) ||
        !read_u32_binary(in, code_predictor_window_u) ||
        !read_u32_binary(in, hidden_size_u) ||
        !read_u32_binary(in, talker_vocab_u) ||
        !read_u32_binary(in, code_predictor_vocab_u) ||
        !read_u32_binary(in, talker_head_dim_u) ||
        !read_u32_binary(in, code_predictor_head_dim_u) ||
        !read_u32_binary(in, talker_layer_count_u) ||
        !read_u32_binary(in, code_predictor_layer_count_u) ||
        !read_u32_binary(in, trailing_len_u) ||
        !read_u32_binary(in, ref_frame_count_u) ||
        !read_u32_binary(in, quantizer_count_u)) {
        throw std::runtime_error("Talker generation replay binary header is truncated: " + replay_bin_path);
    }
    if (build_prompt_replay &&
        (!read_u32_binary(in, input_len_u) ||
         !read_u32_binary(in, ref_id_len_u) ||
         !read_u32_binary(in, speaker_dim_u) ||
         !read_u32_binary(in, codec_prefill_len_u))) {
        throw std::runtime_error("Talker prompt-generation replay extra header is truncated: " + replay_bin_path);
    }
    if (version != 1 || prompt_len_u == 0 || frame_count_u == 0 || head_count_u == 0 ||
        talker_window_u == 0 || code_predictor_window_u == 0 || hidden_size_u == 0 ||
        talker_vocab_u == 0 || code_predictor_vocab_u == 0 || talker_head_dim_u == 0 ||
        code_predictor_head_dim_u == 0 || talker_layer_count_u == 0 ||
        code_predictor_layer_count_u == 0 || quantizer_count_u == 0) {
        throw std::runtime_error("Talker generation replay binary has unsupported dimensions: " + replay_bin_path);
    }
    if (build_prompt_replay &&
        (input_len_u == 0 || ref_id_len_u == 0 || speaker_dim_u != hidden_size_u || codec_prefill_len_u == 0)) {
        throw std::runtime_error("Talker prompt-generation replay binary has unsupported prompt dimensions: " + replay_bin_path);
    }

    talker_generation_payload payload;
    payload.build_prompt_replay = build_prompt_replay;
    payload.prompt_len = static_cast<int>(prompt_len_u);
    payload.frame_count = static_cast<int>(frame_count_u);
    payload.head_count = static_cast<int>(head_count_u);
    payload.talker_window = static_cast<int>(talker_window_u);
    payload.code_predictor_window = static_cast<int>(code_predictor_window_u);
    payload.hidden_size = static_cast<int>(hidden_size_u);
    payload.talker_vocab = static_cast<int>(talker_vocab_u);
    payload.code_predictor_vocab = static_cast<int>(code_predictor_vocab_u);
    payload.talker_head_dim = static_cast<int>(talker_head_dim_u);
    payload.code_predictor_head_dim = static_cast<int>(code_predictor_head_dim_u);
    payload.talker_layer_count = static_cast<int>(talker_layer_count_u);
    payload.code_predictor_layer_count = static_cast<int>(code_predictor_layer_count_u);
    payload.trailing_len = static_cast<int>(trailing_len_u);
    payload.ref_frame_count = static_cast<int>(ref_frame_count_u);
    payload.quantizer_count = static_cast<int>(quantizer_count_u);
    payload.codec_prefill_len = static_cast<int>(codec_prefill_len_u);

    const int prompt_len = payload.prompt_len;
    const int frame_count = payload.frame_count;
    const int hidden_size = payload.hidden_size;
    const int talker_window = payload.talker_window;
    const int code_predictor_window = payload.code_predictor_window;
    const int talker_head_dim = payload.talker_head_dim;
    const int code_predictor_head_dim = payload.code_predictor_head_dim;
    const int trailing_len = payload.trailing_len;
    const int ref_frame_count = payload.ref_frame_count;
    const int quantizer_count = payload.quantizer_count;
    const int talker_vocab = payload.talker_vocab;
    std::vector<float> talker_mask_values;
    std::vector<float> talker_cos_values;
    std::vector<float> talker_sin_values;
    std::vector<float> code_predictor_mask_values;
    std::vector<float> code_predictor_cos_values;
    std::vector<float> code_predictor_sin_values;
    std::vector<float> prompt_hidden;
    std::vector<float> trailing_hidden;
    std::vector<float> tts_pad_embed;
    std::vector<uint32_t> expected_main_tokens;
    std::vector<uint32_t> expected_frame_codes;
    std::vector<uint32_t> ref_codes;
    std::vector<float> expected_hidden;
    std::vector<float> expected_logits;
    nlohmann::json prompt_build_report;
    if (!read_f32_vector(in, talker_mask_values, static_cast<size_t>(talker_window) * talker_window) ||
        !read_f32_vector(in, talker_cos_values, static_cast<size_t>(talker_window) * talker_head_dim) ||
        !read_f32_vector(in, talker_sin_values, static_cast<size_t>(talker_window) * talker_head_dim) ||
        !read_f32_vector(in, code_predictor_mask_values, static_cast<size_t>(code_predictor_window) * code_predictor_window) ||
        !read_f32_vector(in, code_predictor_cos_values, static_cast<size_t>(code_predictor_window) * code_predictor_head_dim) ||
        !read_f32_vector(in, code_predictor_sin_values, static_cast<size_t>(code_predictor_window) * code_predictor_head_dim)) {
        throw std::runtime_error("Talker generation replay binary payload is truncated: " + replay_bin_path);
    }
    payload.talker_mask = mat_from_values(talker_window, talker_window, talker_mask_values);
    payload.talker_cos = mat_from_values(talker_head_dim, talker_window, talker_cos_values);
    payload.talker_sin = mat_from_values(talker_head_dim, talker_window, talker_sin_values);
    payload.code_predictor_mask = mat_from_values(code_predictor_window, code_predictor_window, code_predictor_mask_values);
    payload.code_predictor_cos = mat_from_values(code_predictor_head_dim, code_predictor_window, code_predictor_cos_values);
    payload.code_predictor_sin = mat_from_values(code_predictor_head_dim, code_predictor_window, code_predictor_sin_values);
    if (direct_prompt_replay) {
        if (!read_f32_vector(in, payload.prompt_hidden, static_cast<size_t>(prompt_len) * hidden_size) ||
            !read_f32_vector(in, payload.trailing_hidden, static_cast<size_t>(trailing_len) * hidden_size) ||
            !read_f32_vector(in, payload.tts_pad_embed, static_cast<size_t>(hidden_size)) ||
            !read_u32_vector(in, payload.expected_main_tokens, static_cast<size_t>(frame_count + 1)) ||
            !read_u32_vector(in, payload.expected_frame_codes, static_cast<size_t>(frame_count) * quantizer_count) ||
            !read_u32_vector(in, payload.ref_codes, static_cast<size_t>(ref_frame_count) * quantizer_count) ||
            !read_f32_vector(in, payload.expected_hidden, static_cast<size_t>(frame_count + 1) * hidden_size) ||
            !read_f32_vector(in, payload.expected_logits, static_cast<size_t>(frame_count + 1) * talker_vocab)) {
            throw std::runtime_error("Talker generation replay binary direct prompt payload is truncated: " + replay_bin_path);
        }
    } else {
        const int input_len = static_cast<int>(input_len_u);
        const int ref_id_len = static_cast<int>(ref_id_len_u);
        if (!read_u32_vector(in, payload.input_ids, static_cast<size_t>(input_len)) ||
            !read_u32_vector(in, payload.ref_ids, static_cast<size_t>(ref_id_len)) ||
            !read_u32_vector(in, payload.codec_prefill_ids, static_cast<size_t>(payload.codec_prefill_len)) ||
            !read_u32_vector(in, payload.ref_codes, static_cast<size_t>(ref_frame_count) * quantizer_count) ||
            !read_f32_vector(in, payload.speaker_embedding, static_cast<size_t>(hidden_size)) ||
            !read_f32_vector(in, payload.expected_prompt_hidden, static_cast<size_t>(prompt_len) * hidden_size) ||
            !read_f32_vector(in, payload.expected_trailing_hidden, static_cast<size_t>(trailing_len) * hidden_size) ||
            !read_f32_vector(in, payload.expected_tts_pad_embed, static_cast<size_t>(hidden_size)) ||
            !read_u32_vector(in, payload.expected_main_tokens, static_cast<size_t>(frame_count + 1)) ||
            !read_u32_vector(in, payload.expected_frame_codes, static_cast<size_t>(frame_count) * quantizer_count) ||
            !read_f32_vector(in, payload.expected_hidden, static_cast<size_t>(frame_count + 1) * hidden_size) ||
            !read_f32_vector(in, payload.expected_logits, static_cast<size_t>(frame_count + 1) * talker_vocab)) {
            throw std::runtime_error("Talker prompt-generation replay payload is truncated: " + replay_bin_path);
        }
    }
    return run_talker_generation_payload(std::move(payload), replay_bin_path, report_json);
}

Qwen3TTSResult ncnn_qwen3_tts::run_talker_generation_payload(
        talker_generation_payload payload,
        const std::string& replay_bin_path,
        std::string* report_json) {
    const bool build_prompt_replay = payload.build_prompt_replay;
    const int prompt_len = payload.prompt_len;
    const int frame_count = payload.frame_count;
    const int head_count = payload.head_count;
    const int talker_window = payload.talker_window;
    const int code_predictor_window = payload.code_predictor_window;
    const int hidden_size = payload.hidden_size;
    const int talker_vocab = payload.talker_vocab;
    const int code_predictor_vocab = payload.code_predictor_vocab;
    const int talker_layer_count = payload.talker_layer_count;
    const int code_predictor_layer_count = payload.code_predictor_layer_count;
    const int trailing_len = payload.trailing_len;
    const int ref_frame_count = payload.ref_frame_count;
    const int quantizer_count = payload.quantizer_count;
    const int codec_prefill_len = payload.codec_prefill_len;
    const bool build_report = report_json != nullptr;

    if (talker_window != talker_window_) {
        std::ostringstream ss;
        ss << "Talker generation replay window=" << talker_window
           << " does not match exported talker_window=" << talker_window_
           << ". Use the matching talker overlay.";
        throw std::runtime_error(ss.str());
    }
    if (code_predictor_window != code_predictor_window_) {
        std::ostringstream ss;
        ss << "Talker generation replay code_predictor_window=" << code_predictor_window
           << " does not match exported code_predictor_window=" << code_predictor_window_
           << ". Use the matching code predictor overlay.";
        throw std::runtime_error(ss.str());
    }
    if (prompt_len + frame_count > talker_window) {
        throw std::runtime_error("Talker generation replay prompt + frames exceed exported talker window.");
    }
    if (quantizer_count != codebook_num_quantizers_) {
        std::ostringstream ss;
        ss << "Talker generation replay quantizers=" << quantizer_count
           << " does not match tokenizer decoder quantizers=" << codebook_num_quantizers_ << ".";
        throw std::runtime_error(ss.str());
    }
    if (!talker_embeddings_loaded_ ||
        talker_codec_vocab_ != talker_vocab ||
        talker_codec_dim_ != hidden_size ||
        code_predictor_embedding_groups_ < head_count ||
        code_predictor_embedding_vocab_ != code_predictor_vocab ||
        code_predictor_embedding_dim_ != hidden_size) {
        std::ostringstream ss;
        ss << "Talker generation replay requires talker/code-predictor embeddings. Runtime has codec="
           << talker_codec_vocab_ << "x" << talker_codec_dim_
           << " code_predictor=" << code_predictor_embedding_groups_ << "x"
           << code_predictor_embedding_vocab_ << "x" << code_predictor_embedding_dim_ << ".";
        throw std::runtime_error(ss.str());
    }

    std::vector<float>& prompt_hidden = payload.prompt_hidden;
    std::vector<float>& trailing_hidden = payload.trailing_hidden;
    std::vector<float>& tts_pad_embed = payload.tts_pad_embed;
    const std::vector<uint32_t>& expected_main_tokens = payload.expected_main_tokens;
    const std::vector<uint32_t>& expected_frame_codes = payload.expected_frame_codes;
    const std::vector<uint32_t>& ref_codes = payload.ref_codes;
    const std::vector<float>& expected_hidden = payload.expected_hidden;
    const std::vector<float>& expected_logits = payload.expected_logits;
    if (build_report) {
        const size_t main_count = static_cast<size_t>(frame_count + 1);
        const size_t frame_code_count = static_cast<size_t>(frame_count) * static_cast<size_t>(quantizer_count);
        const size_t hidden_count = main_count * static_cast<size_t>(hidden_size);
        const size_t logits_count = main_count * static_cast<size_t>(talker_vocab);
        if (expected_main_tokens.size() < main_count ||
            expected_frame_codes.size() < frame_code_count ||
            expected_hidden.size() < hidden_count ||
            expected_logits.size() < logits_count) {
            throw std::runtime_error("Talker generation report requested without expected token/logit buffers.");
        }
        if (build_prompt_replay &&
            (payload.expected_prompt_hidden.size() < static_cast<size_t>(prompt_len) * static_cast<size_t>(hidden_size) ||
             payload.expected_trailing_hidden.size() < static_cast<size_t>(trailing_len) * static_cast<size_t>(hidden_size) ||
             payload.expected_tts_pad_embed.size() < static_cast<size_t>(hidden_size))) {
            throw std::runtime_error("Talker generation report requested without expected prompt buffers.");
        }
    }
    nlohmann::json prompt_build_report;
    if (build_prompt_replay) {
        const int input_len = static_cast<int>(payload.input_ids.size());
        const int ref_id_len = static_cast<int>(payload.ref_ids.size());
        const std::vector<uint32_t>& input_ids = payload.input_ids;
        const std::vector<uint32_t>& ref_ids = payload.ref_ids;
        const std::vector<uint32_t>& codec_prefill_ids = payload.codec_prefill_ids;
        const std::vector<float>& speaker_embedding = payload.speaker_embedding;
        const std::vector<float>& expected_prompt_hidden = payload.expected_prompt_hidden;
        const std::vector<float>& expected_trailing_hidden = payload.expected_trailing_hidden;
        const std::vector<float>& expected_tts_pad_embed = payload.expected_tts_pad_embed;
        const auto text_proj_node_it = manifest_nodes_.find("talker_text_projection");
        const auto text_proj_net_it = extra_nets_.find("talker_text_projection");
        if (text_proj_node_it == manifest_nodes_.end() || !text_proj_node_it->second.loaded ||
            text_proj_net_it == extra_nets_.end() || !text_proj_net_it->second) {
            throw std::runtime_error("Talker prompt-generation replay missing ncnn module: talker_text_projection");
        }
        if (!talker_embeddings_loaded_ || talker_text_dim_ <= 0 || talker_text_vocab_ <= 0 ||
            talker_text_dim_ != static_cast<int>(talker_text_embedding_.size() / std::max(1, talker_text_vocab_)) ||
            talker_codec_dim_ != hidden_size || code_predictor_embedding_dim_ != hidden_size) {
            throw std::runtime_error("Talker prompt-generation replay requires loaded text/codec embedding tables.");
        }

        auto text_embedding_ptr = [&](uint32_t token) -> const float* {
            if (token >= static_cast<uint32_t>(talker_text_vocab_)) {
                std::ostringstream ss;
                ss << "Text token out of range for prompt replay: " << token;
                throw std::runtime_error(ss.str());
            }
            return talker_text_embedding_.data() + static_cast<size_t>(token) * static_cast<size_t>(talker_text_dim_);
        };
        auto codec_embedding_ptr_for_prompt = [&](uint32_t token) -> const float* {
            if (token >= static_cast<uint32_t>(talker_codec_vocab_)) {
                std::ostringstream ss;
                ss << "Codec token out of range for prompt replay: " << token;
                throw std::runtime_error(ss.str());
            }
            return talker_codec_embedding_.data() + static_cast<size_t>(token) * static_cast<size_t>(hidden_size);
        };
        auto code_predictor_embedding_ptr_for_prompt = [&](int group, uint32_t token) -> const float* {
            if (group < 0 || group >= code_predictor_embedding_groups_ ||
                token >= static_cast<uint32_t>(code_predictor_embedding_vocab_)) {
                std::ostringstream ss;
                ss << "Code predictor token out of range for prompt replay: group=" << group
                   << " token=" << token;
                throw std::runtime_error(ss.str());
            }
            return code_predictor_embeddings_.data() +
                   (static_cast<size_t>(group) * static_cast<size_t>(code_predictor_embedding_vocab_) +
                    static_cast<size_t>(token)) *
                       static_cast<size_t>(hidden_size);
        };
        auto project_text_tokens = [&](const std::vector<uint32_t>& ids) -> std::vector<float> {
            if (ids.empty()) {
                return {};
            }
            if (static_cast<int>(ids.size()) > prompt_len) {
                throw std::runtime_error("Talker prompt-generation text projection input exceeds exported prompt window.");
            }
            ncnn::Mat text_hidden(talker_text_dim_, prompt_len);
            for (int row = 0; row < prompt_len; ++row) {
                float* dst = text_hidden.row(row);
                std::fill(dst, dst + talker_text_dim_, 0.f);
                if (row < static_cast<int>(ids.size())) {
                    std::memcpy(dst, text_embedding_ptr(ids[static_cast<size_t>(row)]),
                                static_cast<size_t>(talker_text_dim_) * sizeof(float));
                }
            }
            ncnn::Extractor ex = text_proj_net_it->second->create_extractor();
            ex.input("in0", text_hidden);
            ncnn::Mat projected;
            const int ret = ex.extract("out0", projected);
            if (ret != 0 || projected.empty() || projected.dims != 2 ||
                projected.w != hidden_size || projected.h < static_cast<int>(ids.size())) {
                throw std::runtime_error("Talker prompt-generation text projection failed.");
            }
            std::vector<float> out(static_cast<size_t>(ids.size()) * static_cast<size_t>(hidden_size));
            for (int row = 0; row < static_cast<int>(ids.size()); ++row) {
                std::memcpy(out.data() + static_cast<size_t>(row) * static_cast<size_t>(hidden_size),
                            projected.row(row), static_cast<size_t>(hidden_size) * sizeof(float));
            }
            return out;
        };
        auto append_row = [&](std::vector<float>& rows, const float* row) {
            rows.insert(rows.end(), row, row + hidden_size);
        };
        auto add_rows = [&](const float* a, const float* b, float* dst) {
            for (int k = 0; k < hidden_size; ++k) {
                dst[k] = a[k] + b[k];
            }
        };

        std::vector<uint32_t> special_ids = {
            static_cast<uint32_t>(tts_bos_token_id_),
            static_cast<uint32_t>(tts_eos_token_id_),
            static_cast<uint32_t>(tts_pad_token_id_),
        };
        std::vector<float> special_projected = project_text_tokens(special_ids);
        const float* tts_bos = special_projected.data();
        const float* tts_eos = special_projected.data() + static_cast<size_t>(hidden_size);
        const float* tts_pad = special_projected.data() + static_cast<size_t>(2) * static_cast<size_t>(hidden_size);
        tts_pad_embed.assign(tts_pad, tts_pad + hidden_size);

        if (input_len < 8 || ref_id_len < 5 || codec_prefill_len <= 0) {
            throw std::runtime_error("Talker prompt-generation replay ids are too short for voice-clone ICL prompt.");
        }
        std::vector<uint32_t> role_ids(input_ids.begin(), input_ids.begin() + 3);
        std::vector<float> role_projected = project_text_tokens(role_ids);
        prompt_hidden.clear();
        prompt_hidden.reserve(static_cast<size_t>(prompt_len) * static_cast<size_t>(hidden_size));
        prompt_hidden.insert(prompt_hidden.end(), role_projected.begin(), role_projected.end());

        std::vector<const float*> codec_rows;
        codec_rows.reserve(static_cast<size_t>(codec_prefill_len) + 3);
        for (uint32_t token : codec_prefill_ids) {
            codec_rows.push_back(codec_embedding_ptr_for_prompt(token));
        }
        codec_rows.push_back(speaker_embedding.data());
        codec_rows.push_back(codec_embedding_ptr_for_prompt(static_cast<uint32_t>(codec_pad_id_)));
        codec_rows.push_back(codec_embedding_ptr_for_prompt(static_cast<uint32_t>(codec_bos_id_)));

        std::vector<float> row_buf(static_cast<size_t>(hidden_size));
        for (size_t i = 0; i + 1 < codec_rows.size(); ++i) {
            const float* text_row = (i + 2 == codec_rows.size()) ? tts_bos : tts_pad;
            add_rows(text_row, codec_rows[i], row_buf.data());
            append_row(prompt_hidden, row_buf.data());
        }

        std::vector<uint32_t> ref_text_ids(ref_ids.begin() + 3, ref_ids.end() - 2);
        std::vector<uint32_t> text_ids(input_ids.begin() + 3, input_ids.end() - 5);
        std::vector<uint32_t> icl_text_ids;
        icl_text_ids.reserve(ref_text_ids.size() + text_ids.size());
        icl_text_ids.insert(icl_text_ids.end(), ref_text_ids.begin(), ref_text_ids.end());
        icl_text_ids.insert(icl_text_ids.end(), text_ids.begin(), text_ids.end());
        std::vector<float> icl_text_projected = project_text_tokens(icl_text_ids);
        std::vector<float> icl_text_rows;
        icl_text_rows.reserve((icl_text_ids.size() + 1) * static_cast<size_t>(hidden_size));
        icl_text_rows.insert(icl_text_rows.end(), icl_text_projected.begin(), icl_text_projected.end());
        append_row(icl_text_rows, tts_eos);

        const int codec_lens = ref_frame_count + 1;
        const int icl_text_row_count = static_cast<int>(icl_text_rows.size() / static_cast<size_t>(hidden_size));
        for (int t = 0; t < codec_lens; ++t) {
            std::fill(row_buf.begin(), row_buf.end(), 0.f);
            if (t == 0) {
                std::memcpy(row_buf.data(), codec_embedding_ptr_for_prompt(static_cast<uint32_t>(codec_bos_id_)),
                            static_cast<size_t>(hidden_size) * sizeof(float));
            } else {
                const int src_t = t - 1;
                const size_t base = static_cast<size_t>(src_t) * static_cast<size_t>(quantizer_count);
                const float* main = codec_embedding_ptr_for_prompt(ref_codes[base]);
                for (int k = 0; k < hidden_size; ++k) {
                    row_buf[static_cast<size_t>(k)] += main[k];
                }
                for (int q = 1; q < quantizer_count; ++q) {
                    const float* emb = code_predictor_embedding_ptr_for_prompt(q - 1, ref_codes[base + static_cast<size_t>(q)]);
                    for (int k = 0; k < hidden_size; ++k) {
                        row_buf[static_cast<size_t>(k)] += emb[k];
                    }
                }
            }
            const float* text_row = t < icl_text_row_count
                ? icl_text_rows.data() + static_cast<size_t>(t) * static_cast<size_t>(hidden_size)
                : tts_pad;
            for (int k = 0; k < hidden_size; ++k) {
                row_buf[static_cast<size_t>(k)] += text_row[k];
            }
            append_row(prompt_hidden, row_buf.data());
        }
        if (icl_text_row_count > codec_lens) {
            const auto first = icl_text_rows.begin() + static_cast<std::ptrdiff_t>(
                static_cast<size_t>(codec_lens) * static_cast<size_t>(hidden_size));
            trailing_hidden.assign(first, icl_text_rows.end());
        } else {
            trailing_hidden.assign(tts_pad, tts_pad + hidden_size);
        }

        if (static_cast<int>(prompt_hidden.size() / static_cast<size_t>(hidden_size)) != prompt_len ||
            static_cast<int>(trailing_hidden.size() / static_cast<size_t>(hidden_size)) != trailing_len) {
            throw std::runtime_error("Talker prompt-generation replay constructed unexpected prompt/trailing length.");
        }
        if (build_report) {
            prompt_build_report["input_len"] = input_len;
            prompt_build_report["ref_id_len"] = ref_id_len;
            prompt_build_report["codec_prefill_len"] = codec_prefill_len;
            prompt_build_report["prompt"] = diff_stats_json(expected_prompt_hidden.data(), prompt_hidden.data(),
                                                            static_cast<size_t>(prompt_len) * hidden_size, 5e-4f);
            prompt_build_report["trailing"] = diff_stats_json(expected_trailing_hidden.data(), trailing_hidden.data(),
                                                              static_cast<size_t>(trailing_len) * hidden_size, 5e-4f);
            prompt_build_report["tts_pad"] = diff_stats_json(expected_tts_pad_embed.data(), tts_pad_embed.data(),
                                                             static_cast<size_t>(hidden_size), 5e-4f);
        }
    }

    std::vector<named_net> talker_layers;
    for (int i = 0; i < talker_layer_count; ++i) {
        char name[64];
        std::snprintf(name, sizeof(name), "talker_decoder_layer_%02d", i);
        talker_layers.push_back(require_loaded_extra_net(
            manifest_nodes_, extra_nets_, name, "Talker generation replay"));
    }
    const named_net talker_final_norm = require_loaded_extra_net(
        manifest_nodes_, extra_nets_, "talker_final_norm", "Talker generation replay");
    const named_net talker_codec_head = require_loaded_extra_net(
        manifest_nodes_, extra_nets_, "talker_codec_head", "Talker generation replay");

    std::vector<named_net> code_predictor_layers;
    for (int i = 0; i < code_predictor_layer_count; ++i) {
        char name[64];
        std::snprintf(name, sizeof(name), "talker_code_predictor_layer_%02d", i);
        code_predictor_layers.push_back(require_loaded_extra_net(
            manifest_nodes_, extra_nets_, name, "Talker generation replay"));
    }
    const named_net code_predictor_final_norm = require_loaded_extra_net(
        manifest_nodes_, extra_nets_, "talker_code_predictor_final_norm", "Talker generation replay");
    std::vector<named_net> code_predictor_heads;
    code_predictor_heads.reserve(static_cast<size_t>(head_count));
    for (int i = 0; i < head_count; ++i) {
        char name[64];
        std::snprintf(name, sizeof(name), "talker_code_predictor_head_%02d", i);
        code_predictor_heads.push_back(require_loaded_extra_net(
            manifest_nodes_, extra_nets_, name, "Talker generation replay"));
    }

    const ncnn::Mat& talker_mask = payload.talker_mask;
    const ncnn::Mat& talker_cos = payload.talker_cos;
    const ncnn::Mat& talker_sin = payload.talker_sin;
    const ncnn::Mat& code_predictor_mask = payload.code_predictor_mask;
    const ncnn::Mat& code_predictor_cos = payload.code_predictor_cos;
    const ncnn::Mat& code_predictor_sin = payload.code_predictor_sin;

    auto run_single_input = [](const named_net& module, const ncnn::Mat& in_mat, ncnn::Mat& out_mat) -> int {
        if (!module.net) {
            return -1;
        }
        ncnn::Extractor ex = module.net->create_extractor();
        ex.input("in0", in_mat);
        return ex.extract("out0", out_mat);
    };

    auto codec_embedding_ptr = [&](int token) -> const float* {
        if (token < 0 || token >= talker_codec_vocab_) {
            std::ostringstream ss;
            ss << "Talker codec token out of range: " << token;
            throw std::runtime_error(ss.str());
        }
        return talker_codec_embedding_.data() + static_cast<size_t>(token) * hidden_size;
    };
    auto code_predictor_embedding_ptr = [&](int group, int token) -> const float* {
        if (group < 0 || group >= code_predictor_embedding_groups_ ||
            token < 0 || token >= code_predictor_embedding_vocab_) {
            std::ostringstream ss;
            ss << "Code predictor token out of range: group=" << group << " token=" << token;
            throw std::runtime_error(ss.str());
        }
        return code_predictor_embeddings_.data() +
               (static_cast<size_t>(group) * code_predictor_embedding_vocab_ + static_cast<size_t>(token)) *
                   static_cast<size_t>(hidden_size);
    };

    struct TalkerRun {
        int token = -1;
        bool token_match = false;
        bool value_thresholds_passed = false;
        float hidden_max_abs = 0.f;
        float logits_max_abs = 0.f;
        nlohmann::json report;
    };

    std::vector<float> talker_prefix(static_cast<size_t>(talker_window) * hidden_size, 0.f);
    for (int row = 0; row < prompt_len; ++row) {
        std::memcpy(talker_prefix.data() + static_cast<size_t>(row) * hidden_size,
                    prompt_hidden.data() + static_cast<size_t>(row) * hidden_size,
                    static_cast<size_t>(hidden_size) * sizeof(float));
    }

    ncnn::Mat talker_input(hidden_size, talker_window);
    auto run_talker = [&](int valid_len, int output_index, std::vector<float>& hidden_last_out) -> TalkerRun {
        std::memcpy(talker_input.data, talker_prefix.data(),
                    talker_prefix.size() * sizeof(float));
        ncnn::Mat hidden = talker_input;

        ncnn::Mat out;
        for (const auto& layer : talker_layers) {
            ncnn::Extractor ex = layer.net->create_extractor();
            ex.input("in0", hidden);
            ex.input("in1", talker_mask);
            ex.input("in2", talker_cos);
            ex.input("in3", talker_sin);
            const int ret = ex.extract("out0", out);
            if (ret != 0 || out.empty()) {
                throw std::runtime_error("Talker generation replay failed at " + layer.name + ".");
            }
            hidden = out;
        }

        int ret = run_single_input(talker_final_norm, hidden, out);
        if (ret != 0 || out.empty()) {
            throw std::runtime_error("Talker generation replay failed at talker_final_norm.");
        }
        hidden = out;
        if (hidden.dims != 2 || hidden.w != hidden_size || hidden.h < valid_len) {
            std::ostringstream ss;
            ss << "Talker generation hidden shape mismatch: dims=" << hidden.dims
               << " w=" << hidden.w << " h=" << hidden.h
               << " expected w=" << hidden_size << " h>=" << valid_len;
            throw std::runtime_error(ss.str());
        }

        ret = run_single_input(talker_codec_head, hidden, out);
        if (ret != 0 || out.empty()) {
            throw std::runtime_error("Talker generation replay failed at talker_codec_head.");
        }
        if (out.dims != 2 || out.w != talker_vocab || out.h < valid_len) {
            std::ostringstream ss;
            ss << "Talker generation logits shape mismatch: dims=" << out.dims
               << " w=" << out.w << " h=" << out.h
               << " expected w=" << talker_vocab << " h>=" << valid_len;
            throw std::runtime_error(ss.str());
        }

        const float* hidden_last = hidden.row(valid_len - 1);
        const float* logits_last = out.row(valid_len - 1);

        TalkerRun run;
        if (static_cast<int>(hidden_last_out.size()) != hidden_size) {
            hidden_last_out.resize(static_cast<size_t>(hidden_size));
        }
        std::memcpy(hidden_last_out.data(), hidden_last, static_cast<size_t>(hidden_size) * sizeof(float));
        run.token = argmax_f32(logits_last, static_cast<size_t>(talker_vocab));
        if (build_report) {
            const float* expected_hidden_last =
                expected_hidden.data() + static_cast<size_t>(output_index) * hidden_size;
            const float* expected_logits_last =
                expected_logits.data() + static_cast<size_t>(output_index) * talker_vocab;
            const int expected_token = static_cast<int>(expected_main_tokens[static_cast<size_t>(output_index)]);
            nlohmann::json hidden_report =
                diff_stats_json(expected_hidden_last, hidden_last, static_cast<size_t>(hidden_size), 8e-2f);
            nlohmann::json logits_report =
                diff_stats_json(expected_logits_last, logits_last, static_cast<size_t>(talker_vocab), 1.2e-1f);
            run.token_match = run.token == expected_token;
            run.value_thresholds_passed = hidden_report.value("passed", false) &&
                                          logits_report.value("passed", false);
            run.hidden_max_abs = hidden_report.value("max_abs", 0.f);
            run.logits_max_abs = logits_report.value("max_abs", 0.f);
            run.report["valid_len"] = valid_len;
            run.report["output_index"] = output_index;
            run.report["expected_token"] = expected_token;
            run.report["ncnn_token"] = run.token;
            run.report["token_match"] = run.token_match;
            run.report["hidden"] = std::move(hidden_report);
            run.report["logits"] = std::move(logits_report);
            run.report["value_thresholds_passed"] = run.value_thresholds_passed;
            run.report["passed"] = run.token_match;
        }
        return run;
    };

    nlohmann::json code_predictor_debug;
    if (build_report) {
        code_predictor_debug = nlohmann::json::array();
    }
    std::vector<float> code_predictor_prefix(static_cast<size_t>(code_predictor_window) * hidden_size, 0.f);
    ncnn::Mat code_predictor_input(hidden_size, code_predictor_window);
    auto run_code_predictor = [&](const std::vector<float>& past_hidden,
                                  int main_token,
                                  int frame,
                                  std::vector<int>& tokens) {
        std::fill(code_predictor_prefix.begin(), code_predictor_prefix.end(), 0.f);
        std::memcpy(code_predictor_prefix.data(), past_hidden.data(), static_cast<size_t>(hidden_size) * sizeof(float));
        std::memcpy(code_predictor_prefix.data() + static_cast<size_t>(hidden_size), codec_embedding_ptr(main_token),
                    static_cast<size_t>(hidden_size) * sizeof(float));

        tokens.clear();
        for (int head = 0; head < head_count; ++head) {
            const int valid_len = 2 + head;
            std::memcpy(code_predictor_input.data, code_predictor_prefix.data(),
                        code_predictor_prefix.size() * sizeof(float));
            ncnn::Mat hidden = code_predictor_input;

            ncnn::Mat out;
            for (const auto& layer : code_predictor_layers) {
                ncnn::Extractor ex = layer.net->create_extractor();
                ex.input("in0", hidden);
                ex.input("in1", code_predictor_mask);
                ex.input("in2", code_predictor_cos);
                ex.input("in3", code_predictor_sin);
                const int ret = ex.extract("out0", out);
                if (ret != 0 || out.empty()) {
                    throw std::runtime_error("Talker generation replay failed at " + layer.name + ".");
                }
                hidden = out;
            }

            int ret = run_single_input(code_predictor_final_norm, hidden, out);
            if (ret != 0 || out.empty()) {
                throw std::runtime_error("Talker generation replay failed at talker_code_predictor_final_norm.");
            }
            hidden = out;
            const named_net& head_module = code_predictor_heads[static_cast<size_t>(head)];
            ret = run_single_input(head_module, hidden, out);
            if (ret != 0 || out.empty()) {
                throw std::runtime_error("Talker generation replay failed at " + head_module.name + ".");
            }
            if (out.dims != 2 || out.w != code_predictor_vocab || out.h < valid_len) {
                std::ostringstream ss;
                ss << "Talker generation code predictor logits shape mismatch: dims=" << out.dims
                   << " w=" << out.w << " h=" << out.h
                   << " expected w=" << code_predictor_vocab << " h>=" << valid_len;
                throw std::runtime_error(ss.str());
            }
            const float* logits_row = out.row(valid_len - 1);
            const int token = argmax_f32(logits_row, static_cast<size_t>(code_predictor_vocab));
            if (build_report) {
                const int expected_token = static_cast<int>(
                    expected_frame_codes[static_cast<size_t>(frame) * quantizer_count + static_cast<size_t>(head + 1)]);
                if (token != expected_token && code_predictor_debug.size() < 16) {
                    std::vector<int> top_indices;
                    top_indices.reserve(5);
                    for (int idx = 0; idx < code_predictor_vocab; ++idx) {
                        if (static_cast<int>(top_indices.size()) < 5) {
                            top_indices.push_back(idx);
                            std::sort(top_indices.begin(), top_indices.end(), [&](int a, int b) {
                                return logits_row[a] > logits_row[b];
                            });
                        } else if (logits_row[idx] > logits_row[top_indices.back()]) {
                            top_indices.back() = idx;
                            std::sort(top_indices.begin(), top_indices.end(), [&](int a, int b) {
                                return logits_row[a] > logits_row[b];
                            });
                        }
                    }
                    nlohmann::json item;
                    item["frame"] = frame;
                    item["head"] = head;
                    item["selected"] = token;
                    item["expected"] = expected_token;
                    item["selected_logit"] = logits_row[token];
                    item["expected_logit"] = logits_row[expected_token];
                    item["top"] = nlohmann::json::array();
                    for (int idx : top_indices) {
                        item["top"].push_back({{"token", idx}, {"logit", logits_row[idx]}});
                    }
                    code_predictor_debug.push_back(item);
                }
            }
            tokens.push_back(token);
            if (head + 1 < head_count) {
                std::memcpy(code_predictor_prefix.data() + static_cast<size_t>(valid_len) * hidden_size,
                            code_predictor_embedding_ptr(head, token),
                            static_cast<size_t>(hidden_size) * sizeof(float));
            }
        }
    };

    nlohmann::json talker_runs;
    nlohmann::json frames;
    if (build_report) {
        talker_runs = nlohmann::json::array();
        frames = nlohmann::json::array();
    }
    int main_token_matches = 0;
    int code_token_matches = 0;
    int value_threshold_passes = 0;
    float max_hidden_abs = 0.f;
    float max_logits_abs = 0.f;

    std::vector<float> current_past_hidden(static_cast<size_t>(hidden_size));
    TalkerRun current = run_talker(prompt_len, 0, current_past_hidden);
    if (build_report) {
        talker_runs.push_back(current.report);
        if (current.token_match) {
            main_token_matches += 1;
        }
        if (current.value_thresholds_passed) {
            value_threshold_passes += 1;
        }
        max_hidden_abs = std::max(max_hidden_abs, current.hidden_max_abs);
        max_logits_abs = std::max(max_logits_abs, current.logits_max_abs);
    }
    int current_main_token = current.token;
    std::vector<int> generated_codes(static_cast<size_t>(frame_count) * quantizer_count, 0);
    std::vector<int> sub_tokens;
    sub_tokens.reserve(static_cast<size_t>(head_count));
    std::vector<int> frame_tokens(static_cast<size_t>(quantizer_count), 0);
    std::vector<float> frame_embed(static_cast<size_t>(hidden_size), 0.f);

    for (int frame = 0; frame < frame_count; ++frame) {
        run_code_predictor(current_past_hidden, current_main_token, frame, sub_tokens);
        std::fill(frame_tokens.begin(), frame_tokens.end(), 0);
        frame_tokens[0] = current_main_token;
        for (int head = 0; head < head_count; ++head) {
            frame_tokens[static_cast<size_t>(head + 1)] = sub_tokens[static_cast<size_t>(head)];
        }

        int frame_matches = 0;
        for (int q = 0; q < quantizer_count; ++q) {
            const int actual = frame_tokens[static_cast<size_t>(q)];
            generated_codes[static_cast<size_t>(frame) * quantizer_count + q] = actual;
            if (build_report &&
                static_cast<int>(expected_frame_codes[static_cast<size_t>(frame) * quantizer_count + q]) == actual) {
                frame_matches += 1;
                code_token_matches += 1;
            }
        }

        std::fill(frame_embed.begin(), frame_embed.end(), 0.f);
        const float* main_embed = codec_embedding_ptr(current_main_token);
        for (int k = 0; k < hidden_size; ++k) {
            frame_embed[static_cast<size_t>(k)] += main_embed[k];
        }
        for (int head = 0; head < head_count; ++head) {
            const float* emb = code_predictor_embedding_ptr(head, sub_tokens[static_cast<size_t>(head)]);
            for (int k = 0; k < hidden_size; ++k) {
                frame_embed[static_cast<size_t>(k)] += emb[k];
            }
        }
        const float* text_or_pad = frame < trailing_len
            ? trailing_hidden.data() + static_cast<size_t>(frame) * hidden_size
            : tts_pad_embed.data();
        for (int k = 0; k < hidden_size; ++k) {
            frame_embed[static_cast<size_t>(k)] += text_or_pad[k];
        }
        std::memcpy(talker_prefix.data() + static_cast<size_t>(prompt_len + frame) * hidden_size,
                    frame_embed.data(), static_cast<size_t>(hidden_size) * sizeof(float));

        current = run_talker(prompt_len + frame + 1, frame + 1, current_past_hidden);
        if (build_report) {
            talker_runs.push_back(current.report);
            if (current.token_match) {
                main_token_matches += 1;
            }
            if (current.value_thresholds_passed) {
                value_threshold_passes += 1;
            }
            max_hidden_abs = std::max(max_hidden_abs, current.hidden_max_abs);
            max_logits_abs = std::max(max_logits_abs, current.logits_max_abs);

            nlohmann::json frame_json;
            frame_json["frame"] = frame;
            frame_json["codes"] = frame_tokens;
            frame_json["expected_codes"] = nlohmann::json::array();
            for (int q = 0; q < quantizer_count; ++q) {
                frame_json["expected_codes"].push_back(
                    static_cast<int>(expected_frame_codes[static_cast<size_t>(frame) * quantizer_count + q]));
            }
            frame_json["code_matches"] = frame_matches;
            frame_json["code_token_parity_passed"] = frame_matches == quantizer_count;
            frame_json["next_main_token"] = current.token;
            frame_json["expected_next_main_token"] =
                static_cast<int>(expected_main_tokens[static_cast<size_t>(frame + 1)]);
            frames.push_back(frame_json);
        }

        current_main_token = current.token;
    }

    const int total_codes = frame_count * quantizer_count;
    const int total_main_checks = frame_count + 1;
    const int total_decode_frames = ref_frame_count + frame_count;
    std::vector<int> qmajor(static_cast<size_t>(quantizer_count) * total_decode_frames, 0);
    for (int t = 0; t < ref_frame_count; ++t) {
        for (int q = 0; q < quantizer_count; ++q) {
            qmajor[static_cast<size_t>(q) * total_decode_frames + t] =
                static_cast<int>(ref_codes[static_cast<size_t>(t) * quantizer_count + q]);
        }
    }
    for (int t = 0; t < frame_count; ++t) {
        for (int q = 0; q < quantizer_count; ++q) {
            qmajor[static_cast<size_t>(q) * total_decode_frames + ref_frame_count + t] =
                generated_codes[static_cast<size_t>(t) * quantizer_count + q];
        }
    }

    Qwen3TTSResult audio = decode_tokenizer_codes(qmajor, total_decode_frames, ref_frame_count, true);

    if (build_report) {
        nlohmann::json report;
        report["format"] = "qwen3_tts_talker_generation_replay_report_v1";
        report["prompt_source"] = build_prompt_replay ? "cxx_text_refcode_prompt" : "fixture_hidden_prompt";
        report["replay_bin"] = replay_bin_path;
        report["model_path"] = model_path_;
        report["prompt_len"] = prompt_len;
        report["frame_count"] = frame_count;
        report["head_count"] = head_count;
        report["quantizer_count"] = quantizer_count;
        report["talker_window"] = talker_window_;
        report["code_predictor_window"] = code_predictor_window_;
        report["ref_frame_count"] = ref_frame_count;
        report["decoded_frame_count"] = total_decode_frames;
        report["sample_rate"] = audio.sample_rate;
        report["sample_count"] = audio.pcm_f32.size();
        report["main_token_matches"] = main_token_matches;
        report["main_token_checks"] = total_main_checks;
        report["code_token_matches"] = code_token_matches;
        report["code_token_checks"] = total_codes;
        report["code_predictor_debug"] = code_predictor_debug;
        report["value_threshold_passes"] = value_threshold_passes;
        report["value_threshold_checks"] = total_main_checks;
        report["max_hidden_max_abs"] = max_hidden_abs;
        report["max_logits_max_abs"] = max_logits_abs;
        report["talker_token_parity_passed"] = main_token_matches == total_main_checks;
        report["code_token_parity_passed"] = code_token_matches == total_codes;
        report["token_parity_passed"] = report["talker_token_parity_passed"].get<bool>() &&
                                        report["code_token_parity_passed"].get<bool>();
        report["value_thresholds_passed"] = value_threshold_passes == total_main_checks;
        report["pass_criterion"] = "token_parity";
        if (build_prompt_replay) {
            report["prompt_build"] = prompt_build_report;
            report["prompt_build_passed"] =
                prompt_build_report["prompt"].value("passed", false) &&
                prompt_build_report["trailing"].value("passed", false) &&
                prompt_build_report["tts_pad"].value("passed", false);
        }
        report["frames"] = frames;
        report["talker_runs"] = talker_runs;
        report["passed"] = report["token_parity_passed"].get<bool>();
        *report_json = report.dump(2);
    }
    return audio;
}

void ncnn_qwen3_tts::run_tokenizer_decoder_smoke_test() {
    tokenizer_decoder_smoke_report_.clear();
    const int frames = std::max(1, tokenizer_decoder_window_);

    const std::vector<std::string> required = {
        "tokenizer_decoder_preconv",
        "tokenizer_decoder_input_proj",
        "tokenizer_decoder_final_norm",
        "tokenizer_decoder_output_proj",
        "tokenizer_decoder_vocoder_tail",
    };
    for (const auto& name : required) {
        const auto node_it = manifest_nodes_.find(name);
        const auto net_it = extra_nets_.find(name);
        if (node_it == manifest_nodes_.end() || !node_it->second.loaded || net_it == extra_nets_.end() || !net_it->second) {
            return;
        }
    }
    if (!tokenizer_codebook_loaded_) {
        return;
    }

    std::vector<std::string> layer_names;
    for (int i = 0; i < 128; ++i) {
        char name[64];
        std::snprintf(name, sizeof(name), "tokenizer_decoder_layer_%02d", i);
        const auto node_it = manifest_nodes_.find(name);
        const auto net_it = extra_nets_.find(name);
        if (node_it == manifest_nodes_.end() || !node_it->second.loaded || net_it == extra_nets_.end() || !net_it->second) {
            break;
        }
        layer_names.emplace_back(name);
    }
    if (layer_names.empty()) {
        return;
    }

    std::vector<int> codes(static_cast<size_t>(codebook_num_quantizers_) * frames);
    for (int q = 0; q < codebook_num_quantizers_; ++q) {
        for (int t = 0; t < frames; ++t) {
            codes[static_cast<size_t>(q) * frames + t] = (q * 97 + t * 31) % codebook_size_;
        }
    }

    ncnn::Mat hidden = decode_tokenizer_codebook_lookup(codes, frames);
    if (hidden.empty()) {
        tokenizer_decoder_smoke_report_ = "Tokenizer decoder smoke: codebook lookup failed";
        return;
    }

    auto run_single_input = [&](const std::string& name, const ncnn::Mat& in, ncnn::Mat& out) -> int {
        auto net_it = extra_nets_.find(name);
        if (net_it == extra_nets_.end() || !net_it->second) {
            return -1;
        }
        ncnn::Extractor ex = net_it->second->create_extractor();
        ex.input("in0", in);
        return ex.extract("out0", out);
    };

    ncnn::Mat out;
    int ret = run_single_input("tokenizer_decoder_preconv", hidden, out);
    if (ret != 0 || out.empty()) {
        std::ostringstream ss;
        ss << "Tokenizer decoder smoke: failed at tokenizer_decoder_preconv ret=" << ret;
        tokenizer_decoder_smoke_report_ = ss.str();
        return;
    }
    hidden = out;

    ret = run_single_input("tokenizer_decoder_input_proj", hidden, out);
    if (ret != 0 || out.empty()) {
        std::ostringstream ss;
        ss << "Tokenizer decoder smoke: failed at tokenizer_decoder_input_proj ret=" << ret;
        tokenizer_decoder_smoke_report_ = ss.str();
        return;
    }
    hidden = out;

    ncnn::Mat mask(frames, frames, 1);
    ncnn::Mat cos(64, frames, 1);
    ncnn::Mat sin(64, frames, 1);
    mask.fill(0.f);
    cos.fill(1.f);
    sin.fill(0.f);

    for (const auto& name : layer_names) {
        auto net_it = extra_nets_.find(name);
        ncnn::Extractor ex = net_it->second->create_extractor();
        ex.input("in0", hidden);
        ex.input("in1", mask);
        ex.input("in2", cos);
        ex.input("in3", sin);
        ret = ex.extract("out0", out);
        if (ret != 0 || out.empty()) {
            std::ostringstream ss;
            ss << "Tokenizer decoder smoke: failed at " << name << " ret=" << ret;
            tokenizer_decoder_smoke_report_ = ss.str();
            return;
        }
        hidden = out;
    }

    ret = run_single_input("tokenizer_decoder_final_norm", hidden, out);
    if (ret != 0 || out.empty()) {
        std::ostringstream ss;
        ss << "Tokenizer decoder smoke: failed at tokenizer_decoder_final_norm ret=" << ret;
        tokenizer_decoder_smoke_report_ = ss.str();
        return;
    }
    hidden = out;

    ret = run_single_input("tokenizer_decoder_output_proj", hidden, out);
    if (ret != 0 || out.empty()) {
        std::ostringstream ss;
        ss << "Tokenizer decoder smoke: failed at tokenizer_decoder_output_proj ret=" << ret;
        tokenizer_decoder_smoke_report_ = ss.str();
        return;
    }
    hidden = out;

    ret = run_single_input("tokenizer_decoder_vocoder_tail", hidden, out);
    if (ret != 0 || out.empty()) {
        std::ostringstream ss;
        ss << "Tokenizer decoder smoke: failed at tokenizer_decoder_vocoder_tail ret=" << ret;
        tokenizer_decoder_smoke_report_ = ss.str();
        return;
    }

    std::ostringstream ss;
    ss << "Tokenizer decoder smoke: codebook lookup + " << layer_names.size()
       << " decoder layer(s) + vocoder_tail, output dims=" << out.dims
       << " w=" << out.w
       << " h=" << out.h
       << " c=" << out.c;
    tokenizer_decoder_smoke_report_ = ss.str();
}

void ncnn_qwen3_tts::load_bpe_tokenizer(const json& config) {
    const nlohmann::json* tokenizer_cfg = find_tokenizer_config(config);
    if (!tokenizer_cfg) {
        return;
    }

    std::string type = "bpe";
    if (tokenizer_cfg->contains("type") && (*tokenizer_cfg)["type"].is_string()) {
        type = (*tokenizer_cfg)["type"].get<std::string>();
    }

    std::string vocab_file;
    if (!json_get_string(*tokenizer_cfg, "vocab", vocab_file) &&
        !json_get_string(*tokenizer_cfg, "vocab_file", vocab_file) &&
        !json_get_string(*tokenizer_cfg, "tokenizer_file", vocab_file)) {
        return;
    }

    std::string merges_file;
    json_get_string(*tokenizer_cfg, "merges", merges_file);
    if (merges_file.empty()) json_get_string(*tokenizer_cfg, "merges_file", merges_file);
    if (merges_file.empty()) json_get_string(*tokenizer_cfg, "merge_file", merges_file);

    tokenizer_vocab_path_ = resolve_path(vocab_file);
    tokenizer_merges_path_ = merges_file.empty() ? std::string() : resolve_path(merges_file);

    if (!std::filesystem::exists(tokenizer_vocab_path_)) {
        set_runtime_error("Tokenizer vocab missing: " + tokenizer_vocab_path_);
        return;
    }
    if (!tokenizer_merges_path_.empty() && !std::filesystem::exists(tokenizer_merges_path_)) {
        set_runtime_error("Tokenizer merges missing: " + tokenizer_merges_path_);
        return;
    }

    try {
        tokenizer_ = std::make_shared<BpeTokenizer>(BpeTokenizer::LoadFromFiles(
            tokenizer_vocab_path_,
            tokenizer_merges_path_,
            SpecialTokensConfig{},
            false,
            true,
            type == "bbpe" || type == "byte_bpe"));
        if (tokenizer_cfg->contains("added_tokens_decoder") &&
            (*tokenizer_cfg)["added_tokens_decoder"].is_object()) {
            std::vector<std::tuple<int, std::string, bool>> added_tokens;
            for (auto it = (*tokenizer_cfg)["added_tokens_decoder"].begin();
                 it != (*tokenizer_cfg)["added_tokens_decoder"].end(); ++it) {
                int id = -1;
                try {
                    id = std::stoi(it.key());
                } catch (const std::exception&) {
                    continue;
                }
                if (!it.value().is_object() || !it.value().contains("content") ||
                    !it.value()["content"].is_string()) {
                    continue;
                }
                const bool special = it.value().contains("special") &&
                                     it.value()["special"].is_boolean() &&
                                     it.value()["special"].get<bool>();
                added_tokens.emplace_back(id, it.value()["content"].get<std::string>(), special);
            }
            std::sort(added_tokens.begin(), added_tokens.end(),
                      [](const auto& a, const auto& b) { return std::get<0>(a) < std::get<0>(b); });
            for (const auto& entry : added_tokens) {
                tokenizer_->AddAddedToken(std::get<1>(entry), std::get<0>(entry), std::get<2>(entry));
            }
        }
        if (tokenizer_cfg->contains("additional_special_tokens") &&
            (*tokenizer_cfg)["additional_special_tokens"].is_array()) {
            std::vector<std::string> additional_special_tokens;
            for (const auto& token : (*tokenizer_cfg)["additional_special_tokens"]) {
                if (token.is_string()) {
                    additional_special_tokens.push_back(token.get<std::string>());
                }
            }
            tokenizer_->SetAdditionalSpecialTokens(additional_special_tokens, false);
        }
    } catch (const std::exception& e) {
        set_runtime_error(std::string("Tokenizer load failed: ") + e.what());
        return;
    }
}

void ncnn_qwen3_tts::load_tokenizer_codebook_lookup(const json& config) {
    tokenizer_codebook_loaded_ = false;
    tokenizer_codebook_path_.clear();
    codebook_tables_.clear();
    codebook_first_proj_.clear();
    codebook_rest_proj_.clear();

    const nlohmann::json* codebook_cfg = find_tokenizer_codebook_config(config);
    if (!codebook_cfg) {
        return;
    }

    std::string file;
    if (!json_get_string(*codebook_cfg, "file", file)) {
        set_runtime_error("tokenizer_decoder_codebook_lookup missing file.");
        return;
    }

    tokenizer_codebook_path_ = resolve_path(file);
    std::ifstream in(tokenizer_codebook_path_, std::ios::binary);
    if (!in.is_open()) {
        set_runtime_error("Tokenizer codebook lookup file missing: " + tokenizer_codebook_path_);
        return;
    }

    char magic[8] = {};
    if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, "Q3TSCB1\0", 8) != 0) {
        set_runtime_error("Tokenizer codebook lookup file has invalid magic: " + tokenizer_codebook_path_);
        return;
    }

    uint32_t version = 0;
    uint32_t num_quantizers = 0;
    uint32_t codebook_size = 0;
    uint32_t codebook_dim = 0;
    uint32_t output_dim = 0;
    uint32_t semantic_quantizers = 0;
    if (!read_u32_binary(in, version) ||
        !read_u32_binary(in, num_quantizers) ||
        !read_u32_binary(in, codebook_size) ||
        !read_u32_binary(in, codebook_dim) ||
        !read_u32_binary(in, output_dim) ||
        !read_u32_binary(in, semantic_quantizers)) {
        set_runtime_error("Tokenizer codebook lookup file header is truncated: " + tokenizer_codebook_path_);
        return;
    }

    if (version != 1 || num_quantizers == 0 || codebook_size == 0 || codebook_dim == 0 || output_dim == 0 ||
        semantic_quantizers == 0 || semantic_quantizers >= num_quantizers) {
        set_runtime_error("Tokenizer codebook lookup file has unsupported dimensions: " + tokenizer_codebook_path_);
        return;
    }

    codebook_num_quantizers_ = static_cast<int>(num_quantizers);
    codebook_size_ = static_cast<int>(codebook_size);
    codebook_dim_ = static_cast<int>(codebook_dim);
    codebook_output_dim_ = static_cast<int>(output_dim);
    codebook_semantic_quantizers_ = static_cast<int>(semantic_quantizers);

    const size_t table_count = static_cast<size_t>(num_quantizers) * codebook_size * codebook_dim;
    const size_t proj_count = static_cast<size_t>(output_dim) * codebook_dim;
    if (!read_f32_vector(in, codebook_tables_, table_count) ||
        !read_f32_vector(in, codebook_first_proj_, proj_count) ||
        !read_f32_vector(in, codebook_rest_proj_, proj_count)) {
        set_runtime_error("Tokenizer codebook lookup file payload is truncated: " + tokenizer_codebook_path_);
        return;
    }

    tokenizer_codebook_loaded_ = true;
}

void ncnn_qwen3_tts::load_tokenizer_encoder_quantizer(const json& config) {
    tokenizer_encoder_quantizer_loaded_ = false;
    tokenizer_encoder_quantizer_path_.clear();
    encoder_quantizer_semantic_proj_.clear();
    encoder_quantizer_acoustic_proj_.clear();
    encoder_quantizer_tables_.clear();
    encoder_quantizer_table_norms_.clear();
    encoder_quantizer_num_quantizers_ = 0;
    encoder_quantizer_semantic_quantizers_ = 0;
    encoder_quantizer_codebook_size_ = 0;
    encoder_quantizer_input_dim_ = 0;
    encoder_quantizer_codebook_dim_ = 0;
    encoder_quantizer_downsample_rate_ = 1920;

    const nlohmann::json* quantizer_cfg = find_tokenizer_encoder_quantizer_config(config);
    if (!quantizer_cfg) {
        return;
    }

    std::string file;
    if (!json_get_string(*quantizer_cfg, "file", file)) {
        set_runtime_error("tokenizer_encoder_quantizer missing file.");
        return;
    }

    tokenizer_encoder_quantizer_path_ = resolve_path(file);
    std::ifstream in(tokenizer_encoder_quantizer_path_, std::ios::binary);
    if (!in.is_open()) {
        set_runtime_error("Tokenizer encoder quantizer file missing: " + tokenizer_encoder_quantizer_path_);
        return;
    }

    char magic[8] = {};
    if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, "Q3TSEQ1\0", 8) != 0) {
        set_runtime_error("Tokenizer encoder quantizer file has invalid magic: " + tokenizer_encoder_quantizer_path_);
        return;
    }

    uint32_t version = 0;
    uint32_t num_quantizers = 0;
    uint32_t semantic_quantizers = 0;
    uint32_t codebook_size = 0;
    uint32_t input_dim = 0;
    uint32_t codebook_dim = 0;
    uint32_t downsample_rate = 0;
    if (!read_u32_binary(in, version) ||
        !read_u32_binary(in, num_quantizers) ||
        !read_u32_binary(in, semantic_quantizers) ||
        !read_u32_binary(in, codebook_size) ||
        !read_u32_binary(in, input_dim) ||
        !read_u32_binary(in, codebook_dim) ||
        !read_u32_binary(in, downsample_rate)) {
        set_runtime_error("Tokenizer encoder quantizer header is truncated: " + tokenizer_encoder_quantizer_path_);
        return;
    }

    if (version != 1 || num_quantizers == 0 || semantic_quantizers == 0 ||
        semantic_quantizers >= num_quantizers || codebook_size == 0 ||
        input_dim == 0 || codebook_dim == 0 || downsample_rate == 0) {
        set_runtime_error("Tokenizer encoder quantizer file has unsupported dimensions: " + tokenizer_encoder_quantizer_path_);
        return;
    }

    encoder_quantizer_num_quantizers_ = static_cast<int>(num_quantizers);
    encoder_quantizer_semantic_quantizers_ = static_cast<int>(semantic_quantizers);
    encoder_quantizer_codebook_size_ = static_cast<int>(codebook_size);
    encoder_quantizer_input_dim_ = static_cast<int>(input_dim);
    encoder_quantizer_codebook_dim_ = static_cast<int>(codebook_dim);
    encoder_quantizer_downsample_rate_ = static_cast<int>(downsample_rate);

    const size_t proj_count = static_cast<size_t>(codebook_dim) * static_cast<size_t>(input_dim);
    const size_t table_count = static_cast<size_t>(num_quantizers) *
                               static_cast<size_t>(codebook_size) *
                               static_cast<size_t>(codebook_dim);
    if (!read_f32_vector(in, encoder_quantizer_semantic_proj_, proj_count) ||
        !read_f32_vector(in, encoder_quantizer_acoustic_proj_, proj_count) ||
        !read_f32_vector(in, encoder_quantizer_tables_, table_count)) {
        set_runtime_error("Tokenizer encoder quantizer payload is truncated: " + tokenizer_encoder_quantizer_path_);
        return;
    }

    encoder_quantizer_table_norms_.assign(
        static_cast<size_t>(num_quantizers) * static_cast<size_t>(codebook_size), 0.f);
    for (uint32_t q = 0; q < num_quantizers; ++q) {
        for (uint32_t code = 0; code < codebook_size; ++code) {
            const size_t table_offset =
                (static_cast<size_t>(q) * static_cast<size_t>(codebook_size) + static_cast<size_t>(code)) *
                static_cast<size_t>(codebook_dim);
            double sum = 0.0;
            for (uint32_t k = 0; k < codebook_dim; ++k) {
                const float v = encoder_quantizer_tables_[table_offset + static_cast<size_t>(k)];
                sum += static_cast<double>(v) * static_cast<double>(v);
            }
            encoder_quantizer_table_norms_[static_cast<size_t>(q) * static_cast<size_t>(codebook_size) +
                                           static_cast<size_t>(code)] = static_cast<float>(sum);
        }
    }

    tokenizer_encoder_quantizer_loaded_ = true;
}

void ncnn_qwen3_tts::load_talker_embedding_lookup(const json& config) {
    talker_embeddings_loaded_ = false;
    talker_codec_embedding_path_.clear();
    talker_text_embedding_path_.clear();
    code_predictor_embedding_path_.clear();
    talker_codec_embedding_.clear();
    talker_text_embedding_.clear();
    code_predictor_embeddings_.clear();
    talker_codec_vocab_ = talker_codec_dim_ = 0;
    talker_text_vocab_ = talker_text_dim_ = 0;
    code_predictor_embedding_groups_ = code_predictor_embedding_vocab_ = code_predictor_embedding_dim_ = 0;

    const nlohmann::json* embeddings_cfg = find_talker_embeddings_config(config);
    if (!embeddings_cfg) {
        return;
    }

    if (embeddings_cfg->contains("ids") && (*embeddings_cfg)["ids"].is_object()) {
        const auto& ids = (*embeddings_cfg)["ids"];
        json_get_int(ids, "tts_bos_token_id", tts_bos_token_id_);
        json_get_int(ids, "tts_eos_token_id", tts_eos_token_id_);
        json_get_int(ids, "tts_pad_token_id", tts_pad_token_id_);
        json_get_int(ids, "codec_bos_id", codec_bos_id_);
        json_get_int(ids, "codec_pad_id", codec_pad_id_);
        json_get_int(ids, "codec_think_id", codec_think_id_);
        json_get_int(ids, "codec_nothink_id", codec_nothink_id_);
        json_get_int(ids, "codec_think_bos_id", codec_think_bos_id_);
        json_get_int(ids, "codec_think_eos_id", codec_think_eos_id_);
    }

    auto load_single = [&](const char* section_name,
                           uint32_t expected_kind,
                           std::string& path_out,
                           int& rows_out,
                           int& dim_out,
                           std::vector<float>& data_out) -> bool {
        if (!embeddings_cfg->contains(section_name) || !(*embeddings_cfg)[section_name].is_object()) {
            set_runtime_error(std::string("talker_embeddings missing section: ") + section_name);
            return false;
        }
        const auto& section = (*embeddings_cfg)[section_name];
        std::string file;
        if (!json_get_string(section, "file", file)) {
            set_runtime_error(std::string("talker_embeddings.") + section_name + " missing file.");
            return false;
        }
        path_out = resolve_path(file);
        std::ifstream in(path_out, std::ios::binary);
        if (!in.is_open()) {
            set_runtime_error(std::string("Talker embedding file missing: ") + path_out);
            return false;
        }
        char magic[8] = {};
        if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, "Q3TSET1\0", 8) != 0) {
            set_runtime_error(std::string("Talker embedding file has invalid magic: ") + path_out);
            return false;
        }
        uint32_t version = 0;
        uint32_t kind = 0;
        uint32_t rows = 0;
        uint32_t dim = 0;
        if (!read_u32_binary(in, version) || !read_u32_binary(in, kind) ||
            !read_u32_binary(in, rows) || !read_u32_binary(in, dim)) {
            set_runtime_error(std::string("Talker embedding file header is truncated: ") + path_out);
            return false;
        }
        if (version != 1 || kind != expected_kind || rows == 0 || dim == 0) {
            set_runtime_error(std::string("Talker embedding file has unsupported header: ") + path_out);
            return false;
        }
        const size_t count = static_cast<size_t>(rows) * static_cast<size_t>(dim);
        if (!read_f32_vector(in, data_out, count)) {
            set_runtime_error(std::string("Talker embedding file payload is truncated: ") + path_out);
            data_out.clear();
            return false;
        }
        rows_out = static_cast<int>(rows);
        dim_out = static_cast<int>(dim);
        return true;
    };

    auto load_grouped = [&](const char* section_name,
                            uint32_t expected_kind,
                            std::string& path_out,
                            int& groups_out,
                            int& rows_out,
                            int& dim_out,
                            std::vector<float>& data_out) -> bool {
        if (!embeddings_cfg->contains(section_name) || !(*embeddings_cfg)[section_name].is_object()) {
            set_runtime_error(std::string("talker_embeddings missing section: ") + section_name);
            return false;
        }
        const auto& section = (*embeddings_cfg)[section_name];
        std::string file;
        if (!json_get_string(section, "file", file)) {
            set_runtime_error(std::string("talker_embeddings.") + section_name + " missing file.");
            return false;
        }
        path_out = resolve_path(file);
        std::ifstream in(path_out, std::ios::binary);
        if (!in.is_open()) {
            set_runtime_error(std::string("Talker grouped embedding file missing: ") + path_out);
            return false;
        }
        char magic[8] = {};
        if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, "Q3TSEM1\0", 8) != 0) {
            set_runtime_error(std::string("Talker grouped embedding file has invalid magic: ") + path_out);
            return false;
        }
        uint32_t version = 0;
        uint32_t kind = 0;
        uint32_t groups = 0;
        uint32_t rows = 0;
        uint32_t dim = 0;
        if (!read_u32_binary(in, version) || !read_u32_binary(in, kind) ||
            !read_u32_binary(in, groups) || !read_u32_binary(in, rows) || !read_u32_binary(in, dim)) {
            set_runtime_error(std::string("Talker grouped embedding file header is truncated: ") + path_out);
            return false;
        }
        if (version != 1 || kind != expected_kind || groups == 0 || rows == 0 || dim == 0) {
            set_runtime_error(std::string("Talker grouped embedding file has unsupported header: ") + path_out);
            return false;
        }
        const size_t count = static_cast<size_t>(groups) * static_cast<size_t>(rows) * static_cast<size_t>(dim);
        if (!read_f32_vector(in, data_out, count)) {
            set_runtime_error(std::string("Talker grouped embedding file payload is truncated: ") + path_out);
            data_out.clear();
            return false;
        }
        groups_out = static_cast<int>(groups);
        rows_out = static_cast<int>(rows);
        dim_out = static_cast<int>(dim);
        return true;
    };

    const bool codec_ok = load_single("codec", 1, talker_codec_embedding_path_, talker_codec_vocab_,
                                      talker_codec_dim_, talker_codec_embedding_);
    const bool text_ok = load_single("text", 2, talker_text_embedding_path_, talker_text_vocab_,
                                     talker_text_dim_, talker_text_embedding_);
    const bool cp_ok = load_grouped("code_predictor", 3, code_predictor_embedding_path_,
                                    code_predictor_embedding_groups_, code_predictor_embedding_vocab_,
                                    code_predictor_embedding_dim_, code_predictor_embeddings_);
    talker_embeddings_loaded_ = codec_ok && text_ok && cp_ok;
}

void ncnn_qwen3_tts::run_talker_embedding_smoke_test() {
    talker_embedding_smoke_report_.clear();
    if (!talker_embeddings_loaded_) {
        return;
    }

    auto row_checksum = [](const std::vector<float>& table, int rows, int dim, int id) -> float {
        if (rows <= 0 || dim <= 0 || table.empty()) {
            return 0.f;
        }
        const int clamped = std::max(0, std::min(rows - 1, id));
        const size_t offset = static_cast<size_t>(clamped) * static_cast<size_t>(dim);
        const int sample = std::min(dim, 16);
        float sum = 0.f;
        for (int i = 0; i < sample; ++i) {
            sum += table[offset + static_cast<size_t>(i)];
        }
        return sum;
    };

    const float text_sum = row_checksum(talker_text_embedding_, talker_text_vocab_, talker_text_dim_, tts_bos_token_id_);
    const float codec_sum = row_checksum(talker_codec_embedding_, talker_codec_vocab_, talker_codec_dim_, codec_bos_id_);
    float cp_sum = 0.f;
    if (code_predictor_embedding_groups_ > 0 && code_predictor_embedding_vocab_ > 0 && code_predictor_embedding_dim_ > 0) {
        const int clamped = std::max(0, std::min(code_predictor_embedding_vocab_ - 1, codec_pad_id_));
        const size_t offset = static_cast<size_t>(clamped) * static_cast<size_t>(code_predictor_embedding_dim_);
        const int sample = std::min(code_predictor_embedding_dim_, 16);
        for (int i = 0; i < sample; ++i) {
            cp_sum += code_predictor_embeddings_[offset + static_cast<size_t>(i)];
        }
    }

    std::ostringstream ss;
    ss << "Talker embedding lookup smoke: text=" << talker_text_vocab_ << "x" << talker_text_dim_
       << " codec=" << talker_codec_vocab_ << "x" << talker_codec_dim_
       << " code_predictor=" << code_predictor_embedding_groups_ << "x"
       << code_predictor_embedding_vocab_ << "x" << code_predictor_embedding_dim_
       << " sample_checksum=" << (text_sum + codec_sum + cp_sum);
    talker_embedding_smoke_report_ = ss.str();
}

std::string ncnn_qwen3_tts::resolve_path(const std::string& relative_path) const {
    if (relative_path.empty()) return {};
    const std::filesystem::path rel(relative_path);
    if (rel.is_absolute() || rel.has_root_name() || rel.has_root_directory()) {
        throw std::runtime_error("Qwen3-TTS model asset path must be relative to the model directory: " + relative_path);
    }
    for (const auto& part : rel) {
        if (part == "..") {
            throw std::runtime_error("Qwen3-TTS model asset path must not contain '..': " + relative_path);
        }
    }
    return (std::filesystem::path(model_path_) / rel).string();
}

std::vector<std::string> ncnn_qwen3_tts::missing_nodes() const {
    return missing_node_names_;
}

std::vector<std::string> ncnn_qwen3_tts::required_nodes() const {
    return required_node_names_;
}

std::vector<Qwen3TTSCapability> ncnn_qwen3_tts::capabilities() const {
    std::vector<Qwen3TTSCapability> out;
    out.reserve(capability_order_.size());
    for (const auto& name : capability_order_) {
        const auto it = capabilities_.find(name);
        if (it != capabilities_.end()) {
            out.push_back(it->second);
        }
    }
    return out;
}

bool ncnn_qwen3_tts::capability_ready(const std::string& mode) const {
    const std::string name = canonicalize_tts_mode(mode);
    const auto it = capabilities_.find(name);
    return it != capabilities_.end() && capability_status_ready(it->second.status);
}

std::string ncnn_qwen3_tts::capability_status(const std::string& mode) const {
    const std::string name = canonicalize_tts_mode(mode);
    const auto it = capabilities_.find(name);
    if (it == capabilities_.end()) {
        return "unknown";
    }
    return it->second.status;
}

bool ncnn_qwen3_tts::has_loaded_node(const std::string& logical_name) const {
    const auto it = manifest_nodes_.find(logical_name);
    return it != manifest_nodes_.end() && it->second.loaded;
}

bool ncnn_qwen3_tts::has_loaded_node_prefix(const std::string& prefix) const {
    for (const auto& it : manifest_nodes_) {
        if (it.first.rfind(prefix, 0) == 0 && it.second.loaded) {
            return true;
        }
    }
    return false;
}

bool ncnn_qwen3_tts::voice_clone_runtime_ready() const {
    return ok_ &&
           has_loaded_node("speaker_encoder") &&
           has_loaded_node("tokenizer_encoder_latent") &&
           tokenizer_encoder_quantizer_loaded_ &&
           talker_embeddings_loaded_ &&
           has_loaded_node_prefix("talker_decoder_layer_") &&
           has_loaded_node_prefix("talker_code_predictor_layer_") &&
           has_loaded_node("talker_final_norm") &&
           has_loaded_node("talker_text_projection") &&
           has_loaded_node("talker_codec_head") &&
           has_loaded_node_prefix("tokenizer_decoder_layer_") &&
           has_loaded_node("tokenizer_decoder_preconv") &&
           has_loaded_node("tokenizer_decoder_input_proj") &&
           has_loaded_node("tokenizer_decoder_final_norm") &&
           has_loaded_node("tokenizer_decoder_output_proj") &&
           has_loaded_node("tokenizer_decoder_vocoder_tail") &&
           tokenizer_codebook_loaded_ &&
           tokenizer_ != nullptr;
}

void ncnn_qwen3_tts::ensure_capability_ready_or_throw(const std::string& mode) const {
    const std::string name = canonicalize_tts_mode(mode);
    const auto it = capabilities_.find(name);
    if (it == capabilities_.end()) {
        throw std::runtime_error("Qwen3-TTS capability '" + name + "' is not declared by this model package.\n" + dry_run_report());
    }
    if (!capability_status_ready(it->second.status)) {
        std::ostringstream ss;
        ss << "Qwen3-TTS capability '" << name << "' is not supported by this model package."
           << " status=" << it->second.status;
        if (!it->second.reason.empty()) {
            ss << "\nReason: " << it->second.reason;
        }
        ss << "\n" << dry_run_report();
        throw std::runtime_error(ss.str());
    }
}

std::vector<int> ncnn_qwen3_tts::encode_text_as_ids(const std::string& text) const {
    if (!tokenizer_) {
        return {};
    }
    return tokenizer_->encode(text, false, false);
}

std::string ncnn_qwen3_tts::dry_run_report() const {
    std::ostringstream ss;
    ss << "Qwen3-TTS runtime report\n";
    ss << "Model type: " << model_type_ << "\n";
    ss << "Model path: " << model_path_ << "\n";
    ss << "Manifest path: " << manifest_path_ << "\n";
    if (!requested_profile_name_.empty() &&
        requested_profile_name_ != "auto" &&
        requested_profile_name_ != active_profile_name_) {
        ss << "Requested profile: " << requested_profile_name_ << "\n";
    }
    if (!active_profile_name_.empty()) {
        ss << "Active profile: " << active_profile_name_ << "\n";
    } else if (!requested_profile_name_.empty()) {
        ss << "Requested profile: " << requested_profile_name_ << "\n";
    }
    if (!available_profile_names_.empty()) {
        ss << "Available profiles:";
        for (const auto& name : available_profile_names_) {
            ss << " " << name;
        }
        ss << "\n";
    }
    ss << "Sample rate: " << sample_rate_ << "\n";
    ss << "Channels: " << channels_ << "\n";
    ss << "Quantizers: " << num_quantizers_ << "\n";
    ss << "Windows: tokenizer_decoder=" << tokenizer_decoder_window_
       << " talker=" << talker_window_
       << " code_predictor=" << code_predictor_window_ << "\n";
    if (tokenizer_encoder_sample_count_ > 0 || speaker_encoder_frames_ > 0) {
        ss << "Raw input metadata: tokenizer_encoder_samples="
           << (tokenizer_encoder_sample_count_ > 0 ? tokenizer_encoder_sample_count_ : -1)
           << " speaker_encoder_example_frames="
           << (speaker_encoder_frames_ > 0 ? speaker_encoder_frames_ : -1) << "\n";
    }
    if (!capability_order_.empty()) {
        ss << "Capabilities:\n";
        for (const auto& name : capability_order_) {
            const auto it = capabilities_.find(name);
            if (it == capabilities_.end()) {
                continue;
            }
            const auto& cap = it->second;
            ss << "  - " << cap.name << ": " << cap.status;
            if (!cap.native_frontend.empty()) {
                ss << " | native_frontend=" << cap.native_frontend;
            }
            if (!cap.profiles.empty()) {
                ss << " | profiles=";
                for (size_t i = 0; i < cap.profiles.size(); ++i) {
                    if (i > 0) {
                        ss << ",";
                    }
                    ss << cap.profiles[i];
                }
            }
            ss << "\n";
            if (!cap.reason.empty()) {
                ss << "    reason: " << cap.reason << "\n";
            }
        }
    }
    ss << "Scaffold mode: " << (dry_run_mode_ ? "yes" : "no") << "\n";

    ss << "Tokenizer:\n";
    if (tokenizer_) {
        ss << "  - loaded\n";
        if (!tokenizer_vocab_path_.empty()) {
            ss << "  - vocab: " << tokenizer_vocab_path_ << "\n";
        }
        if (!tokenizer_merges_path_.empty()) {
            ss << "  - merges: " << tokenizer_merges_path_ << "\n";
        }
    } else {
        ss << "  - not loaded\n";
        if (!tokenizer_vocab_path_.empty()) {
            ss << "  - vocab: " << tokenizer_vocab_path_ << "\n";
        }
        if (!tokenizer_merges_path_.empty()) {
            ss << "  - merges: " << tokenizer_merges_path_ << "\n";
        }
    }

    ss << "Tokenizer decoder codebook lookup:\n";
    if (tokenizer_codebook_loaded_) {
        ss << "  - loaded\n";
        ss << "  - file: " << tokenizer_codebook_path_ << "\n";
        ss << "  - quantizers=" << codebook_num_quantizers_
           << " codebook_size=" << codebook_size_
           << " codebook_dim=" << codebook_dim_
           << " output_dim=" << codebook_output_dim_
           << " decoder_window=" << tokenizer_decoder_window_ << "\n";
    } else if (!tokenizer_codebook_path_.empty()) {
        ss << "  - not loaded\n";
        ss << "  - file: " << tokenizer_codebook_path_ << "\n";
    } else {
        ss << "  - not configured\n";
    }

    ss << "Tokenizer encoder quantizer:\n";
    if (tokenizer_encoder_quantizer_loaded_) {
        ss << "  - loaded\n";
        ss << "  - file: " << tokenizer_encoder_quantizer_path_ << "\n";
        ss << "  - quantizers=" << encoder_quantizer_num_quantizers_
           << " semantic=" << encoder_quantizer_semantic_quantizers_
           << " codebook_size=" << encoder_quantizer_codebook_size_
           << " input_dim=" << encoder_quantizer_input_dim_
           << " codebook_dim=" << encoder_quantizer_codebook_dim_
           << " downsample=" << encoder_quantizer_downsample_rate_ << "\n";
    } else if (!tokenizer_encoder_quantizer_path_.empty()) {
        ss << "  - not loaded\n";
        ss << "  - file: " << tokenizer_encoder_quantizer_path_ << "\n";
    } else {
        ss << "  - not configured\n";
    }

    ss << "Talker embedding lookup:\n";
    if (talker_embeddings_loaded_) {
        ss << "  - loaded\n";
        ss << "  - codec: " << talker_codec_embedding_path_
           << " rows=" << talker_codec_vocab_ << " dim=" << talker_codec_dim_ << "\n";
        ss << "  - text: " << talker_text_embedding_path_
           << " rows=" << talker_text_vocab_ << " dim=" << talker_text_dim_ << "\n";
        ss << "  - code_predictor: " << code_predictor_embedding_path_
           << " groups=" << code_predictor_embedding_groups_
           << " rows=" << code_predictor_embedding_vocab_
           << " dim=" << code_predictor_embedding_dim_ << "\n";
    } else if (!talker_codec_embedding_path_.empty() || !talker_text_embedding_path_.empty() ||
               !code_predictor_embedding_path_.empty()) {
        ss << "  - not loaded\n";
    } else {
        ss << "  - not configured\n";
    }

    ss << "Registered nodes:\n";
    for (const auto& req : all_node_names_) {
        const auto it = manifest_nodes_.find(req);
        if (it == manifest_nodes_.end()) {
            ss << "  - " << req << ": missing (entry absent)\n";
            continue;
        }
        const auto& node = it->second;
        ss << "  - " << req
           << " | param=" << node.param_file
           << " | bin=" << node.bin_file
           << " | loaded=" << (node.loaded ? "yes" : "no") << "\n";
    }
    for (const auto& it : manifest_nodes_) {
        if (std::find(all_node_names_.begin(), all_node_names_.end(), it.first) != all_node_names_.end()) {
            continue;
        }
        const auto& node = it.second;
        ss << "  - " << it.first << " | extra | param=" << node.param_file
           << " | bin=" << node.bin_file
           << " | loaded=" << (node.loaded ? "yes" : "no") << "\n";
    }

    ss << "Smoke tests: " << (run_smoke_tests_ ? "enabled" : "skipped") << "\n";
    if (!run_smoke_tests_) {
        ss << "  - enable with --dry-run or NCNN_QWEN3_TTS_RUN_SMOKE=1\n";
    }
    if (!talker_stack_smoke_report_.empty()) {
        ss << talker_stack_smoke_report_ << "\n";
    }
    if (!code_predictor_smoke_report_.empty()) {
        ss << code_predictor_smoke_report_ << "\n";
    }
    if (!talker_embedding_smoke_report_.empty()) {
        ss << talker_embedding_smoke_report_ << "\n";
    }
    if (!tokenizer_decoder_smoke_report_.empty()) {
        ss << tokenizer_decoder_smoke_report_ << "\n";
    }

    if (!missing_node_names_.empty()) {
        ss << "Missing required nodes:\n";
        for (const auto& name : missing_node_names_) {
            ss << "  - " << name << "\n";
        }
    }

    if (!runtime_error_.empty()) {
        ss << "Errors:\n" << runtime_error_ << "\n";
    }

    return ss.str();
}

std::string ncnn_qwen3_tts::runtime_report() const {
    return dry_run_report();
}

void ncnn_qwen3_tts::update_missing_node(const std::string& logical_name) {
    if (std::find(missing_node_names_.begin(), missing_node_names_.end(), logical_name) == missing_node_names_.end()) {
        missing_node_names_.push_back(logical_name);
    }
}

void ncnn_qwen3_tts::set_runtime_error(std::string_view reason) {
    if (runtime_error_.empty()) {
        runtime_error_ = std::string(reason);
    } else if (std::string(reason) != runtime_error_) {
        runtime_error_ = runtime_error_ + "\n" + std::string(reason);
    }
}

void ncnn_qwen3_tts::ensure_graphs_ready_or_throw() const {
    if (!ok_ || !runtime_error_.empty()) {
        std::ostringstream err;
        err << "Qwen3-TTS runtime init failed.\n" << dry_run_report();
        throw std::runtime_error(err.str());
    }

    for (const auto& req : required_node_names_) {
        const auto it = manifest_nodes_.find(req);
        if (it == manifest_nodes_.end() || (it->second.required && !it->second.loaded)) {
            throw std::runtime_error("Qwen3-TTS runtime missing required ncnn subgraph: " + req + "\n" + dry_run_report());
        }
    }

    if (!tokenizer_) {
        throw std::runtime_error("Qwen3-TTS runtime tokenizer missing. Add tokenizer.vocab_file and optional tokenizer.merges_file in model.json.\n" + dry_run_report());
    }
}

Qwen3TTSResult ncnn_qwen3_tts::generate(const Qwen3TTSRequest& request,
                                         const Qwen3TTSGenerateConfig& cfg) {
    const std::string mode = request.streaming ? "streaming" : canonicalize_tts_mode(request.mode);
    if (mode == "voice_clone") {
        return generate_voice_clone(request.text, request.ref_audio_path, request.ref_text, cfg);
    }

    ensure_capability_ready_or_throw(mode);
    throw std::runtime_error(
        "Qwen3-TTS capability '" + mode +
        "' is declared ready, but this ncnn_llm runtime build has no native generation implementation wired for it yet.");
}

Qwen3TTSResult ncnn_qwen3_tts::generate_voice_clone(const std::string& text,
                                                     const std::string& ref_audio_path,
                                                     const std::string& ref_text,
                                                     const Qwen3TTSGenerateConfig& cfg) {
    if (cfg.max_new_tokens <= 0) {
        throw std::runtime_error("max_new_tokens must be positive.");
    }
    if (text.empty()) {
        throw std::runtime_error("Qwen3-TTS generation requires non-empty --text.");
    }
    if (ref_audio_path.empty()) {
        throw std::runtime_error("Qwen3-TTS generation requires --ref-audio.");
    }
    if (ref_text.empty()) {
        throw std::runtime_error("Qwen3-TTS generation requires --ref-text.");
    }

    if (cfg.dry_run) {
        throw std::runtime_error("Qwen3-TTS run requested in dry-run mode.\n\n" + dry_run_report());
    }
    ensure_capability_ready_or_throw("voice_clone");

    const std::string assistant_text =
        std::string("<|im_start|>assistant\n") + text + "<|im_end|>\n<|im_start|>assistant\n";
    const std::string reference_text =
        std::string("<|im_start|>assistant\n") + ref_text + "<|im_end|>\n";
    std::vector<int> text_ids = encode_text_as_ids(assistant_text);
    std::vector<int> ref_text_ids = encode_text_as_ids(reference_text);
    if (text_ids.empty() || ref_text_ids.empty()) {
        throw std::runtime_error("Tokenizer is not configured or input text failed to encode.");
    }

    ensure_graphs_ready_or_throw();

    std::string reference_cache_key;
    int ref_frame_count = 0;
    size_t reference_audio_samples = 0;
    int reference_sample_rate = 0;
    int speaker_mel_frames = 0;
    std::string speaker_encoder_node;
    std::vector<uint32_t> ref_codes;
    std::vector<float> speaker_embedding;
    const bool reference_cache_hit =
        make_file_cache_key(ref_audio_path, reference_cache_key) &&
        reference_cache_key == reference_audio_cache_key_ &&
        reference_audio_cache_sample_count_ > 0 &&
        reference_audio_cache_ref_frame_count_ > 0 &&
        !reference_audio_cache_ref_codes_.empty() &&
        !reference_audio_cache_speaker_embedding_.empty();
    if (reference_cache_hit) {
        reference_audio_samples = reference_audio_cache_sample_count_;
        reference_sample_rate = reference_audio_cache_sample_rate_;
        ref_frame_count = reference_audio_cache_ref_frame_count_;
        speaker_mel_frames = reference_audio_cache_speaker_mel_frames_;
        speaker_encoder_node = reference_audio_cache_speaker_encoder_node_;
        ref_codes = reference_audio_cache_ref_codes_;
        speaker_embedding = reference_audio_cache_speaker_embedding_;
    } else {
        WavAudioData ref_audio;
        if (!read_wav_as_float(ref_audio_path, ref_audio)) {
            throw std::runtime_error("Failed to load reference wav: " + ref_audio_path);
        }
        if (ref_audio.samples.empty()) {
            throw std::runtime_error("Reference wav has no samples: " + ref_audio_path);
        }
        if (ref_audio.channels <= 0) {
            throw std::runtime_error("Reference wav has invalid channel count.");
        }
        reference_audio_samples = ref_audio.samples.size();
        reference_sample_rate = ref_audio.sample_rate;
        if (reference_sample_rate != sample_rate_) {
            std::ostringstream ss;
            ss << "Reference wav sample_rate=" << reference_sample_rate
               << " is not supported by the current raw C++ path; expected " << sample_rate_
               << ". Resample the reference wav to 24 kHz for deterministic parity.";
            throw std::runtime_error(ss.str());
        }
        ref_codes = encode_reference_audio_codes(ref_audio.samples, ref_frame_count);
        speaker_mel_frames = speaker_mel_frame_count_for_samples(ref_audio.samples.size());
        speaker_encoder_node = speaker_encoder_for_frame_count(speaker_mel_frames).first;
        speaker_embedding = extract_speaker_embedding(ref_audio.samples);
        if (!reference_cache_key.empty()) {
            reference_audio_cache_key_ = reference_cache_key;
            reference_audio_cache_sample_count_ = reference_audio_samples;
            reference_audio_cache_sample_rate_ = reference_sample_rate;
            reference_audio_cache_channels_ = ref_audio.channels;
            reference_audio_cache_ref_frame_count_ = ref_frame_count;
            reference_audio_cache_speaker_mel_frames_ = speaker_mel_frames;
            reference_audio_cache_speaker_encoder_node_ = speaker_encoder_node;
            reference_audio_cache_ref_codes_ = ref_codes;
            reference_audio_cache_speaker_embedding_ = speaker_embedding;
        }
    }
    if (reference_sample_rate != sample_rate_) {
        std::ostringstream ss;
        ss << "Reference wav sample_rate=" << reference_sample_rate
           << " is not supported by the current raw C++ path; expected " << sample_rate_
           << ". Resample the reference wav to 24 kHz for deterministic parity.";
        throw std::runtime_error(ss.str());
    }
    constexpr int codec_prefill_len = 3;
    const int prompt_len = ref_frame_count + codec_prefill_len + 6;
    const int talker_frame_room = talker_window_ - prompt_len;
    const int decoder_frame_room = tokenizer_decoder_window_ - ref_frame_count;
    if (cfg.max_new_tokens <= 1) {
        throw std::runtime_error("max_new_tokens must be at least 2 for Qwen3-TTS generation.");
    }
    const int frame_count = std::min({cfg.max_new_tokens - 1, talker_frame_room, decoder_frame_room});
    if (frame_count <= 0) {
        std::ostringstream ss;
        ss << "Prompt length " << prompt_len << " / ref frames " << ref_frame_count
           << " leave no room for generation in exported windows: talker_window="
           << talker_window_ << ", tokenizer_decoder_window=" << tokenizer_decoder_window_
           << ". Use a shorter reference prompt or export larger talker/tokenizer decoder windows.";
        throw std::runtime_error(ss.str());
    }

    talker_generation_payload payload = build_raw_prompt_generation_payload(
        text_ids,
        ref_text_ids,
        ref_codes,
        ref_frame_count,
        speaker_embedding,
        frame_count,
        cfg.include_report);
    std::string report;
    std::string* report_ptr = cfg.include_report ? &report : nullptr;
    Qwen3TTSResult out = run_talker_generation_payload(std::move(payload), "<raw-voice-clone>", report_ptr);
    if (cfg.include_report) {
        try {
            json raw_report = json::parse(report);
            raw_report["raw_generation"] = true;
            raw_report["expected_fixture_available"] = false;
            raw_report["pass_criterion"] = "raw_generation_report_only";
            nlohmann::json ref_code_rows = nlohmann::json::array();
            for (int t = 0; t < ref_frame_count; ++t) {
                nlohmann::json row = nlohmann::json::array();
                for (int q = 0; q < codebook_num_quantizers_; ++q) {
                    row.push_back(static_cast<int>(
                        ref_codes[static_cast<size_t>(t) * static_cast<size_t>(codebook_num_quantizers_) +
                                  static_cast<size_t>(q)]));
                }
                ref_code_rows.push_back(std::move(row));
            }
            raw_report["raw_frontend"] = {
                {"reference_audio_samples", reference_audio_samples},
                {"tokenizer_ref_frame_count", ref_frame_count},
                {"speaker_mel_frame_count", speaker_mel_frames},
                {"speaker_encoder_node", speaker_encoder_node},
                {"text_ids", text_ids},
                {"ref_text_ids", ref_text_ids},
                {"ref_codes", std::move(ref_code_rows)},
                {"speaker_embedding", speaker_embedding}
            };
            raw_report["passed"] = nullptr;
            report = raw_report.dump(2);
        } catch (const std::exception&) {
            // Keep the original report if diagnostic JSON annotation fails.
        }
        out.report_json = report;
    }
    return out;
}
