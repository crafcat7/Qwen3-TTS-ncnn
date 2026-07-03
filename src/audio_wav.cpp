#include "audio_wav.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace {

struct RiffHeader {
    char chunk_id[4];
    uint32_t chunk_size;
    char format[4];
};

struct RiffChunkHeader {
    char chunk_id[4];
    uint32_t chunk_size;
};

struct FmtChunk {
    uint16_t audio_format;
    uint16_t num_channels;
    uint32_t sample_rate;
    uint32_t byte_rate;
    uint16_t block_align;
    uint16_t bits_per_sample;
};

bool is_id(const char* id, const char* expected) {
    return std::memcmp(id, expected, 4) == 0;
}

bool read_u32(std::ifstream& in, uint32_t& out) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&out), sizeof(uint32_t)));
}

bool read_u16(std::ifstream& in, uint16_t& out) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&out), sizeof(uint16_t)));
}

float clamp_unit(float x) {
    if (x > 1.0f) return 1.0f;
    if (x < -1.0f) return -1.0f;
    return x;
}

bool ensure_parent_dir(const std::string& path) {
    std::error_code ec;
    const std::filesystem::path file_path(path);
    const std::filesystem::path parent = file_path.parent_path();
    if (parent.empty()) {
        return true;
    }
    if (std::filesystem::exists(parent, ec)) {
        return !ec && std::filesystem::is_directory(parent, ec);
    }
    std::filesystem::create_directories(parent, ec);
    return !ec && std::filesystem::is_directory(parent, ec);
}

} // namespace

bool read_wav_info(const std::string& path, WavAudioInfo& out) {
    out = WavAudioInfo{};

    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        return false;
    }

    RiffHeader riff{};
    if (!in.read(reinterpret_cast<char*>(&riff), sizeof(riff))) {
        return false;
    }

    if (!is_id(riff.chunk_id, "RIFF") || !is_id(riff.format, "WAVE")) {
        return false;
    }

    bool seen_fmt = false;
    bool seen_data = false;
    uint16_t audio_format = 0;
    uint16_t num_channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    uint32_t data_size = 0;

    while (in && (!seen_fmt || !seen_data)) {
        RiffChunkHeader ch{};
        if (!in.read(reinterpret_cast<char*>(&ch), sizeof(ch))) {
            break;
        }

        const std::streamoff pad = static_cast<std::streamoff>(ch.chunk_size & 1);
        if (is_id(ch.chunk_id, "fmt ")) {
            if (ch.chunk_size < 16) {
                return false;
            }
            FmtChunk fmt{};
            if (!read_u16(in, fmt.audio_format)) return false;
            if (!read_u16(in, fmt.num_channels)) return false;
            if (!read_u32(in, fmt.sample_rate)) return false;
            in.seekg(6, std::ios::cur);
            if (!read_u16(in, fmt.bits_per_sample)) return false;

            const uint32_t remaining = ch.chunk_size - 16;
            if (remaining > 0) {
                in.seekg(static_cast<std::streamoff>(remaining), std::ios::cur);
            }
            if (pad > 0) {
                in.seekg(pad, std::ios::cur);
            }

            audio_format = fmt.audio_format;
            num_channels = fmt.num_channels;
            sample_rate = fmt.sample_rate;
            bits_per_sample = fmt.bits_per_sample;
            seen_fmt = true;
        } else if (is_id(ch.chunk_id, "data")) {
            data_size = ch.chunk_size;
            in.seekg(static_cast<std::streamoff>(ch.chunk_size) + pad, std::ios::cur);
            seen_data = true;
        } else {
            in.seekg(static_cast<std::streamoff>(ch.chunk_size) + pad, std::ios::cur);
        }
    }

    if (!seen_fmt || !seen_data) {
        return false;
    }
    if (audio_format != 1 && audio_format != 3) {
        return false;
    }
    if (num_channels == 0 || sample_rate == 0) {
        return false;
    }
    if (bits_per_sample != 16 && bits_per_sample != 32) {
        return false;
    }

    const size_t sample_frame_size = static_cast<size_t>(num_channels) * (bits_per_sample / 8);
    if (sample_frame_size == 0) {
        return false;
    }
    const size_t frame_count = static_cast<size_t>(data_size) / sample_frame_size;
    if (frame_count == 0) {
        return false;
    }

    out.sample_count = frame_count;
    out.sample_rate = static_cast<int>(sample_rate);
    out.channels = static_cast<int>(num_channels);
    out.bits_per_sample = static_cast<int>(bits_per_sample);
    return true;
}

bool read_wav_as_float(const std::string& path, WavAudioData& out) {
    out.samples.clear();
    out.sample_rate = 24000;
    out.channels = 1;
    out.bits_per_sample = 16;

    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        return false;
    }

    RiffHeader riff{};
    if (!in.read(reinterpret_cast<char*>(&riff), sizeof(riff))) {
        return false;
    }

    if (!is_id(riff.chunk_id, "RIFF") || !is_id(riff.format, "WAVE")) {
        return false;
    }

    bool seen_fmt = false;
    bool seen_data = false;
    uint16_t audio_format = 0;
    uint16_t num_channels = 1;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    std::vector<uint8_t> data_bytes;

    while (in && !seen_data) {
        RiffChunkHeader ch{};
        if (!in.read(reinterpret_cast<char*>(&ch), sizeof(ch))) {
            break;
        }

        if (is_id(ch.chunk_id, "fmt ")) {
            FmtChunk fmt{};
            if (!read_u16(in, fmt.audio_format)) return false;
            if (!read_u16(in, fmt.num_channels)) return false;
            if (!read_u32(in, fmt.sample_rate)) return false;

            in.seekg(6, std::ios::cur); // byte_rate + block_align
            if (!read_u16(in, fmt.bits_per_sample)) return false;

            const uint32_t remaining = ch.chunk_size > 16 ? ch.chunk_size - 16 : 0;
            if (remaining > 0) {
                in.seekg(remaining, std::ios::cur);
            }

            audio_format = fmt.audio_format;
            num_channels = fmt.num_channels;
            sample_rate = fmt.sample_rate;
            bits_per_sample = fmt.bits_per_sample;
            seen_fmt = true;
        } else if (is_id(ch.chunk_id, "data")) {
            data_bytes.resize(ch.chunk_size);
            if (!in.read(reinterpret_cast<char*>(data_bytes.data()), ch.chunk_size)) {
                return false;
            }
            seen_data = true;
        } else {
            in.seekg(ch.chunk_size, std::ios::cur);
        }
    }

    if (!seen_fmt || !seen_data) {
        return false;
    }
    if (audio_format != 1 && audio_format != 3) {
        return false;
    }
    if (num_channels == 0 || sample_rate == 0) {
        return false;
    }
    if (bits_per_sample != 16 && bits_per_sample != 32) {
        return false;
    }

    const size_t sample_frame_size = static_cast<size_t>(num_channels) * (bits_per_sample / 8);
    if (sample_frame_size == 0) return false;
    const size_t frame_count = data_bytes.size() / sample_frame_size;
    if (frame_count == 0) {
        return false;
    }

    out.sample_rate = static_cast<int>(sample_rate);
    out.channels = static_cast<int>(num_channels);
    out.bits_per_sample = static_cast<int>(bits_per_sample);
    out.samples.resize(frame_count, 0.0f);

    if (audio_format == 1 && bits_per_sample == 16) {
        const int16_t* samples = reinterpret_cast<const int16_t*>(data_bytes.data());
        for (size_t f = 0; f < frame_count; ++f) {
            float sum = 0.0f;
            for (size_t c = 0; c < num_channels; ++c) {
                sum += static_cast<float>(samples[f * num_channels + c]) / 32768.0f;
            }
            out.samples[f] = sum / static_cast<float>(num_channels);
        }
        return true;
    }

    if (audio_format == 3 && bits_per_sample == 32) {
        const float* samples = reinterpret_cast<const float*>(data_bytes.data());
        for (size_t f = 0; f < frame_count; ++f) {
            float sum = 0.0f;
            for (size_t c = 0; c < num_channels; ++c) {
                sum += samples[f * num_channels + c];
            }
            out.samples[f] = clamp_unit(sum / static_cast<float>(num_channels));
        }
        return true;
    }

    return false;
}

bool write_wav_from_int16(const std::string& path, const std::vector<int16_t>& samples, int sample_rate, int channels) {
    if (samples.empty() || sample_rate <= 0 || channels <= 0) {
        return false;
    }
    if (!ensure_parent_dir(path)) {
        return false;
    }

    const uint32_t total_samples = static_cast<uint32_t>(samples.size());
    const uint32_t bytes_per_sample = 2;
    const uint16_t bits_per_sample = 16;
    const uint16_t block_align = static_cast<uint16_t>(channels * bytes_per_sample);
    const uint32_t byte_rate = static_cast<uint32_t>(sample_rate * block_align);
    const uint32_t data_bytes = total_samples * bytes_per_sample;
    const uint32_t chunk_size = 36 + data_bytes;

    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) return false;

    RiffHeader riff{};
    std::memcpy(riff.chunk_id, "RIFF", 4);
    riff.chunk_size = chunk_size;
    std::memcpy(riff.format, "WAVE", 4);

    if (!out.write(reinterpret_cast<const char*>(&riff), sizeof(riff))) return false;

    RiffChunkHeader fmt_header{};
    std::memcpy(fmt_header.chunk_id, "fmt ", 4);
    fmt_header.chunk_size = 16;
    if (!out.write(reinterpret_cast<const char*>(&fmt_header), sizeof(fmt_header))) return false;

    FmtChunk fmt{};
    fmt.audio_format = 1;
    fmt.num_channels = static_cast<uint16_t>(channels);
    fmt.sample_rate = static_cast<uint32_t>(sample_rate);
    fmt.byte_rate = byte_rate;
    fmt.block_align = block_align;
    fmt.bits_per_sample = bits_per_sample;
    if (!out.write(reinterpret_cast<const char*>(&fmt), sizeof(fmt))) return false;

    RiffChunkHeader data_header{};
    std::memcpy(data_header.chunk_id, "data", 4);
    data_header.chunk_size = data_bytes;
    if (!out.write(reinterpret_cast<const char*>(&data_header), sizeof(data_header))) return false;

    return out.write(reinterpret_cast<const char*>(samples.data()), data_bytes).good();
}

bool write_wav_i16(const std::string& path, const std::vector<float>& samples, int sample_rate, int channels) {
    if (samples.empty() || sample_rate <= 0 || channels <= 0) {
        return false;
    }
    std::vector<int16_t> i16(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
        float x = clamp_unit(samples[i]);
        i16[i] = static_cast<int16_t>(x * 32767.0f);
    }
    return write_wav_from_int16(path, i16, sample_rate, channels);
}

bool write_wav_f32(const std::string& path, const std::vector<float>& samples, int sample_rate, int channels) {
    if (samples.empty() || sample_rate <= 0 || channels <= 0) {
        return false;
    }
    if (!ensure_parent_dir(path)) {
        return false;
    }

    const uint32_t total_samples = static_cast<uint32_t>(samples.size());
    const uint32_t bytes_per_sample = 4;
    const uint16_t bits_per_sample = 32;
    const uint16_t block_align = static_cast<uint16_t>(channels * bytes_per_sample);
    const uint32_t byte_rate = static_cast<uint32_t>(sample_rate * block_align);
    const uint32_t data_bytes = total_samples * bytes_per_sample;
    const uint32_t chunk_size = 36 + data_bytes;

    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) return false;

    RiffHeader riff{};
    std::memcpy(riff.chunk_id, "RIFF", 4);
    riff.chunk_size = chunk_size;
    std::memcpy(riff.format, "WAVE", 4);
    if (!out.write(reinterpret_cast<const char*>(&riff), sizeof(riff))) return false;

    RiffChunkHeader fmt_header{};
    std::memcpy(fmt_header.chunk_id, "fmt ", 4);
    fmt_header.chunk_size = 16;
    if (!out.write(reinterpret_cast<const char*>(&fmt_header), sizeof(fmt_header))) return false;

    FmtChunk fmt{};
    fmt.audio_format = 3;
    fmt.num_channels = static_cast<uint16_t>(channels);
    fmt.sample_rate = static_cast<uint32_t>(sample_rate);
    fmt.byte_rate = byte_rate;
    fmt.block_align = block_align;
    fmt.bits_per_sample = bits_per_sample;
    if (!out.write(reinterpret_cast<const char*>(&fmt), sizeof(fmt))) return false;

    RiffChunkHeader data_header{};
    std::memcpy(data_header.chunk_id, "data", 4);
    data_header.chunk_size = data_bytes;
    if (!out.write(reinterpret_cast<const char*>(&data_header), sizeof(data_header))) return false;

    return out.write(reinterpret_cast<const char*>(samples.data()), data_bytes).good();
}
