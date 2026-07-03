#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct WavAudioInfo {
    size_t sample_count = 0;
    int sample_rate = 0;
    int channels = 0;
    int bits_per_sample = 0;
};

struct WavAudioData {
    std::vector<float> samples;
    int sample_rate = 24000;
    int channels = 1;
    int bits_per_sample = 16;
};

bool read_wav_info(const std::string& path, WavAudioInfo& out);
bool read_wav_as_float(const std::string& path, WavAudioData& out);
bool write_wav_f32(const std::string& path, const std::vector<float>& samples, int sample_rate, int channels = 1);
bool write_wav_i16(const std::string& path, const std::vector<float>& samples, int sample_rate, int channels = 1);

bool write_wav_from_int16(const std::string& path,
                          const std::vector<int16_t>& samples,
                          int sample_rate,
                          int channels = 1);
