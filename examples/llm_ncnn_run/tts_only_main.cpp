#include "options.h"
#include "qwen3_tts_runner.h"

#include <filesystem>
#include <iostream>

namespace {

std::string normalize_model_path(std::string path) {
    std::filesystem::path p(path);
    if (p.is_absolute()) return path;
    if (!p.has_parent_path()) {
        return (std::filesystem::path("./assets") / p).string();
    }
    return path;
}

} // namespace

int main(int argc, char** argv) {
    Options opt = parse_options(argc, argv);
    opt.model_path = normalize_model_path(opt.model_path);

    if (!std::filesystem::exists(opt.model_path)) {
        std::cerr << "Model path does not exist: " << opt.model_path << "\n";
        return 1;
    }

    if (!opt.run_tts) {
        std::cerr << "This standalone llm_ncnn_run build only includes Qwen3-TTS. "
                  << "Pass --tts plus TTS arguments.\n";
        return 2;
    }

    return run_tts_cli(opt);
}
