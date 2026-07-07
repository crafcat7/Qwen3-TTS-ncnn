# Qwen3-TTS ncnn

> For issues:https://github.com/Tencent/ncnn/issues/6791

Standalone Qwen3-TTS 0.6B voice-clone export and runtime package for ncnn.

本项目把 `Qwen3-TTS-12Hz-0.6B-Base` 的 PyTorch 推理链路拆成一组可被 pnnx/ncnn 稳定导出的子图，并在 C++ 侧补齐 tokenizer、音频前处理、prompt 构造、RVQ 量化、生成调度和 wav 写出逻辑。当前可运行能力是 0.6B Base 的 deterministic `voice_clone`，输入为 `text + ref_audio.wav + ref_text`，输出为 24 kHz mono wav。

## 技术架构

主要目录：

```text
src/
  qwen3_tts_runtime.*        C++ runtime：模型加载、profile 选择、voice_clone 推理、replay 调试
  audio_wav.*                wav 读写
  utils/tokenizer/*          Qwen2 byte-level BPE tokenizer
examples/
  qwen3_tts/                 独立 CLI：qwen3_tts_ncnn
  llm_ncnn_run/              ncnn-llm 风格统一 CLI：llm_ncnn_run --tts
export/
  qwen3_tts_export.py        PyTorch -> pnnx -> ncnn 子图导出
tools/qwen3_tts/
  validate/merge/inspect     模型包校验、局部导出合并、能力扫描
tests/parity/
  *.py                       PyTorch 与 ncnn 的结构/音频 parity 测试
```

运行时不把整个 PyTorch 模型一次性转换成一个 ncnn graph，而是采用“ncnn 子图 + C++ 原生前端”的结构：

```text
text/ref_text
  -> C++ BPE tokenizer
  -> C++ prompt builder

ref_audio.wav
  -> C++ wav loader + log-mel
  -> speaker_encoder.ncnn
  -> speaker embedding

ref_audio.wav
  -> tokenizer_encoder_latent.ncnn
  -> C++ Mimi split-RVQ quantizer
  -> reference codec ids

prompt + speaker embedding + reference codec ids
  -> talker_decoder_layer_00..27.ncnn
  -> talker_codec_head.ncnn
  -> main codec id
  -> talker_code_predictor_layer_00..04.ncnn
  -> 15 个剩余 codebook ids
  -> tokenizer_decoder split ncnn graph
  -> wav writer
```

模型包目录通常是 `build\qwen3_tts_export`，核心入口文件是 `model.json`。它记录 profile、capability、各个 ncnn param/bin 的相对路径、tokenizer 资源、embedding/RVQ sidecar 文件以及固定窗口大小。当前主要 profile 是 `v38_raw_general`：

- `tokenizer_encoder_sample_count = 193920`
- `talker_window = 117`
- `tokenizer_decoder_window = 128`
- `code_predictor_window = 16`
- `sample_rate = 24000`

## 代码 Workflow

1. **导出模型包**
   `export\qwen3_tts_export.py` 从本地 PyTorch checkpoint 读取模型，把 speaker encoder、tokenizer encoder latent、talker layers、code predictor、tokenizer decoder/vocoder 等模块拆开导出为 ncnn param/bin，并写出 `model.json` 和 sidecar 二进制资源。

2. **合并与校验**
   `tools\qwen3_tts\merge_partial_exports.py` / `add_speaker_bucket.py` 用来把不同窗口或不同 speaker frame bucket 的局部导出合进同一个模型包。`validate_profile_package.py` 校验 profile、文件路径、缺失模块、能力 schema 和输入长度是否能被当前 profile 覆盖。

3. **构建 C++ runtime**
   CMake 构建静态库 `qwen3_tts_runtime`，并生成两个可执行文件：
   - `qwen3_tts_ncnn.exe`：独立 TTS CLI。
   - `llm_ncnn_run.exe`：带 `--tts` 参数的统一入口。

4. **运行推理**
   CLI 解析参数后构造 `Qwen3TTSRequest` 和 `Qwen3TTSGenerateConfig`，调用 `ncnn_qwen3_tts::generate()`。runtime 会加载 `model.json`、tokenizer、ncnn 子图、embedding/RVQ 表，自动选择 profile，然后执行 voice clone。

5. **Parity 验证**
   `tests\parity\qwen3_tts_raw_parity_suite.py` 等脚本生成 PyTorch baseline，并与 ncnn 输出做 code token、waveform 和 audible sanity 对比。根目录脚本 `scripts\run_fresh_96k_parity.ps1` 把构建、导出、补 speaker bucket、生成音频和 parity 检查串成一次完整流程。

## 运行依赖

### C++ 构建依赖

- CMake 3.20+
- 支持 C++20 的编译器；当前 Windows 命令使用 MinGW Makefiles
- [ncnn](https://github.com/Tencent/ncnn) 源码树或已安装 CMake package
- `nlohmann/json`，可通过 CMake package、vcpkg，或 `-DNLOHMANN_JSON_INCLUDE_DIR=<include>` 指定头文件目录

### 导出与校验依赖

- Python 3.9+
- PyTorch / torchaudio
- transformers
- accelerate
- librosa
- soundfile
- numpy
- pnnx，可使用 ncnn 构建产物中的 `pnnx.exe`
- Qwen-TTS Python 包；如果本地放置了 `models\Qwen3-TTS` 源码快照，可参考其中 `pyproject.toml` 的原始依赖

脚本会优先读取这些环境变量。请按自己的本地安装位置设置：

```powershell
$env:NCNN_DIR = "<path-to-ncnn>"
$env:PYTHON   = "<path-to-python>"
$env:PNNX     = "<path-to-pnnx>"
```

## 构建

```powershell
$env:NCNN_DIR = "<path-to-ncnn>"

cmake -S . -B build_cmake -G "MinGW Makefiles" `
  -DNCNN_DIR="$env:NCNN_DIR" `
  -DNCNN_VULKAN=OFF `
  -DCMAKE_BUILD_TYPE=Release

cmake --build build_cmake --target qwen3_tts_ncnn llm_ncnn_run -j 4
```

如果 CMake 找不到 `nlohmann_json`，额外传入：

```powershell
-DNLOHMANN_JSON_INCLUDE_DIR="C:\path\to\include"
```

生成物：

```text
build_cmake\bin\qwen3_tts_ncnn.exe
build_cmake\bin\llm_ncnn_run.exe
```

## 生成第一个音频

最省事的端到端方式是运行完整导出与 parity 脚本：

```powershell
$env:NCNN_DIR = "<path-to-ncnn>"
$env:PYTHON   = "<path-to-python>"
$env:PNNX     = "<path-to-pnnx>"

.\scripts\run_fresh_96k_parity.ps1
```

脚本会：

- 构建 `qwen3_tts_ncnn` 和 `llm_ncnn_run`
- 导出 `build\qwen3_tts_export`
- 为 96k reference case 补充 `speaker_encoder_375`，即输入长度为 375 个 mel frame 的 speaker encoder ncnn 子图
- 截取 `examples\qwen3_tts\ref.wav` 的前 96000 个 sample
- 生成 ncnn 音频并和 PyTorch baseline 对齐

成功后，首个可听音频在：

```text
build\qwen3_tts_validation\fresh_96k_parity\ncnn.wav
```

也可以在模型包已经存在后手动运行：

```powershell
$MODEL_DIR = "build\qwen3_tts_export"
$VAL = "build\qwen3_tts_validation\fresh_96k_parity"
$TEXT = "This longer prompt exercises more text-side context before codec headroom is consumed; if everything is wired correctly, it should still stay stable and deterministic under the same profile and short reference path."
$REF_TEXT = "Hello everyone, welcome to the voice clone test."

build_cmake\bin\qwen3_tts_ncnn.exe `
  --model $MODEL_DIR `
  --profile v38_raw_general `
  --text "$TEXT" `
  --ref-audio "$VAL\ref_96k.wav" `
  --ref-text "$REF_TEXT" `
  --max-new-tokens 59 `
  --top-k 1 `
  --top-p 1 `
  --temperature 1 `
  --output "$VAL\first.wav" `
  --report-json "$VAL\first_report.json"
```

输出是 24 kHz mono wav。`--profile` 也可以省略或设置为 `auto`，runtime 会按 reference 长度和生成预算选择可用 profile。

## Full Export And Parity Validation

```powershell
.\scripts\run_fresh_96k_parity.ps1
```

Expected final checks:

```text
speaker_encoder_node = speaker_encoder_375
speaker_mel_frame_count = 375
code_tokens = 928 / 928
compare_pass = True
```

The main outputs are written under:

```text
build\qwen3_tts_validation\fresh_96k_parity
```

## 依赖的项目

- **Qwen/Qwen3-TTS**：原始 PyTorch TTS 实现、模型结构、tokenizer、推理模板和 finetuning/demo 代码；可作为本地源码快照放在 `models\Qwen3-TTS`。
- **Qwen3-TTS-12Hz-0.6B-Base**：当前 voice clone runtime 使用的 0.6B Base checkpoint；示例脚本默认从 `models\Qwen3-TTS-12Hz-0.6B-Base` 读取。
- **Qwen3-TTS-Tokenizer-12Hz**：Mimi/tokenizer checkpoint；示例脚本默认从 `models\Qwen3-TTS-Tokenizer-12Hz` 读取。
- **Tencent ncnn**：C++ 推理后端和 ncnn param/bin runtime。
- **pnnx**：PyTorch 子图到 ncnn 的导出工具，通常来自 ncnn 构建产物。
- **nlohmann/json**：C++ runtime 读取 `model.json`、manifest、profile 和报告 JSON。
- **PyTorch / transformers / torchaudio / librosa / soundfile / numpy**：导出、PyTorch baseline、音频处理和 parity 测试使用。

## Notes

- 当前 release path 支持 deterministic `voice_clone`；`custom_voice`、`voice_design`、`streaming` 已有 capability gate，但还不是可用的 native ncnn 推理路径。
- `speaker_encoder_375` 是按输入 mel 帧数命名的 speaker encoder bucket。96k reference-audio parity case 的 24 kHz reference wav 会被转换成 375 个 speaker mel frame，所以 runtime 会选择这个 ncnn 子图来提取 speaker embedding。
- 完整导出会先生成 757-frame 的基础 `speaker_encoder` bucket，再用 `tools\qwen3_tts\add_speaker_bucket.py` 合入 375-frame bucket。
- 生成的 ncnn 模型包默认不提交进仓库；重新运行脚本可生成 `build\qwen3_tts_export`。
- 默认关闭 Vulkan，因为当前 runtime path 使用 CPU ncnn 推理。需要实验 Vulkan 时显式传入 `-DNCNN_VULKAN=ON`。
