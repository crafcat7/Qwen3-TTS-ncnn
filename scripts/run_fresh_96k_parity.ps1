$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true

Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not $env:NCNN_DIR) {
  throw "Set NCNN_DIR to the ncnn source tree or installed package directory."
}
if (-not $env:PYTHON) {
  $env:PYTHON = "python"
}
if (-not $env:PNNX) {
  throw "Set PNNX to the pnnx executable path."
}

$NCNN_DIR = $env:NCNN_DIR
$PY       = $env:PYTHON
$PNNX     = $env:PNNX

$OUT     = "build\qwen3_tts_export"
$SPK375  = "build\qwen3_tts_export_speaker375_patch"
$VAL     = "build\qwen3_tts_validation\fresh_96k_parity"

$TEXT = "This longer prompt exercises more text-side context before codec headroom is consumed; if everything is wired correctly, it should still stay stable and deterministic under the same profile and short reference path."
$REF_TEXT = "Hello everyone, welcome to the voice clone test."

cmake -S . -B build_cmake -G "MinGW Makefiles" `
  -DNCNN_DIR="$NCNN_DIR" `
  -DNCNN_VULKAN=OFF `
  -DCMAKE_BUILD_TYPE=Release

cmake --build build_cmake --target qwen3_tts_ncnn llm_ncnn_run -j 4

Remove-Item $OUT -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item $SPK375 -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item $VAL -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $VAL | Out-Null

& $PY export\qwen3_tts_export.py `
  --model-path models\Qwen3-TTS-12Hz-0.6B-Base `
  --tokenizer-path models\Qwen3-TTS-Tokenizer-12Hz `
  --out-dir $OUT `
  --dtype fp32 `
  --pnnx-path $PNNX `
  --modules all `
  --profile-name v38_raw_general `
  --talker-layer-count 28 `
  --code-predictor-layer-count 5 `
  --tokenizer-decoder-layer-count 8 `
  --talker-seq-len 117 `
  --code-predictor-seq-len 16 `
  --tokenizer-decoder-seq-len 128 `
  --speaker-encoder-frames 757 `
  --tokenizer-encoder-sample-count 193920 `
  --export-talker-embeddings

& $PY export\qwen3_tts_export.py `
  --model-path models\Qwen3-TTS-12Hz-0.6B-Base `
  --tokenizer-path models\Qwen3-TTS-Tokenizer-12Hz `
  --out-dir $SPK375 `
  --dtype fp32 `
  --pnnx-path $PNNX `
  --modules speaker_encoder `
  --profile-name speaker_encoder_375_patch `
  --speaker-encoder-frames 375 `
  --tokenizer-encoder-sample-count 193920

& $PY tools\qwen3_tts\add_speaker_bucket.py `
  --model-dir $OUT `
  --bucket-dir $SPK375 `
  --frames 375

& $PY tools\qwen3_tts\validate_profile_package.py `
  --model-dir $OUT `
  --ref-samples 96000 `
  --max-new-tokens 59 `
  --json-out "$VAL\profile_validate_96k_59.json"

$env:VAL_DIR = (Resolve-Path $VAL).Path
$env:REF_SRC = (Resolve-Path "examples\qwen3_tts\ref.wav").Path

@'
import os
import numpy as np
import soundfile as sf
from pathlib import Path

src = Path(os.environ["REF_SRC"])
val = Path(os.environ["VAL_DIR"])
dst = val / "ref_96k.wav"

audio, sr = sf.read(str(src), dtype="float32", always_2d=False)
audio = np.asarray(audio, dtype=np.float32)
if audio.ndim > 1:
    audio = audio[:, 0]

sf.write(str(dst), audio[:96000], sr, subtype="FLOAT")
print("wrote", dst, "sr", sr, "samples", audio[:96000].shape[0])
'@ | & $PY -

& $PY tests\parity\qwen3_tts_generation_trace.py `
  --model-path models\Qwen3-TTS-12Hz-0.6B-Base `
  --text "$TEXT" `
  --ref-text "$REF_TEXT" `
  --ref-audio "$VAL\ref_96k.wav" `
  --language Auto `
  --max-new-tokens 59 `
  --seed 2026 `
  --torch-threads 1 `
  --json-out "$VAL\pytorch_trace.json" `
  --wav-out "$VAL\pytorch.wav" `
  --npz-out "$VAL\pytorch_trace.npz"

& .\build_cmake\bin\qwen3_tts_ncnn.exe `
  --model $OUT `
  --profile v38_raw_general `
  --text "$TEXT" `
  --ref-audio "$VAL\ref_96k.wav" `
  --ref-text "$REF_TEXT" `
  --max-new-tokens 59 `
  --top-k 1 `
  --top-p 1 `
  --temperature 1 `
  --output "$VAL\ncnn.wav" `
  --report-json "$VAL\ncnn_report.json"

& $PY tests\parity\qwen3_tts_compare.py `
  --pytorch-dir $VAL `
  --ncnn-dir $VAL `
  --pytorch-wav "$VAL\pytorch.wav" `
  --ncnn-wav "$VAL\ncnn.wav" `
  --out-dir "$VAL\compare" `
  --json-name compare.json `
  --report-name compare.md `
  --max-abs-thr 0.0005 `
  --mae-thr 0.0005 `
  --rmse-thr 0.0005 `
  --length-policy trim `
  --require-audible true `
  --min-peak 0.01 `
  --min-rms 0.001 `
  --active-threshold 0.001 `
  --min-active-ratio 0.02 `
  --min-duration 1.0 `
  --audio-sanity-target both

$env:VAL_DIR = (Resolve-Path $VAL).Path

@'
import os
import json
import numpy as np
from pathlib import Path

val = Path(os.environ["VAL_DIR"])
rep = json.loads((val / "ncnn_report.json").read_text(encoding="utf-8"))
raw = rep.get("raw_frontend") or {}

z = np.load(val / "pytorch_trace.npz", allow_pickle=True)
pt = np.asarray(z["talker_codes"])
pt = pt[0] if pt.ndim == 3 else pt
nc = np.asarray([f["codes"] for f in rep.get("frames", [])])

cmp = json.loads((val / "compare" / "compare.json").read_text(encoding="utf-8"))
matches = int((pt == nc).sum())
total = int(pt.size)

print("speaker_encoder_node =", raw.get("speaker_encoder_node"))
print("speaker_mel_frame_count =", raw.get("speaker_mel_frame_count"))
print("code_tokens =", matches, "/", total)
print("compare_pass =", cmp["pass"])
print("waveform =", cmp["waveform"])
print("ncnn_audio =", cmp["audio_sanity"]["ncnn"])

if raw.get("speaker_encoder_node") != "speaker_encoder_375":
    raise SystemExit("expected speaker_encoder_375")
if matches != total:
    raise SystemExit("code token parity failed")
if not cmp["pass"]:
    raise SystemExit("wav parity compare failed")
'@ | & $PY -
