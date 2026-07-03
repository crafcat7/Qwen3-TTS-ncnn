#!/usr/bin/env python3
# coding=utf-8
from __future__ import annotations

"""Deterministic PyTorch voice-clone trace for Qwen3-TTS parity capture."""

import argparse
import json
import os
import random
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf
import torch


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _prepare_imports() -> None:
    """Make local qwen-tts package importable without installation."""
    root = _repo_root()
    qwen_src = root / "models" / "Qwen3-TTS"
    for path in (root, qwen_src):
        path_s = str(path)
        if path_s not in sys.path:
            sys.path.insert(0, path_s)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run deterministic PyTorch voice-clone trace for Qwen3-TTS.")
    parser.add_argument("--model-path", default="models/Qwen3-TTS-12Hz-0.6B-Base", help="Model directory or HF repo id.")
    parser.add_argument("--text", required=True, help="Target text to synthesize.")
    parser.add_argument("--ref-text", required=True, help="Reference text used for ICL mode.")
    parser.add_argument("--ref-audio", required=True, help="Reference audio path/URL/base64.")
    parser.add_argument("--language", default="Auto", help="Language to synthesize (default: Auto).")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Max new codec tokens to generate.")
    parser.add_argument("--seed", type=int, default=3407, help="Random seed.")
    parser.add_argument("--torch-threads", type=int, default=1, help="Torch CPU thread count.")
    parser.add_argument("--json-out", default="", help="Path to write trace json.")
    parser.add_argument("--npz-out", default="", help="Optional .npz with wave/ref_code/talker_codes.")
    parser.add_argument("--wav-out", default="", help="Optional output wav path.")
    parser.add_argument(
        "--full-wav-out",
        default="",
        help="Optional output wav path for the uncropped full decode (reference prefix + generated audio).",
    )
    return parser.parse_args()


def _configure_reproducibility(seed: int, threads: int) -> None:
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.set_num_threads(max(1, threads))
    torch.set_num_interop_threads(max(1, threads))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _warn_sox() -> None:
    if shutil.which("sox") is None:
        warnings.warn("sox was not found. Optional audio validation steps will be skipped.")


def _tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().to("cpu").numpy()


def _build_effective_config(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "model_path": args.model_path,
        "seed": args.seed,
        "torch_threads": args.torch_threads,
        "language": args.language,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "subtalker_dosample": False,
        "top_k": 1,
        "top_p": 1.0,
        "temperature": 1.0,
        "repetition_penalty": 1.0,
        "subtalker_top_k": 1,
        "subtalker_top_p": 1.0,
        "subtalker_temperature": 1.0,
        "eval": True,
        "dtype": "float32",
        "attn_implementation": "eager",
    }


def _build_reference_ids(tts: Any, ref_texts: List[Optional[str]]) -> List[Optional[torch.Tensor]]:
    ids: List[Optional[torch.Tensor]] = []
    for text in ref_texts:
        if text is None or text == "":
            ids.append(None)
        else:
            ids.append(tts._tokenize_texts([tts._build_ref_text(text)])[0])
    return ids


def _to_float_array(arr_like: Any) -> np.ndarray:
    if isinstance(arr_like, np.ndarray):
        arr = np.asarray(arr_like, dtype=np.float32)
    elif isinstance(arr_like, torch.Tensor):
        arr = _tensor_to_numpy(arr_like)
    else:
        arr = np.asarray(arr_like, dtype=np.float32)
    if arr.ndim > 1:
        return arr.astype(np.float32).reshape(-1)
    return arr.astype(np.float32)


def _first_shape(x: Any) -> Optional[List[int]]:
    if x is None:
        return None
    if isinstance(x, list):
        if len(x) == 0 or not isinstance(x[0], torch.Tensor):
            return None
        return list(x[0].shape)
    if isinstance(x, torch.Tensor):
        return list(x.shape)
    return None


def _to_wav_array_and_stats(wav: np.ndarray) -> Dict[str, Any]:
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    return {
        "shape": list(arr.shape),
        "min": float(arr.min()) if arr.size else 0.0,
        "max": float(arr.max()) if arr.size else 0.0,
        "mean": float(arr.mean()) if arr.size else 0.0,
    }


def run_trace(args: argparse.Namespace) -> Dict[str, Any]:
    _prepare_imports()
    _warn_sox()
    _configure_reproducibility(args.seed, args.torch_threads)

    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(
        args.model_path,
        device_map="cpu",
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model.model.eval()

    prompt_items = model.create_voice_clone_prompt(
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        x_vector_only_mode=False,
    )
    voice_clone_prompt = model._prompt_items_to_voice_clone_prompt(prompt_items)
    input_ids = model._tokenize_texts([model._build_assistant_text(args.text)])
    ref_ids = _build_reference_ids(model, [it.ref_text for it in prompt_items])

    gen_kwargs = {
        "do_sample": False,
        "top_k": 1,
        "top_p": 1.0,
        "temperature": 1.0,
        "repetition_penalty": 1.0,
        "subtalker_dosample": False,
        "subtalker_top_k": 1,
        "subtalker_top_p": 1.0,
        "subtalker_temperature": 1.0,
        "max_new_tokens": args.max_new_tokens,
    }

    with torch.inference_mode():
        talker_codes_list, _ = model.model.generate(
            input_ids=input_ids,
            ref_ids=ref_ids,
            voice_clone_prompt=voice_clone_prompt,
            languages=[args.language],
            non_streaming_mode=False,
            **gen_kwargs,
        )

        codes_for_decode = []
        for i, codes in enumerate(talker_codes_list):
            ref_code = prompt_items[i].ref_code
            if ref_code is not None:
                codes_for_decode.append(torch.cat([ref_code.to(codes.device), codes], dim=0))
            else:
                codes_for_decode.append(codes)

        wavs, sample_rate = model.model.speech_tokenizer.decode([{"audio_codes": c} for c in codes_for_decode])

    full_wavs = [_to_float_array(w) for w in wavs]
    for i in range(len(wavs)):
        ref_code = prompt_items[i].ref_code
        if ref_code is not None:
            ref_len = int(ref_code.shape[0])
            total_len = int(codes_for_decode[i].shape[0])
            cut = int(ref_len / max(total_len, 1) * len(wavs[i]))
            wavs[i] = _to_float_array(wavs[i][cut:])
        else:
            wavs[i] = _to_float_array(wavs[i])
    if len(wavs) == 0:
        raise RuntimeError("No waveform was generated.")

    wav = wavs[0]
    full_wav = full_wavs[0]

    effective_configs = _build_effective_config(args)
    wav_stats = _to_wav_array_and_stats(wav)
    full_wav_stats = _to_wav_array_and_stats(full_wav)
    out: Dict[str, Any] = {
        "status": "ok",
        "model_path": args.model_path,
        "sample_rate": int(sample_rate),
        "sample_rate_from_decoder": int(sample_rate),
        "text": args.text,
        "ref_text": args.ref_text,
        "language": args.language,
        "seed": args.seed,
        "torch_threads": args.torch_threads,
        "max_new_tokens": args.max_new_tokens,
        "effective_configs": effective_configs,
        "wav_shape": wav_stats["shape"],
        "wav_min": wav_stats["min"],
        "wav_max": wav_stats["max"],
        "wav_mean": wav_stats["mean"],
        "full_wav_shape": full_wav_stats["shape"],
        "full_wav_min": full_wav_stats["min"],
        "full_wav_max": full_wav_stats["max"],
        "full_wav_mean": full_wav_stats["mean"],
        "talker_code_count": len(talker_codes_list),
        "talker_code_shape": _first_shape(talker_codes_list),
        "ref_code_shape": _first_shape([it.ref_code for it in prompt_items]),
        "dependencies": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "librosa": getattr(__import__("librosa"), "__version__", "unknown"),
            "soundfile": sf.__version__,
            "qwen_tts": getattr(__import__("qwen_tts"), "__version__", "0"),
        },
    }

    if args.wav_out:
        wav_out = Path(args.wav_out)
        wav_out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wav_out), wav, sample_rate, subtype="FLOAT")
        out["wav_out"] = str(wav_out)
        out["outputs"] = out.get("outputs", {})
        out["outputs"]["wav"] = str(wav_out)

    if args.full_wav_out:
        full_wav_out = Path(args.full_wav_out)
        full_wav_out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(full_wav_out), full_wav, sample_rate, subtype="FLOAT")
        out["full_wav_out"] = str(full_wav_out)
        out["outputs"] = out.get("outputs", {})
        out["outputs"]["full_wav"] = str(full_wav_out)

    if args.npz_out:
        npz_out = Path(args.npz_out)
        npz_out.parent.mkdir(parents=True, exist_ok=True)
        npz_payload: Dict[str, Any] = {"wav": wav, "full_wav": full_wav}
        if prompt_items and prompt_items[0].ref_code is not None:
            npz_payload["ref_code"] = _tensor_to_numpy(prompt_items[0].ref_code).astype(np.int64)
        if prompt_items and getattr(prompt_items[0], "ref_spk_embedding", None) is not None:
            npz_payload["ref_spk_embedding"] = _tensor_to_numpy(prompt_items[0].ref_spk_embedding).astype(np.float32)
        if talker_codes_list:
            try:
                npz_payload["talker_codes"] = np.array([_tensor_to_numpy(c) for c in talker_codes_list], dtype=object)
            except Exception:
                npz_payload["talker_codes"] = np.array([_tensor_to_numpy(c) for c in talker_codes_list], dtype=object)
        np.savez_compressed(npz_out, **npz_payload)
        out["npz_out"] = str(npz_out)
        out["outputs"] = out.get("outputs", {})
        out["outputs"]["npz"] = str(npz_out)

    return out


def main() -> int:
    args = _parse_args()
    try:
        result = run_trace(args)
        if args.json_out:
            json_out = Path(args.json_out)
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except Exception as err:  # pragma: no cover - CLI diagnostics.
        payload = {
            "status": "failed",
            "error": str(err),
            "error_type": type(err).__name__,
        }
        if args.json_out:
            json_out = Path(args.json_out)
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
