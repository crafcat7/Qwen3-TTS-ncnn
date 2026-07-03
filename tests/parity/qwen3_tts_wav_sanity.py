#!/usr/bin/env python3
"""Check that generated wav files are non-silent enough for audio validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen3-TTS wav non-silence sanity checker.")
    parser.add_argument("--wav", action="append", required=True, help="Wav file to check. Can be repeated.")
    parser.add_argument("--json-out", default="", help="Optional JSON report path.")
    parser.add_argument("--min-peak", type=float, default=0.01)
    parser.add_argument("--min-rms", type=float, default=0.001)
    parser.add_argument("--active-threshold", type=float, default=0.001)
    parser.add_argument("--min-active-ratio", type=float, default=0.01)
    parser.add_argument("--min-duration", type=float, default=0.25)
    return parser.parse_args()


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    return arr.reshape(-1), int(sr)


def check_wav(path: Path, args: argparse.Namespace) -> Dict[str, Any]:
    wav, sr = read_wav(path)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(wav)))) if wav.size else 0.0
    active_ratio = float(np.mean(np.abs(wav) >= args.active_threshold)) if wav.size else 0.0
    duration = float(wav.shape[0] / sr) if sr > 0 else 0.0
    checks = {
        "exists": path.exists(),
        "peak": peak >= args.min_peak,
        "rms": rms >= args.min_rms,
        "active_ratio": active_ratio >= args.min_active_ratio,
        "duration": duration >= args.min_duration,
    }
    return {
        "path": str(path),
        "sample_rate": sr,
        "sample_count": int(wav.shape[0]),
        "duration": duration,
        "peak": peak,
        "rms": rms,
        "active_threshold": args.active_threshold,
        "active_ratio": active_ratio,
        "thresholds": {
            "min_peak": args.min_peak,
            "min_rms": args.min_rms,
            "min_active_ratio": args.min_active_ratio,
            "min_duration": args.min_duration,
        },
        "checks": checks,
        "pass": bool(all(checks.values())),
    }


def main() -> int:
    args = parse_args()
    results: List[Dict[str, Any]] = []
    for raw_path in args.wav:
        path = Path(raw_path)
        if not path.exists():
            result = {
                "path": str(path),
                "pass": False,
                "checks": {"exists": False},
                "error": "missing wav",
            }
        else:
            result = check_wav(path, args)
        results.append(result)

    report = {
        "pass": bool(all(item.get("pass", False) for item in results)),
        "results": results,
    }
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
