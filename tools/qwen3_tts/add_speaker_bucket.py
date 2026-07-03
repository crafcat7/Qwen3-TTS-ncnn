#!/usr/bin/env python3
# coding=utf-8
"""Add a fixed-frame speaker_encoder bucket to an exported Qwen3-TTS package."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _as_positive_int(value: Any) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError):
        return 0
    return result if result > 0 else 0


def _patch_runtime_obj(obj: Dict[str, Any], target_name: str, entry: Dict[str, str], frames: int) -> None:
    params = obj.setdefault("params", {})
    params[target_name] = dict(entry)

    modules = obj.setdefault("modules", [])
    modules = [
        module for module in modules
        if not (isinstance(module, dict) and module.get("name") == target_name)
    ]
    modules.append({"name": target_name, "status": "success", **entry})
    obj["modules"] = modules

    setting = obj.setdefault("setting", {})
    buckets = set()
    raw_buckets = setting.get("speaker_encoder_buckets")
    if isinstance(raw_buckets, list):
        for bucket in raw_buckets:
            bucket_int = _as_positive_int(bucket)
            if bucket_int:
                buckets.add(bucket_int)
    base_frames = _as_positive_int(setting.get("speaker_encoder_frames"))
    if base_frames:
        buckets.add(base_frames)
    buckets.add(frames)
    setting["speaker_encoder_buckets"] = sorted(buckets)


def add_speaker_bucket(model_dir: Path, bucket_dir: Path, frames: int, source_name: str) -> Dict[str, Any]:
    model_dir = model_dir.resolve()
    bucket_dir = bucket_dir.resolve()
    if frames <= 0:
        raise ValueError("--frames must be positive")
    if not model_dir.exists():
        raise FileNotFoundError(f"model dir not found: {model_dir}")
    if not bucket_dir.exists():
        raise FileNotFoundError(f"bucket dir not found: {bucket_dir}")

    target_name = f"speaker_encoder_{frames}"
    target_param = f"{target_name}.ncnn.param"
    target_bin = f"{target_name}.ncnn.bin"
    entry = {"param": target_param, "bin": target_bin}

    copied = []
    for ext, target in (("param", target_param), ("bin", target_bin)):
        src = bucket_dir / f"{source_name}.ncnn.{ext}"
        dst = model_dir / target
        if not src.exists():
            raise FileNotFoundError(f"bucket artifact not found: {src}")
        shutil.copy2(src, dst)
        copied.append(str(dst))

    model_json_path = model_dir / "model.json"
    if not model_json_path.exists():
        raise FileNotFoundError(f"model.json not found: {model_json_path}")
    model_json = _read_json(model_json_path)
    _patch_runtime_obj(model_json, target_name, entry, frames)
    for profile in model_json.get("profiles", []):
        if isinstance(profile, dict):
            _patch_runtime_obj(profile, target_name, entry, frames)
    _write_json(model_json_path, model_json)

    manifest_path = model_dir / "qwen3_tts_ncnn_manifest.json"
    manifest_updated = False
    if manifest_path.exists():
        manifest = _read_json(manifest_path)
        modules = manifest.setdefault("modules", [])
        modules = [
            module for module in modules
            if not (isinstance(module, dict) and module.get("name") == target_name)
        ]
        modules.append(
            {
                "name": target_name,
                "status": "success",
                "version": f"qwen3_tts_speaker{frames}_bucket",
                **entry,
                "inputs": [{"name": "mel", "shape": [1, frames, 128], "dtype": "fp32"}],
                "outputs": [{"name": "speaker_embedding", "shape": [1, 1024], "dtype": "fp32"}],
            }
        )
        manifest["modules"] = modules
        _write_json(manifest_path, manifest)
        manifest_updated = True

    return {
        "model_dir": str(model_dir),
        "bucket_dir": str(bucket_dir),
        "target": target_name,
        "frames": frames,
        "copied": copied,
        "model_json": str(model_json_path),
        "manifest_updated": manifest_updated,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="Exported Qwen3-TTS ncnn package to patch.")
    parser.add_argument("--bucket-dir", required=True, help="Directory containing speaker_encoder.ncnn.param/bin.")
    parser.add_argument("--frames", type=int, required=True, help="Speaker mel frame bucket, e.g. 375.")
    parser.add_argument("--source-name", default="speaker_encoder", help="Source module basename in --bucket-dir.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = add_speaker_bucket(
        model_dir=Path(args.model_dir),
        bucket_dir=Path(args.bucket_dir),
        frames=args.frames,
        source_name=args.source_name,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
