from __future__ import annotations

import argparse
import itertools
import json
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

DEFAULT_NCNN_MODEL_DIR = "build/qwen3_tts_export"
LEGACY_NCNN_MODEL_DIRS = (
    DEFAULT_NCNN_MODEL_DIR,
    "build/qwen3_tts_export_ai_llm_v45_raw_general_full_tokenizer_encoder_native",
    "build/qwen3_tts_export_ai_llm_v38_raw_general",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _looks_like_qwen3_tts_model_dir(path: Path) -> bool:
    model_json = path / "model.json"
    if not model_json.exists():
        return False
    try:
        config = json.loads(model_json.read_text(encoding="utf-8-sig"))
    except Exception:
        return False
    return str(config.get("type") or config.get("model_type") or "") == "qwen3_tts"


def _discover_ncnn_model_dir(root: Path) -> Path:
    for rel in LEGACY_NCNN_MODEL_DIRS:
        candidate = (root / rel).resolve()
        if _looks_like_qwen3_tts_model_dir(candidate):
            return candidate

    build_dir = root / "build"
    candidates: List[Path] = []
    if build_dir.exists():
        for child in build_dir.iterdir():
            if child.is_dir() and _looks_like_qwen3_tts_model_dir(child):
                candidates.append(child.resolve())
    if candidates:
        candidates.sort(key=lambda path: (0 if path.name == "qwen3_tts_export" else 1, -path.stat().st_mtime, path.name))
        return candidates[0]
    return (root / DEFAULT_NCNN_MODEL_DIR).resolve()


def _resolve_ncnn_model_dir(root: Path, requested: str) -> Path:
    requested_path = (root / requested).resolve()
    if requested != DEFAULT_NCNN_MODEL_DIR or requested_path.exists():
        return requested_path
    return _discover_ncnn_model_dir(root)


def _default_cases() -> List[Dict[str, Any]]:
    return [
        {
            "name": "fixed_trace",
            "text": "The quick test sentence.",
            "ref_text": "Hello everyone, welcome to the voice clone test.",
            "ref_audio": "examples/qwen3_tts/ref.wav",
            "language": "Auto",
            "max_new_tokens": 8,
            "seed": 2026,
            "profile": "auto",
        }
    ]


def _parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower in {"1", "true", "yes", "y", "on"}:
            return True
        if lower in {"0", "false", "no", "n", "off"}:
            return False
    raise ValueError(f"invalid boolean: {value}")


def _parse_text(value: object, field: str, *, required: bool = True) -> str:
    if not isinstance(value, str):
        if required:
            raise TypeError(f"{field} must be a string")
        return str(value)
    value = value.strip()
    if required and not value:
        raise ValueError(f"{field} must not be empty")
    return value


def _parse_int(value: object, field: str, *, default: Optional[int] = None, minimum: Optional[int] = None) -> int:
    if value is None:
        if default is None:
            raise ValueError(f"{field} is required")
        return default
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError(f"{field} must be an int")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{field} must be an int: {value}") from exc
    if minimum is not None and result < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {result}")
    return result


def _normalize_expected(raw: object, idx: int) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    expected: Dict[str, Any] = {}
    if "pass" in raw:
        try:
            expected["pass"] = _parse_bool(raw.get("pass"))
        except Exception as exc:
            raise ValueError(f"case #{idx}: expected.pass must be boolean") from exc
    if "length_mismatch" in raw:
        try:
            expected["length_mismatch"] = _parse_bool(raw.get("length_mismatch"))
        except Exception as exc:
            raise ValueError(f"case # {idx}: expected.length_mismatch must be boolean") from exc
    if "sample_rate_match" in raw:
        try:
            expected["sample_rate_match"] = _parse_bool(raw.get("sample_rate_match"))
        except Exception as exc:
            raise ValueError(f"case #{idx}: expected.sample_rate_match must be boolean") from exc
    if "profile_supports" in raw:
        expected["profile_supports"] = bool(raw.get("profile_supports"))
    if "notes" in raw and raw.get("notes") is not None:
        expected["notes"] = _parse_text(raw.get("notes"), "expected.notes", required=True)
    return expected


def _normalize_audio_sanity(raw: object, idx: int) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, Any] = {}
    if "require" in raw:
        try:
            out["require"] = _parse_bool(raw.get("require"))
        except Exception as exc:
            raise ValueError(f"case #{idx}: audio_sanity.require must be boolean") from exc
    for key in ("min_peak", "min_rms", "active_threshold", "min_active_ratio", "min_duration"):
        if key in raw:
            try:
                out[key] = float(raw.get(key))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"case #{idx}: audio_sanity.{key} must be numeric") from exc
    if "target" in raw:
        target = _parse_text(raw.get("target"), "audio_sanity.target", required=True)
        if target not in {"both", "pytorch", "ncnn"}:
            raise ValueError(f"case #{idx}: audio_sanity.target must be both/pytorch/ncnn")
        out["target"] = target
    return out


def _normalize_full_decode_compare(raw: object, idx: int) -> Dict[str, Any]:
    if isinstance(raw, bool):
        return {"run": raw, "require": raw}
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, Any] = {}
    for key in ("run", "require", "expect_pass", "require_audible"):
        if key in raw:
            try:
                out[key] = _parse_bool(raw.get(key))
            except Exception as exc:
                raise ValueError(f"case #{idx}: full_decode_compare.{key} must be boolean") from exc
    for key in ("max_abs_thr", "mae_thr", "rmse_thr", "min_peak", "min_rms", "active_threshold", "min_active_ratio", "min_duration"):
        if key in raw:
            try:
                out[key] = float(raw.get(key))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"case #{idx}: full_decode_compare.{key} must be numeric") from exc
    if "length_policy" in raw:
        policy = _parse_text(raw.get("length_policy"), "full_decode_compare.length_policy", required=True)
        if policy not in {"trim", "pad", "forbid_mismatch"}:
            raise ValueError(f"case #{idx}: full_decode_compare.length_policy must be trim/pad/forbid_mismatch")
        out["length_policy"] = policy
    target_key = "audio_sanity_target" if "audio_sanity_target" in raw else "target" if "target" in raw else ""
    if target_key:
        target = _parse_text(raw.get(target_key), f"full_decode_compare.{target_key}", required=True)
        if target not in {"both", "pytorch", "ncnn"}:
            raise ValueError(f"case #{idx}: full_decode_compare.{target_key} must be both/pytorch/ncnn")
        out["audio_sanity_target"] = target
    return out


def _ensure_matrix_field(
    case: Dict[str, Any],
    key: str,
    caster,
    idx: int,
    *,
    required: bool = False,
    default: Optional[Any] = None,
    min_value: Optional[int] = None,
) -> List[Any]:
    raw = case.get(key, default)
    if raw is None:
        if not required and default is not None:
            return [default]
        if required:
            raise ValueError(f"case #{idx}: missing required field '{key}'")
        return []
    if isinstance(raw, (list, tuple)):
        values = list(raw)
    else:
        values = [raw]
    if not values and required:
        raise ValueError(f"case #{idx}: field '{key}' cannot be empty list")
    if not values:
        if default is not None:
            values = [default]
        else:
            return []
    out: List[Any] = []
    for pos, value in enumerate(values):
        if caster is str:
            out.append(_parse_text(value, f"{key}[{pos}]"))
        elif caster is int:
            out.append(_parse_int(value, f"{key}[{pos}]", minimum=min_value))
        else:
            out.append(value)
    return out


def _expand_case(case: Dict[str, Any], idx: int) -> List[Dict[str, Any]]:
    if not isinstance(case, dict):
        raise TypeError(f"case #{idx} is not an object")
    name = _parse_text(case.get("name"), "name", required=False) or f"case_{idx:03d}"

    raw_profiles = case.get("profiles")
    has_profiles = "profiles" in case
    if has_profiles and "profile" in case:
        raise ValueError(f"case #{idx}: cannot set both 'profile' and 'profiles'")
    if has_profiles:
        profile_values = _ensure_matrix_field(case, "profiles", str, idx, required=True, min_value=None)
    else:
        profile_values = _ensure_matrix_field(case, "profile", str, idx, required=False, default="auto")

    text_values = _ensure_matrix_field(case, "text", str, idx, required=True)
    max_new_values = _ensure_matrix_field(case, "max_new_tokens", int, idx, required=False, default=8, min_value=1)
    slice_values = _ensure_matrix_field(
        case,
        "ref_audio_slice_samples" if "ref_audio_slice_samples" in case else "ref_audio_max_samples",
        int,
        idx,
        required=False,
        default=0,
        min_value=0,
    )
    if "profiles" in case and not profile_values:
        profile_values = ["auto"]

    axis: Sequence[Sequence[Any]] = (profile_values, text_values, max_new_values, slice_values)
    combos = list(itertools.product(*axis))
    if not combos:
        combos = [("auto", text_values[0], max_new_values[0], slice_values[0])]

    expanded: List[Dict[str, Any]] = []
    for combo_idx, (profile, text, max_new_tokens, ref_audio_slice_samples) in enumerate(combos):
        item: Dict[str, Any] = dict(case)
        item["profile"] = profile
        item["text"] = text
        item["max_new_tokens"] = max_new_tokens
        if ref_audio_slice_samples:
            item["ref_audio_slice_samples"] = ref_audio_slice_samples
        else:
            item.pop("ref_audio_slice_samples", None)
            item.pop("ref_audio_max_samples", None)

        suffix = f"_{combo_idx:02d}" if len(combos) > 1 else ""
        item["name"] = f"{name}{suffix}"
        expanded.append(item)
    return expanded


def _load_cases(path: str) -> List[Dict[str, Any]]:
    if not path:
        raw_cases = _default_cases()
    else:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("cases", [])
        if not isinstance(data, list):
            raise ValueError("cases file must be a JSON list or an object with a cases list")
        raw_cases = data

    resolved: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_cases):
        if not isinstance(item, dict):
            raise ValueError(f"case #{idx} is not an object")
        for materialized in _expand_case(item, idx):
            resolved.append(_normalize_case(materialized))
    return resolved


def _normalize_case(case: Dict[str, Any]) -> Dict[str, Any]:
    normalized: Dict[str, Any] = {}
    normalized["name"] = _parse_text(case.get("name"), "name", required=False)
    normalized["text"] = _parse_text(case.get("text"), "text", required=True)
    normalized["ref_text"] = _parse_text(case.get("ref_text"), "ref_text", required=True)
    normalized["ref_audio"] = _parse_text(case.get("ref_audio"), "ref_audio", required=True)
    normalized["language"] = _parse_text(case.get("language", "Auto"), "language", required=False)
    normalized["max_new_tokens"] = _parse_int(case.get("max_new_tokens"), "max_new_tokens", default=8, minimum=1)
    normalized["seed"] = _parse_int(case.get("seed"), "seed", default=2026, minimum=0)
    normalized["profile"] = _parse_text(case.get("profile"), "profile", required=False) or "auto"

    if "profiles" in case:
        normalized["profiles"] = [_parse_text(p, "profiles", required=True) for p in case.get("profiles", [])]

    normalized["ref_audio_slice_samples"] = int(
        _parse_int(
            case.get("ref_audio_slice_samples", case.get("ref_audio_max_samples", 0)),
            "ref_audio_slice_samples",
            default=0,
            minimum=0,
        )
    )
    if "ref_samples" in case:
        normalized["ref_samples"] = _parse_int(case.get("ref_samples"), "ref_samples", minimum=1)

    expected = _normalize_expected(case.get("expected"), 0)
    normalized["expected"] = expected
    audio_sanity = _normalize_audio_sanity(case.get("audio_sanity"), 0)
    if audio_sanity:
        normalized["audio_sanity"] = audio_sanity
    full_decode_compare = _normalize_full_decode_compare(case.get("full_decode_compare"), 0)
    if full_decode_compare:
        normalized["full_decode_compare"] = full_decode_compare
    if "require_code_tokens" in case:
        normalized["require_code_tokens"] = _parse_bool(case.get("require_code_tokens"))

    shape = case.get("shape")
    if isinstance(shape, dict):
        normalized["shape"] = shape
    return normalized


def _run(cmd: List[str], cwd: Path, dry_run: bool) -> subprocess.CompletedProcess:
    print("+ " + " ".join(cmd))
    if dry_run:
        return subprocess.CompletedProcess(cmd, 0, "", "")
    completed = subprocess.run(
        cmd,
        cwd=str(cwd),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if completed.returncode != 0:
        print(completed.stdout)
    return completed


def _case_name(case: Dict[str, Any], idx: int) -> str:
    raw = str(case.get("name") or f"case_{idx:03d}")
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in raw).strip("_") or f"case_{idx:03d}"


def _read_compare(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"pass": False, "error": f"missing compare json: {path}"}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_full_decode_replay_json_from_report(report_json: Path, replay_json: Path) -> Dict[str, Any]:
    if not report_json.exists():
        raise FileNotFoundError(f"missing ncnn report json: {report_json}")
    report = json.loads(report_json.read_text(encoding="utf-8"))
    raw_frontend = report.get("raw_frontend")
    if not isinstance(raw_frontend, dict):
        raise ValueError(f"ncnn report has no raw_frontend block: {report_json}")
    ref_codes = raw_frontend.get("ref_codes")
    if not isinstance(ref_codes, list) or not ref_codes:
        raise ValueError(f"ncnn report has no ref_codes rows: {report_json}")

    codes: List[List[int]] = []
    quantizer_count = 0
    for row_idx, row in enumerate(ref_codes):
        if not isinstance(row, list) or not row:
            raise ValueError(f"ref_codes row {row_idx} is invalid in {report_json}")
        int_row = [int(v) for v in row]
        if quantizer_count == 0:
            quantizer_count = len(int_row)
        elif len(int_row) != quantizer_count:
            raise ValueError(f"ref_codes row {row_idx} width mismatch in {report_json}")
        codes.append(int_row)

    frames = report.get("frames", [])
    if not isinstance(frames, list):
        raise ValueError(f"frames is not a list in {report_json}")
    for frame_idx, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError(f"frame {frame_idx} is not an object in {report_json}")
        row = frame.get("codes")
        if not isinstance(row, list) or len(row) != quantizer_count:
            raise ValueError(f"frame {frame_idx} codes width mismatch in {report_json}")
        codes.append([int(v) for v in row])

    payload = {
        "format": "qwen3_tts_replay_codes_v1",
        "layout": "time_major",
        "frames": len(codes),
        "ref_frames": len(ref_codes),
        "generated_frames": len(frames),
        "num_quantizers": quantizer_count,
        "codes": codes,
    }
    replay_json.parent.mkdir(parents=True, exist_ok=True)
    replay_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def _full_decode_compare_cfg(case: Dict[str, Any]) -> Dict[str, Any]:
    cfg = case.get("full_decode_compare")
    if not isinstance(cfg, dict):
        return {}
    if not cfg.get("run", False):
        return {}
    return cfg


def _compare_code_tokens(pytorch_npz: Path, ncnn_report_json: Path) -> Dict[str, Any]:
    if not pytorch_npz.exists():
        return {"available": False, "error": f"missing PyTorch npz: {pytorch_npz}"}
    if not ncnn_report_json.exists():
        return {"available": False, "error": f"missing ncnn report json: {ncnn_report_json}"}
    try:
        import numpy as np  # type: ignore

        with np.load(str(pytorch_npz), allow_pickle=True) as data:
            if "talker_codes_0" in data.files:
                pytorch_codes = np.asarray(data["talker_codes_0"], dtype=np.int64)
            elif "talker_codes" in data.files:
                talker_codes = data["talker_codes"]
                if talker_codes.shape[0] < 1:
                    return {"available": False, "error": "PyTorch talker_codes is empty"}
                if talker_codes.dtype == object:
                    pytorch_codes = np.asarray(talker_codes.tolist()[0], dtype=np.int64)
                else:
                    numeric_codes = np.asarray(talker_codes, dtype=np.int64)
                    pytorch_codes = numeric_codes[0] if numeric_codes.ndim == 3 else numeric_codes
            else:
                return {"available": False, "error": "PyTorch npz has no talker_codes/talker_codes_0"}
            pytorch_ref_codes = np.asarray(data["ref_code"], dtype=np.int64) if "ref_code" in data.files else None
            pytorch_speaker = np.asarray(data["ref_spk_embedding"], dtype=np.float32).reshape(-1) if "ref_spk_embedding" in data.files else None
        report = json.loads(ncnn_report_json.read_text(encoding="utf-8"))
        frames = report.get("frames", [])
        ncnn_codes = np.asarray([frame.get("codes", []) for frame in frames], dtype=np.int64)
        if pytorch_codes.ndim != 2 or ncnn_codes.ndim != 2:
            return {
                "available": True,
                "pass": False,
                "error": f"unexpected code dims: pytorch={pytorch_codes.shape}, ncnn={ncnn_codes.shape}",
            }
        frame_count = min(int(pytorch_codes.shape[0]), int(ncnn_codes.shape[0]))
        quantizer_count = min(int(pytorch_codes.shape[1]), int(ncnn_codes.shape[1]))
        aligned_pytorch = pytorch_codes[:frame_count, :quantizer_count]
        aligned_ncnn = ncnn_codes[:frame_count, :quantizer_count]
        same = aligned_pytorch == aligned_ncnn
        mismatch = np.argwhere(~same)
        result: Dict[str, Any] = {
            "available": True,
            "pass": bool(
                pytorch_codes.shape == ncnn_codes.shape and int(same.sum()) == int(same.size)
            ),
            "pytorch_shape": [int(v) for v in pytorch_codes.shape],
            "ncnn_shape": [int(v) for v in ncnn_codes.shape],
            "aligned_frame_count": frame_count,
            "aligned_quantizer_count": quantizer_count,
            "token_matches": int(same.sum()),
            "token_checks": int(same.size),
            "frame_full_matches": int(same.all(axis=1).sum()) if frame_count else 0,
        }
        if mismatch.size:
            frame = int(mismatch[0][0])
            quantizer = int(mismatch[0][1])
            result["first_mismatch"] = {
                "frame": frame,
                "quantizer": quantizer,
                "pytorch": int(aligned_pytorch[frame, quantizer]),
                "ncnn": int(aligned_ncnn[frame, quantizer]),
                "pytorch_frame": [int(v) for v in aligned_pytorch[frame].tolist()],
                "ncnn_frame": [int(v) for v in aligned_ncnn[frame].tolist()],
            }
        raw_frontend = report.get("raw_frontend", {})
        if isinstance(raw_frontend, dict) and pytorch_ref_codes is not None and raw_frontend.get("ref_codes") is not None:
            ncnn_ref_codes = np.asarray(raw_frontend.get("ref_codes"), dtype=np.int64)
            if pytorch_ref_codes.ndim == 2 and ncnn_ref_codes.ndim == 2:
                ref_frame_count = min(int(pytorch_ref_codes.shape[0]), int(ncnn_ref_codes.shape[0]))
                ref_quantizer_count = min(int(pytorch_ref_codes.shape[1]), int(ncnn_ref_codes.shape[1]))
                ref_same = (
                    pytorch_ref_codes[:ref_frame_count, :ref_quantizer_count] ==
                    ncnn_ref_codes[:ref_frame_count, :ref_quantizer_count]
                )
                result["ref_codes"] = {
                    "available": True,
                    "pass": bool(
                        pytorch_ref_codes.shape == ncnn_ref_codes.shape and
                        int(ref_same.sum()) == int(ref_same.size)
                    ),
                    "pytorch_shape": [int(v) for v in pytorch_ref_codes.shape],
                    "ncnn_shape": [int(v) for v in ncnn_ref_codes.shape],
                    "token_matches": int(ref_same.sum()),
                    "token_checks": int(ref_same.size),
                }
                result["pass"] = bool(result["pass"] and result["ref_codes"]["pass"])
        if isinstance(raw_frontend, dict) and pytorch_speaker is not None and raw_frontend.get("speaker_embedding") is not None:
            ncnn_speaker = np.asarray(raw_frontend.get("speaker_embedding"), dtype=np.float32).reshape(-1)
            speaker_count = min(int(pytorch_speaker.shape[0]), int(ncnn_speaker.shape[0]))
            if speaker_count > 0:
                diff = np.abs(pytorch_speaker[:speaker_count] - ncnn_speaker[:speaker_count])
                result["speaker_embedding"] = {
                    "available": True,
                    "pass": bool(pytorch_speaker.shape == ncnn_speaker.shape and float(diff.max()) <= 5e-3),
                    "pytorch_shape": [int(v) for v in pytorch_speaker.shape],
                    "ncnn_shape": [int(v) for v in ncnn_speaker.shape],
                    "max_abs": float(diff.max()),
                    "mean_abs": float(diff.mean()),
                    "p95_abs": float(np.quantile(diff, 0.95)),
                    "threshold": 5e-3,
                }
                result["pass"] = bool(result["pass"] and result["speaker_embedding"]["pass"])
        return result
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def _wav_sample_count(path: Path) -> int:
    try:
        with wave.open(str(path), "rb") as wav:
            return int(wav.getnframes())
    except wave.Error:
        return _riff_wav_sample_count(path)


def _riff_wav_sample_count(path: Path) -> int:
    data = path.read_bytes()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"not a RIFF/WAVE file: {path}")
    offset = 12
    block_align = 0
    data_size = 0
    while offset + 8 <= len(data):
        chunk_id = data[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", data, offset + 4)[0]
        chunk_start = offset + 8
        chunk_end = min(chunk_start + chunk_size, len(data))
        if chunk_id == b"fmt " and chunk_size >= 16:
            block_align = struct.unpack_from("<H", data, chunk_start + 12)[0]
        elif chunk_id == b"data":
            data_size = chunk_size
        offset = chunk_end + (chunk_size & 1)
    if block_align <= 0 or data_size <= 0:
        raise ValueError(f"cannot infer wav sample count: {path}")
    return data_size // block_align


def _case_ref_samples(root: Path, case: Dict[str, Any], ref_audio: str) -> int:
    if "ref_samples" in case:
        return int(case["ref_samples"])
    path = Path(ref_audio)
    if not path.is_absolute():
        path = root / path
    if not path.exists():
        return 0
    return _wav_sample_count(path)


def _prepare_case_ref_audio(root: Path, case_dir: Path, case: Dict[str, Any], ref_audio: str, *, dry_run: bool) -> str:
    sample_count = int(case.get("ref_audio_slice_samples", 0) or case.get("ref_audio_max_samples", 0) or 0)
    if sample_count <= 0 or dry_run:
        return ref_audio

    try:
        import soundfile as sf  # type: ignore
    except Exception as exc:
        raise RuntimeError("soundfile is required for ref_audio_slice_samples cases") from exc

    src = Path(ref_audio)
    if not src.is_absolute():
        src = root / src
    if not src.exists():
        raise FileNotFoundError(f"reference audio not found for slicing: {src}")

    audio, sample_rate = sf.read(str(src), dtype="float32", always_2d=False)
    if hasattr(audio, "ndim") and audio.ndim > 1:
        audio = audio[:, 0]
    if len(audio) <= 0:
        raise ValueError(f"reference audio has no samples: {src}")
    clipped = audio[: min(sample_count, len(audio))]
    out = case_dir / "ref_audio.wav"
    sf.write(str(out), clipped, sample_rate, subtype="FLOAT")
    case["ref_samples"] = int(len(clipped))
    return str(out)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-input raw Qwen3-TTS PyTorch-vs-ncnn parity cases.")
    parser.add_argument("--cases", default="", help="JSON list of cases. Defaults to the fixed trace case.")
    parser.add_argument("--model-path", default="models/Qwen3-TTS-12Hz-0.6B-Base")
    parser.add_argument("--ncnn-model-dir", default=DEFAULT_NCNN_MODEL_DIR)
    parser.add_argument("--ncnn-exe", default="build_cmake/bin/qwen3_tts_ncnn.exe")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--out-dir", default="build/qwen3_tts_raw_parity_suite")
    parser.add_argument("--max-abs-thr", default="0.0005")
    parser.add_argument("--mae-thr", default="0.0005")
    parser.add_argument("--rmse-thr", default="0.0005")
    parser.add_argument("--reuse-pytorch", action="store_true", help="Reuse existing pytorch_trace.wav/json in each case dir.")
    parser.add_argument("--reuse-ncnn", action="store_true", help="Reuse existing ncnn.wav in each case dir.")
    parser.add_argument("--skip-profile-validate", action="store_true", help="Skip per-case package/profile validation.")
    parser.add_argument(
        "--validate-cases",
        action="store_true",
        help="Only validate case schema and matrix expansion; do not execute generation/comparison.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands only; still produce case-normalization summary.",
    )
    return parser.parse_args()


def _bool_to_cli(value: Optional[bool]) -> Optional[str]:
    if value is None:
        return None
    return "true" if value else "false"


def _collect_run_status(cmd: subprocess.CompletedProcess) -> Dict[str, Any]:
    return {
        "returncode": int(cmd.returncode),
        "command": cmd.args,
        "stdout": cmd.stdout,
    }


def _pytorch_outputs_ready(
    pytorch_wav: Path,
    pytorch_full_wav: Path,
    pytorch_npz: Path,
    *,
    needs_full_decode: bool,
) -> bool:
    required = [pytorch_wav, pytorch_npz]
    if needs_full_decode:
        required.append(pytorch_full_wav)
    return all(path.exists() and path.stat().st_size > 0 for path in required)


def _evaluate_case_pass(
    case: Dict[str, Any],
    compare_result: Optional[Dict[str, Any]],
    stage_errors: List[str],
    dry_run: bool,
) -> bool:
    if dry_run:
        return True
    audio_sanity = case.get("audio_sanity", {})
    if isinstance(audio_sanity, dict) and audio_sanity.get("require", False):
        if compare_result is None:
            return False
        if not bool(compare_result.get("audio_sanity", {}).get("pass", False)):
            return False
    full_decode_cfg = _full_decode_compare_cfg(case)
    if full_decode_cfg.get("require", False):
        if compare_result is None:
            return False
        if not bool(compare_result.get("full_decode", {}).get("pass", False)):
            return False
    if bool(case.get("require_code_tokens", False)):
        if compare_result is None:
            return False
        if not bool(compare_result.get("code_tokens", {}).get("pass", False)):
            return False
    expect_pass = case.get("expected", {}).get("pass", True)
    if stage_errors:
        return not bool(expect_pass)
    if compare_result is None:
        return False if expect_pass else True
    actual_pass = bool(compare_result.get("pass"))
    return actual_pass if bool(expect_pass) else not actual_pass


def main() -> int:
    args = parse_args()
    root = _repo_root()
    ncnn_model_dir = _resolve_ncnn_model_dir(root, args.ncnn_model_dir)
    ncnn_model_dir_arg = str(ncnn_model_dir)
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = _load_cases(args.cases)

    summary: Dict[str, Any] = {
        "cases": [],
        "pass": True,
        "ncnn_model_dir": ncnn_model_dir_arg,
    }

    if args.validate_cases:
        print(
            json.dumps(
                {
                    "status": "ok",
                    "case_count": len(cases),
                    "cases": [
                        {"name": c.get("name"), "text": c.get("text"), "max_new_tokens": c.get("max_new_tokens")} for c in cases
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    for idx, case in enumerate(cases):
        name = _case_name(case, idx)
        case_dir = out_dir / name
        case_dir.mkdir(parents=True, exist_ok=True)

        text = str(case["text"])
        ref_text = str(case["ref_text"])
        ref_audio = _prepare_case_ref_audio(
            root,
            case_dir,
            case,
            str(case["ref_audio"]),
            dry_run=args.dry_run,
        )
        language = str(case.get("language", "Auto"))
        max_new_tokens = int(case.get("max_new_tokens", 8))
        seed = int(case.get("seed", 2026))
        profile = str(case.get("profile", "auto"))
        expected = case.get("expected", {})
        full_decode_cfg = _full_decode_compare_cfg(case)

        pytorch_wav = case_dir / "pytorch_trace.wav"
        pytorch_full_wav = case_dir / "pytorch_full_decode.wav"
        pytorch_npz = case_dir / "pytorch_trace.npz"
        ncnn_wav = case_dir / "ncnn.wav"
        ncnn_report_json = case_dir / "ncnn_report.json"
        compare_dir = case_dir / "compare"
        compare_json = compare_dir / "compare.json"
        full_decode_replay_json = case_dir / "ncnn_full_decode_codes.json"
        ncnn_full_wav = case_dir / "ncnn_full_decode.wav"
        full_decode_compare_dir = case_dir / "full_decode_compare"
        full_decode_compare_json = full_decode_compare_dir / "compare.json"
        profile_validate_json = case_dir / "profile_validate.json"

        steps: Dict[str, Any] = {}
        stage_errors: List[str] = []
        skip_generation = False

        if not args.skip_profile_validate:
            ref_samples = _case_ref_samples(root, case, ref_audio)
            result = _run(
                [
                    args.python,
                    "tools/qwen3_tts/validate_profile_package.py",
                    "--model-dir",
                    ncnn_model_dir_arg,
                    "--ref-samples",
                    str(ref_samples),
                    "--max-new-tokens",
                    str(max_new_tokens),
                    "--json-out",
                    str(profile_validate_json),
                ],
                root,
                args.dry_run,
            )
            steps["profile_validate"] = _collect_run_status(result)
            if result.returncode != 0:
                stage_errors.append(f"profile validate failed for {name}")
                if expected.get("profile_supports") is False:
                    skip_generation = True

        if skip_generation:
            steps["pytorch_trace"] = {"skipped": "profile validation failed as expected"}
            steps["ncnn_trace"] = {"skipped": "profile validation failed as expected"}
        elif not args.reuse_pytorch or not _pytorch_outputs_ready(
            pytorch_wav,
            pytorch_full_wav,
            pytorch_npz,
            needs_full_decode=bool(full_decode_cfg),
        ):
            if args.reuse_pytorch:
                steps["pytorch_reuse"] = {
                    "reused": False,
                    "reason": "missing cached pytorch_trace.wav/pytorch_trace.npz or full-decode wav; regenerating",
                }
            result = _run(
                [
                    args.python,
                    "tests/parity/qwen3_tts_generation_trace.py",
                    "--model-path",
                    args.model_path,
                    "--text",
                    text,
                    "--ref-text",
                    ref_text,
                    "--ref-audio",
                    ref_audio,
                    "--language",
                    language,
                    "--max-new-tokens",
                    str(max_new_tokens),
                    "--seed",
                    str(seed),
                    "--torch-threads",
                    "1",
                    "--json-out",
                    str(case_dir / "pytorch_trace.json"),
                    "--wav-out",
                    str(pytorch_wav),
                    "--full-wav-out",
                    str(pytorch_full_wav),
                    "--npz-out",
                    str(pytorch_npz),
                ],
                root,
                args.dry_run,
            )
            steps["pytorch_trace"] = _collect_run_status(result)
            if result.returncode != 0:
                stage_errors.append(f"pytorch generation failed for {name}")
        else:
            steps["pytorch_trace"] = {"reused": True}

        if skip_generation:
            pass
        elif not args.reuse_ncnn:
            cmd = [
                str(root / args.ncnn_exe),
                "--model",
                ncnn_model_dir_arg,
                "--text",
                text,
                "--ref-text",
                ref_text,
                "--ref-audio",
                ref_audio,
                "--max-new-tokens",
                str(max_new_tokens),
                "--top-k",
                "1",
                "--top-p",
                "1",
                "--temperature",
                "1",
                "--output",
                str(ncnn_wav),
                "--report-json",
                str(ncnn_report_json),
            ]
            if profile:
                cmd[1:1] = ["--profile", profile]
            result = _run(cmd, root, args.dry_run)
            steps["ncnn_trace"] = _collect_run_status(result)
            if result.returncode != 0:
                stage_errors.append(f"ncnn generation failed for {name}")
        else:
            steps["ncnn_trace"] = {"reused": True}

        result = {"pass": None}
        if not args.dry_run:
            if not stage_errors:
                compare_cmd = [
                    args.python,
                    "tests/parity/qwen3_tts_compare.py",
                    "--pytorch-dir",
                    str(case_dir),
                    "--ncnn-dir",
                    str(case_dir),
                    "--pytorch-wav",
                    str(pytorch_wav),
                    "--ncnn-wav",
                    str(ncnn_wav),
                    "--out-dir",
                    str(compare_dir),
                    "--json-name",
                    "compare.json",
                    "--report-name",
                    "compare.md",
                    "--max-abs-thr",
                    args.max_abs_thr,
                    "--mae-thr",
                    args.mae_thr,
                    "--rmse-thr",
                    args.rmse_thr,
                ]
                expect_pass = _bool_to_cli(expected.get("pass"))
                if expect_pass is not None:
                    compare_cmd += ["--expect-pass", expect_pass]
                if "length_mismatch" in expected:
                    compare_cmd += ["--expect-length-mismatch", _bool_to_cli(expected.get("length_mismatch", False))]
                if "sample_rate_match" in expected:
                    compare_cmd += ["--expect-sample-rate-match", _bool_to_cli(expected.get("sample_rate_match", False))]
                audio_sanity = case.get("audio_sanity", {})
                if isinstance(audio_sanity, dict) and audio_sanity.get("require", False):
                    compare_cmd += [
                        "--require-audible",
                        "true",
                        "--min-peak",
                        str(audio_sanity.get("min_peak", 0.01)),
                        "--min-rms",
                        str(audio_sanity.get("min_rms", 0.001)),
                        "--active-threshold",
                        str(audio_sanity.get("active_threshold", 0.001)),
                        "--min-active-ratio",
                        str(audio_sanity.get("min_active_ratio", 0.01)),
                        "--min-duration",
                        str(audio_sanity.get("min_duration", 0.25)),
                        "--audio-sanity-target",
                        str(audio_sanity.get("target", "both")),
                    ]
                compare_cmd += ["--length-policy", str(case.get("length_policy", "trim"))]
                compare = _run(compare_cmd, root, args.dry_run)
                steps["compare"] = _collect_run_status(compare)
                if compare.returncode != 0:
                    result = {
                        "pass": False,
                        "error": f"compare command failed for {name}",
                        "stdout": compare.stdout,
                    }
                else:
                    result = _read_compare(compare_json)
                result["code_tokens"] = _compare_code_tokens(pytorch_npz, ncnn_report_json)
                if full_decode_cfg:
                    try:
                        payload = _write_full_decode_replay_json_from_report(
                            ncnn_report_json,
                            full_decode_replay_json,
                        )
                        steps["full_decode_replay_json"] = {
                            "returncode": 0,
                            "command": [
                                "internal",
                                "build_full_decode_replay_json",
                                str(ncnn_report_json),
                                str(full_decode_replay_json),
                            ],
                            "stdout": json.dumps(
                                {
                                    "frames": payload["frames"],
                                    "ref_frames": payload["ref_frames"],
                                    "generated_frames": payload["generated_frames"],
                                    "num_quantizers": payload["num_quantizers"],
                                },
                                ensure_ascii=False,
                            ),
                        }
                    except Exception as exc:
                        steps["full_decode_replay_json"] = {
                            "returncode": 1,
                            "command": [
                                "internal",
                                "build_full_decode_replay_json",
                                str(ncnn_report_json),
                                str(full_decode_replay_json),
                            ],
                            "stdout": str(exc),
                        }
                        result["full_decode"] = {
                            "pass": False,
                            "error": f"failed to build full decode replay json for {name}: {exc}",
                        }
                    else:
                        replay_cmd = [
                            str(root / args.ncnn_exe),
                            "--model",
                            ncnn_model_dir_arg,
                            "--replay-codes",
                            str(full_decode_replay_json),
                            "--no-trim-reference",
                            "--output",
                            str(ncnn_full_wav),
                        ]
                        if profile and profile != "auto":
                            replay_cmd[1:1] = ["--profile", profile]
                        replay = _run(replay_cmd, root, args.dry_run)
                        steps["full_decode_replay"] = _collect_run_status(replay)
                        if replay.returncode != 0:
                            result["full_decode"] = {
                                "pass": False,
                                "error": f"full decode replay command failed for {name}",
                                "stdout": replay.stdout,
                            }
                        else:
                            full_compare_cmd = [
                                args.python,
                                "tests/parity/qwen3_tts_compare.py",
                                "--pytorch-dir",
                                str(case_dir),
                                "--ncnn-dir",
                                str(case_dir),
                                "--pytorch-wav",
                                str(pytorch_full_wav),
                                "--ncnn-wav",
                                str(ncnn_full_wav),
                                "--out-dir",
                                str(full_decode_compare_dir),
                                "--json-name",
                                "compare.json",
                                "--report-name",
                                "compare.md",
                                "--max-abs-thr",
                                str(full_decode_cfg.get("max_abs_thr", args.max_abs_thr)),
                                "--mae-thr",
                                str(full_decode_cfg.get("mae_thr", args.mae_thr)),
                                "--rmse-thr",
                                str(full_decode_cfg.get("rmse_thr", args.rmse_thr)),
                                "--length-policy",
                                str(full_decode_cfg.get("length_policy", "trim")),
                            ]
                            expect_pass = full_decode_cfg.get("expect_pass")
                            if expect_pass is not None:
                                full_compare_cmd += ["--expect-pass", _bool_to_cli(expect_pass)]
                            require_audible = bool(
                                full_decode_cfg.get(
                                    "require_audible",
                                    case.get("audio_sanity", {}).get("require", False),
                                )
                            )
                            if require_audible:
                                audio_sanity = case.get("audio_sanity", {})
                                full_compare_cmd += [
                                    "--require-audible",
                                    "true",
                                    "--min-peak",
                                    str(full_decode_cfg.get("min_peak", audio_sanity.get("min_peak", 0.01))),
                                    "--min-rms",
                                    str(full_decode_cfg.get("min_rms", audio_sanity.get("min_rms", 0.001))),
                                    "--active-threshold",
                                    str(full_decode_cfg.get("active_threshold", audio_sanity.get("active_threshold", 0.001))),
                                    "--min-active-ratio",
                                    str(full_decode_cfg.get("min_active_ratio", audio_sanity.get("min_active_ratio", 0.01))),
                                    "--min-duration",
                                    str(full_decode_cfg.get("min_duration", audio_sanity.get("min_duration", 0.25))),
                                    "--audio-sanity-target",
                                    str(full_decode_cfg.get("audio_sanity_target", audio_sanity.get("target", "both"))),
                                ]
                            full_compare = _run(full_compare_cmd, root, args.dry_run)
                            steps["full_decode_compare"] = _collect_run_status(full_compare)
                            if full_compare.returncode != 0:
                                result["full_decode"] = {
                                    "pass": False,
                                    "error": f"full decode compare command failed for {name}",
                                    "stdout": full_compare.stdout,
                                }
                            else:
                                result["full_decode"] = _read_compare(full_decode_compare_json)
            else:
                result = {
                    "pass": False,
                    "error": "; ".join(stage_errors),
                    "stages": steps,
                }

        passed = _evaluate_case_pass(case, result, stage_errors, args.dry_run)

        summary["cases"].append(
            {
                "name": name,
                "pass": passed,
                "expected": expected,
                "profile": profile,
                "ref_audio": ref_audio,
                "case_dir": str(case_dir),
                "profile_validate_json": str(profile_validate_json) if not args.skip_profile_validate else "",
                "compare_json": str(compare_json),
                "ncnn_report_json": str(ncnn_report_json),
                "full_decode_compare_json": str(full_decode_compare_json) if full_decode_cfg else "",
                "steps": steps,
                "waveform": result.get("waveform", {}),
                "audio_sanity": result.get("audio_sanity", {}),
                "code_tokens": result.get("code_tokens", {}),
                "full_decode": result.get("full_decode", {}),
                "result": result,
            }
        )
        summary["pass"] = bool(summary["pass"] and passed)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok" if summary["pass"] else "failed", "summary": str(summary_path)}, indent=2))
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
