from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

UNSUPPORTED_OP_PREFIXES = ("pnnx.", "aten::", "torch.")
UNSUPPORTED_OP_NAMES = {"Tensor", "prim::PythonOp"}
QWEN3_TTS_CAPABILITIES = (
    "voice_clone",
    "custom_voice",
    "voice_design",
    "streaming",
    "full_tokenizer_encoder_graph",
)
VALID_CAPABILITY_STATUSES = {"ready", "supported", "experimental", "blocked", "missing_modules", "not_implemented", "unsupported", "pending", "unknown"}
NATIVE_FRONTEND_KEYS = (
    "tokenizer_encoder",
    "tokenizer_decoder",
    "tokenizer_decoder_codebook_lookup",
    "talker",
    "code_predictor",
    "speaker_encoder",
)


def _as_str(value: Any, default: str = "") -> str:
    if isinstance(value, str):
        return value
    return default


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _as_int(obj: Dict[str, Any], key: str, default: int = 0) -> int:
    try:
        value = obj.get(key, default)
        return int(value)
    except (TypeError, ValueError):
        return default


def _profile_name(profile: Dict[str, Any], index: int) -> str:
    name = profile.get("name") or profile.get("id")
    return str(name) if name else f"profile_{index}"


def _safe_relative_path(root: Path, value: str) -> Tuple[bool, str]:
    try:
        rel = Path(value)
        if rel.is_absolute() or rel.drive or any(part == ".." for part in rel.parts):
            return False, "path is absolute, drive-qualified, or contains '..'"
        root_abs = root.resolve()
        target = (root_abs / rel).resolve()
        target.relative_to(root_abs)
        return True, ""
    except Exception as exc:
        return False, str(exc)


def _merged_setting(root_setting: Dict[str, Any], profile: Dict[str, Any]) -> Dict[str, Any]:
    setting = dict(root_setting)
    for key in ("setting", "settings", "limits"):
        value = profile.get(key)
        if isinstance(value, dict):
            setting.update(value)
    return setting


def _scan_param_file(path: Path) -> List[Dict[str, Any]]:
    unsupported: List[Dict[str, Any]] = []
    if not path.exists() or path.suffix != ".param":
        return unsupported
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return [{"file": str(path), "line": 0, "op": "<read-error>", "reason": str(exc)}]
    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("7767517"):
            continue
        parts = stripped.split()
        if not parts:
            continue
        op = parts[0]
        if op in UNSUPPORTED_OP_NAMES or any(op.startswith(prefix) for prefix in UNSUPPORTED_OP_PREFIXES):
            unsupported.append({"file": str(path), "line": line_no, "op": op})
    return unsupported


def _validate_capability_schema(
    config: Dict[str, Any],
    profile_names: List[str],
    result: Dict[str, Any],
) -> None:
    schema_version = str(config.get("capability_schema_version") or "")
    if not schema_version:
        result["errors"].append("model.json missing capability_schema_version")
    result["capability_schema_version"] = schema_version

    capabilities = config.get("capabilities")
    if not isinstance(capabilities, dict):
        result["errors"].append("model.json missing capabilities object")
        return

    unsupported_reason = config.get("unsupported_reason", {})
    if not isinstance(unsupported_reason, dict):
        result["errors"].append("unsupported_reason must be an object")
        unsupported_reason = {}

    native_frontend = config.get("native_frontend")
    if isinstance(native_frontend, str):
        if not native_frontend.strip():
            result["errors"].append("native_frontend string is empty")
    elif isinstance(native_frontend, dict):
        path = native_frontend.get("path") or native_frontend.get("name")
        if isinstance(path, str) and path.strip():
            pass
        else:
            for key in NATIVE_FRONTEND_KEYS:
                value = native_frontend.get(key)
                if not isinstance(value, str) or not value.strip():
                    result["errors"].append(f"native_frontend.{key} missing/empty")
    else:
        result["errors"].append("native_frontend must be an object or string")

    for key in QWEN3_TTS_CAPABILITIES:
        if key not in capabilities:
            result["errors"].append(f"capabilities missing key '{key}'")
            continue
        cap = capabilities[key]
        if not isinstance(cap, dict):
            result["errors"].append(f"capabilities['{key}'] must be an object")
            continue
        status = _as_str(cap.get("status"), "")
        if status not in VALID_CAPABILITY_STATUSES:
            result["errors"].append(
                f"capabilities['{key}'].status invalid: '{status}'"
            )
        if status in {"blocked", "missing_modules", "not_implemented", "unsupported", "pending", "unknown"}:
            reason = _as_str(cap.get("reason"), "")
            if not reason and _as_str(unsupported_reason.get(key), "") == "":
                result["errors"].append(
                    f"capabilities['{key}'] blocked/pending but has no reason and unsupported_reason['{key}']"
                )
        if status in {"ready", "supported", "experimental"}:
            cap_profiles = cap.get("profiles")
            if not isinstance(cap_profiles, list) or not cap_profiles:
                result["errors"].append(f"capabilities['{key}'] ready but has no profiles[]")
            else:
                unknown_profiles = [str(name) for name in cap_profiles if str(name) not in profile_names]
                if unknown_profiles:
                    result["errors"].append(
                        f"capabilities['{key}'] references unknown profiles: " + ", ".join(unknown_profiles)
                    )

    profile_coverage = config.get("profile_coverage")
    if not isinstance(profile_coverage, dict):
        result["errors"].append("profile_coverage must be an object")
        return
    coverage_profiles = profile_coverage.get("profiles")
    if not isinstance(coverage_profiles, list):
        result["errors"].append("profile_coverage.profiles must be an array")
        return
    coverage_default = str(profile_coverage.get("default_profile", ""))
    if coverage_default and coverage_default not in profile_names:
        result["warnings"].append(f"profile_coverage.default_profile '{coverage_default}' is not in profiles[]")
    if not coverage_profiles:
        result["warnings"].append("profile_coverage.profiles is empty")
        return

    covered_names = set()
    for index, entry in enumerate(coverage_profiles):
        if not isinstance(entry, dict):
            result["errors"].append(f"profile_coverage.profiles[{index}] must be an object")
            continue
        name = _as_str(entry.get("name"), "")
        if not name:
            result["errors"].append(f"profile_coverage.profiles[{index}] missing name")
            continue
        covered_names.add(name)
        if name not in profile_names:
            result["warnings"].append(f"profile_coverage contains name '{name}' not present in runtime profiles")
    for key in ("sample_rate", "tokenizer_encoder_sample_count", "tokenizer_encoder_downsample", "talker_window", "tokenizer_decoder_window", "code_predictor_window"):
        value = entry.get(key)
        if not isinstance(value, (int, float)) or value < 0:
            result["warnings"].append(f"profile_coverage '{name}' has non-numeric/negative {key}: {value}")
    missing_coverage = [name for name in profile_names if name not in covered_names]
    if missing_coverage:
        result["warnings"].append("profile_coverage missing entries for: " + ", ".join(missing_coverage))


def _select_profile(
    profiles: List[Dict[str, Any]],
    root_setting: Dict[str, Any],
    ref_samples: int,
    max_new_tokens: int,
    default_profile: str = "",
) -> Dict[str, Any]:
    requested_frames = max(1, int(max_new_tokens) - 1)
    best_supporting: Dict[str, Any] | None = None
    best_runnable: Dict[str, Any] | None = None

    for index, profile in enumerate(profiles):
        setting = _merged_setting(root_setting, profile)
        downsample = max(1, _as_int(setting, "tokenizer_encoder_downsample", 1920))
        ref_frames = max(1, (ref_samples + downsample - 1) // downsample)
        sample_bucket = _as_int(setting, "tokenizer_encoder_sample_count", 0)
        talker_window = _as_int(setting, "talker_window", 0)
        decoder_window = _as_int(setting, "tokenizer_decoder_window", 0)
        prompt_len = ref_frames + 3 + 6
        room = min(talker_window - prompt_len, decoder_window - ref_frames)
        sample_fits = sample_bucket <= 0 or ref_samples <= sample_bucket
        runnable = sample_fits and room > 0
        supports = runnable and room >= requested_frames
        candidate = {
            "name": _profile_name(profile, index),
            "tokenizer_encoder_sample_count": sample_bucket,
            "tokenizer_encoder_downsample": downsample,
            "talker_window": talker_window,
            "tokenizer_decoder_window": decoder_window,
            "ref_frames": ref_frames,
            "generation_room": room,
            "sample_fits": sample_fits,
            "runnable": runnable,
            "supports_requested": supports,
        }
        if supports and (
            best_supporting is None
            or sample_bucket < best_supporting["tokenizer_encoder_sample_count"]
            or (
                sample_bucket == best_supporting["tokenizer_encoder_sample_count"]
                and room < best_supporting["generation_room"]
            )
            or (
                sample_bucket == best_supporting["tokenizer_encoder_sample_count"]
                and room == best_supporting["generation_room"]
                and candidate["name"] == default_profile
                and best_supporting["name"] != default_profile
            )
        ):
            best_supporting = candidate
        if runnable and (
            best_runnable is None
            or room > best_runnable["generation_room"]
            or (
                room == best_runnable["generation_room"]
                and sample_bucket > best_runnable["tokenizer_encoder_sample_count"]
            )
            or (
                room == best_runnable["generation_room"]
                and sample_bucket == best_runnable["tokenizer_encoder_sample_count"]
                and candidate["name"] == default_profile
                and best_runnable["name"] != default_profile
            )
        ):
            best_runnable = candidate

    if best_supporting is not None:
        best_supporting["reason"] = "smallest profile supports requested input"
        return best_supporting
    if best_runnable is not None:
        best_runnable["reason"] = "largest runnable profile; generation would be capped"
        return best_runnable
    return {"name": "", "reason": "no runnable profile"}




def validate(model_dir: Path, ref_samples: int, max_new_tokens: int) -> Tuple[Dict[str, Any], bool]:
    model_json = model_dir / "model.json"
    result: Dict[str, Any] = {
        "model_dir": str(model_dir),
        "model_json": str(model_json),
        "profiles": [],
        "errors": [],
        "warnings": [],
    }
    if not model_json.exists():
        result["errors"].append(f"missing model.json: {model_json}")
        return result, False

    config = _load_json(model_json)
    root_setting = config.get("setting", {})
    if not isinstance(root_setting, dict):
        root_setting = {}
    profiles = config.get("profiles", [])
    if not isinstance(profiles, list) or not profiles:
        result["errors"].append("model.json has no non-empty profiles[]")
        return result, False

    names = [_profile_name(profile, index) for index, profile in enumerate(profiles) if isinstance(profile, dict)]
    default_profile = str(config.get("default_profile") or "")
    result["default_profile"] = default_profile
    result["profile_count"] = len(names)
    duplicate_names = sorted({name for name in names if names.count(name) > 1})
    if duplicate_names:
        result["errors"].append(f"duplicate profile names: {', '.join(duplicate_names)}")
    if default_profile and default_profile not in names:
        result["errors"].append(f"default_profile '{default_profile}' is not present in profiles[]")
    if not default_profile:
        result["warnings"].append("model.json has no default_profile")
    _validate_capability_schema(config, names, result)

    for index, profile in enumerate(profiles):
        if not isinstance(profile, dict):
            result["errors"].append(f"profile #{index} is not an object")
            continue
        name = _profile_name(profile, index)
        setting = _merged_setting(root_setting, profile)
        params = profile.get("params")
        if not isinstance(params, dict):
            params = config.get("params", {})
        if not isinstance(params, dict):
            params = {}

        profile_report: Dict[str, Any] = {
            "name": name,
            "limits": {
                "tokenizer_encoder_sample_count": _as_int(setting, "tokenizer_encoder_sample_count", 0),
                "tokenizer_encoder_downsample": _as_int(setting, "tokenizer_encoder_downsample", 1920),
                "talker_window": _as_int(setting, "talker_window", 0),
                "tokenizer_decoder_window": _as_int(setting, "tokenizer_decoder_window", 0),
                "code_predictor_window": _as_int(setting, "code_predictor_window", 0),
            },
            "missing_files": [],
            "unsafe_files": [],
            "unsupported_ops": [],
            "module_count": len(params),
        }
        for key, value in params.items():
            if not isinstance(value, dict):
                continue
            for file_key in ("param", "bin"):
                rel = value.get(file_key)
                if not isinstance(rel, str) or not rel:
                    continue
                safe, reason = _safe_relative_path(model_dir, rel)
                if not safe:
                    profile_report["unsafe_files"].append({"module": key, file_key: rel, "reason": reason})
                    continue
                path = model_dir / rel
                if not path.exists():
                    profile_report["missing_files"].append({"module": key, file_key: rel})
                elif file_key == "param":
                    for op in _scan_param_file(path):
                        op["module"] = key
                        profile_report["unsupported_ops"].append(op)
        for limit_key in ("tokenizer_encoder_sample_count", "talker_window", "tokenizer_decoder_window", "code_predictor_window"):
            if profile_report["limits"][limit_key] <= 0:
                result["warnings"].append(f"profile '{name}' has non-positive {limit_key}")
        if profile_report["missing_files"]:
            result["errors"].append(f"profile '{name}' has missing param/bin files")
        if profile_report["unsafe_files"]:
            result["errors"].append(f"profile '{name}' has unsafe param/bin paths")
        if profile_report["unsupported_ops"]:
            result["errors"].append(f"profile '{name}' has unsupported/non-native ncnn ops")
        result["profiles"].append(profile_report)

    if ref_samples > 0:
        result["auto_selection"] = _select_profile(profiles, root_setting, ref_samples, max_new_tokens, default_profile)
        if not result["auto_selection"].get("name"):
            result["errors"].append(
                f"no runnable profile for ref_samples={ref_samples}, max_new_tokens={max_new_tokens}"
            )

    return result, not result["errors"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a Qwen3-TTS ncnn multi-profile package.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--ref-samples", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--json-out", default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report, ok = validate(Path(args.model_dir), args.ref_samples, args.max_new_tokens)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json_out:
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
