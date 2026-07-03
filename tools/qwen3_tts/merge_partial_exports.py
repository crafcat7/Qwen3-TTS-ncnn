from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _build_profile_coverage_entry(name: str, setting: Dict[str, Any], sample_rate: int) -> Dict[str, Any]:
    sample_count = max(0, _as_int(setting.get("tokenizer_encoder_sample_count", 0), 0))
    downsample = max(1, _as_int(setting.get("tokenizer_encoder_downsample", 1920), 1920))
    return {
        "name": name,
        "tokenizer_encoder_sample_count": sample_count,
        "tokenizer_encoder_downsample": downsample,
        "talker_window": max(0, _as_int(setting.get("talker_window", 0), 0)),
        "tokenizer_decoder_window": max(0, _as_int(setting.get("tokenizer_decoder_window", 0), 0)),
        "code_predictor_window": max(0, _as_int(setting.get("code_predictor_window", 0), 0)),
        "sample_rate": max(0, _as_int(setting.get("sample_rate", sample_rate), sample_rate)),
        "max_ref_seconds": sample_count / float(sample_rate) if sample_rate > 0 else 0.0,
    }


def _has_modules(params: Dict[str, Any], *names: str) -> bool:
    return all(name in params for name in names)


def _has_module_prefix(params: Dict[str, Any], prefix: str) -> bool:
    return any(str(name).startswith(prefix) for name in params)


def _infer_qwen3_tts_capabilities(
    params: Dict[str, Any],
    setting: Dict[str, Any],
    tokenizer_encoder_quantizer: bool = False,
    tokenizer_decoder_codebook_lookup: bool = False,
    talker_embeddings: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, str], Dict[str, str]]:
    profile_ready = {
        "speaker_encoder": "speaker_encoder" in params,
        "tokenizer_encoder_latent": "tokenizer_encoder_latent" in params,
        "tokenizer_encoder_quantizer": bool(tokenizer_encoder_quantizer),
        "talker_layers": _has_module_prefix(params, "talker_decoder_layer_"),
        "code_predictor_layers": _has_module_prefix(params, "talker_code_predictor_layer_"),
        "tokenizer_decoder_layers": _has_module_prefix(params, "tokenizer_decoder_layer_"),
        "tokenizer_decoder_vocoder_tail": "tokenizer_decoder_vocoder_tail" in params,
        "tokenizer_decoder_codebook_lookup": bool(tokenizer_decoder_codebook_lookup),
        "talker_embeddings": bool(talker_embeddings),
        "talker_text_projection": "talker_text_projection" in params,
        "talker_codec_head": "talker_codec_head" in params,
    }

    voice_clone_ready = all(profile_ready.values())
    full_tokenizer_encoder_ready = "tokenizer_encoder" in params and bool(_as_int(setting.get("tokenizer_encoder_sample_count", 0), 0))

    unsupported_reason: Dict[str, str] = {}
    capabilities: Dict[str, Any] = {}

    capabilities["voice_clone"] = {
        "status": "ready" if voice_clone_ready else "blocked",
        "reason": "raw deterministic voice-clone path requires split talker/code predictor/tokenizer-decoder + tokenizer_encoder_latent + RVQ.",
    }
    if not voice_clone_ready:
        unsupported_reason["voice_clone"] = (
            "missing one or more required exported modules for raw voice clone: "
            + ", ".join(sorted(name for name, ok in profile_ready.items() if not ok))
        )

    capabilities["custom_voice"] = {
        "status": "blocked",
        "reason": (
            "requires Qwen3-TTS CustomVoice source checkpoints plus speaker-id path + instruction-prompt export/runtime wiring."
        ),
    }
    unsupported_reason["custom_voice"] = capabilities["custom_voice"]["reason"]

    capabilities["voice_design"] = {
        "status": "blocked",
        "reason": (
            "requires Qwen3-TTS VoiceDesign source checkpoints plus style-instruction tokenization and export/runtime wiring."
        ),
    }
    unsupported_reason["voice_design"] = capabilities["voice_design"]["reason"]

    capabilities["streaming"] = {
        "status": "blocked",
        "reason": "runtime only supports fixed-window non-streaming generation in this checkpoint.",
    }
    unsupported_reason["streaming"] = capabilities["streaming"]["reason"]

    if full_tokenizer_encoder_ready:
        capabilities["full_tokenizer_encoder_graph"] = {
            "status": "ready",
            "reason": "full tokenizer_encoder ncnn graph is exported and available in this profile.",
        }
        unsupported_reason.pop("full_tokenizer_encoder_graph", None)
    else:
        capabilities["full_tokenizer_encoder_graph"] = {
            "status": "blocked",
            "reason": (
                "native runtime currently uses tokenizer_encoder_latent + C++ RVQ; "
                "full pnnx graph still has non-native ops (cdist/argmin)."
            ),
        }
        unsupported_reason["full_tokenizer_encoder_graph"] = capabilities["full_tokenizer_encoder_graph"]["reason"]

    native_frontend = {
        "tokenizer_encoder": "latent_plus_cpp_rvq" if _has_modules(params, "tokenizer_encoder_latent") else "missing",
        "tokenizer_decoder": "split_graph"
        if _has_modules(params, "tokenizer_decoder_front", "tokenizer_decoder_preconv", "tokenizer_decoder_input_proj", "tokenizer_decoder_output_proj")
        else "missing",
        "tokenizer_decoder_codebook_lookup": "available" if tokenizer_decoder_codebook_lookup else "missing",
        "talker": "split_graph"
        if (_has_module_prefix(params, "talker_decoder_layer_") and "talker_text_projection" in params)
        else "missing",
        "code_predictor": "split_graph" if _has_module_prefix(params, "talker_code_predictor_layer_") else "missing",
        "speaker_encoder": "available" if "speaker_encoder" in params else "missing",
    }

    return capabilities, unsupported_reason, native_frontend


def _infer_profile_coverage(model: Dict[str, Any]) -> Dict[str, Any]:
    profile_name = str(model.get("default_profile", ""))
    root_setting = model.get("setting", {})
    if not isinstance(root_setting, dict):
        root_setting = {}
    sample_rate = _as_int(root_setting.get("sample_rate", 24000), 24000)

    profiles = model.get("profiles", [])
    if not isinstance(profiles, list):
        profiles = []
    coverage_profiles = []
    seen = set()

    for profile in profiles:
        if not isinstance(profile, dict):
            continue
        merged = dict(root_setting)
        merged.update(profile.get("setting", {}))
        name = str(profile.get("name") or profile.get("id") or "")
        if not name:
            continue
        if name in seen:
            continue
        seen.add(name)
        coverage_profiles.append(_build_profile_coverage_entry(name, merged, sample_rate))

    if not coverage_profiles and profile_name:
        coverage_profiles.append(_build_profile_coverage_entry(profile_name, root_setting, sample_rate))

    return {
        "profiles": coverage_profiles,
        "default_profile": profile_name,
    }


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _module_names(prefixes: Iterable[str], names: Iterable[str]) -> List[str]:
    out = list(names)
    for prefix in prefixes:
        out.extend(f"{prefix}_{idx:02d}" for idx in range(128))
    return out


def _replace_module(modules: List[Dict[str, Any]], module: Dict[str, Any]) -> None:
    for idx, existing in enumerate(modules):
        if existing.get("name") == module.get("name"):
            modules[idx] = module
            return
    modules.append(module)


def _safe_relative_path(value: str, label: str) -> Path:
    path = Path(value)
    if path.is_absolute() or path.drive or any(part == ".." for part in path.parts):
        raise ValueError(f"{label} must be a safe relative path inside the model directory: {value}")
    return path


def _safe_join(root: Path, rel: Path, label: str) -> Path:
    root_abs = root.resolve()
    target = (root_abs / rel).resolve()
    try:
        target.relative_to(root_abs)
    except ValueError as exc:
        raise ValueError(f"{label} escapes model directory: {rel}") from exc
    return target


def _copy_module_files(src: Path, dst: Path, module: Dict[str, Any], profile_subdir: str = "") -> Dict[str, Any]:
    copied = copy.deepcopy(module)
    profile_prefix = _safe_relative_path(profile_subdir, "--profile-subdir") if profile_subdir else Path()
    for key in ("param", "bin"):
        value = module.get(key)
        if not value:
            continue
        rel_value = _safe_relative_path(str(value), f"module {module.get('name', '<unknown>')} {key}")
        src_file = _safe_join(src, rel_value, "source module path")
        if src_file.exists():
            dst_rel = profile_prefix / rel_value if profile_subdir else rel_value
            dst_file = _safe_join(dst, dst_rel, "destination module path")
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
            copied[key] = dst_rel.as_posix()
    return copied


def _infer_window(modules: List[Dict[str, Any]], names: Iterable[str]) -> int:
    wanted = set(names)
    candidates: List[int] = []
    for module in modules:
        name = str(module.get("name", ""))
        if name not in wanted:
            continue
        for item in module.get("inputs", []):
            if not isinstance(item, dict):
                continue
            input_name = str(item.get("name", ""))
            shape = item.get("shape")
            if not isinstance(shape, list):
                continue
            value = 0
            if input_name == "audio_codes" and len(shape) > 2:
                value = shape[2]
            elif input_name in {"hidden_states", "inputs_embeds", "text_hidden_states"} and len(shape) > 1:
                value = shape[1]
            elif input_name == "attention_mask" and len(shape) > 3:
                value = shape[2]
            elif name == "tokenizer_decoder_front" and len(shape) > 2:
                value = shape[2]
            elif len(shape) > 1:
                value = shape[1]
            if isinstance(value, int) and value > 1:
                candidates.append(int(value))
    return max(candidates) if candidates else 0


QWEN3_TTS_CAPABILITIES = (
    "voice_clone",
    "custom_voice",
    "voice_design",
    "streaming",
    "full_tokenizer_encoder_graph",
)


def _has_param_prefix(params: Dict[str, Any], prefix: str) -> bool:
    return any(str(name).startswith(prefix) for name in params)


def _profile_name(profile: Dict[str, Any], index: int) -> str:
    name = profile.get("name") or profile.get("id")
    return str(name) if name else f"profile_{index}"


def _profile_coverage_entry(profile: Dict[str, Any], index: int, root_setting: Dict[str, Any]) -> Dict[str, Any]:
    setting = copy.deepcopy(root_setting)
    for key in ("setting", "settings", "limits"):
        value = profile.get(key)
        if isinstance(value, dict):
            setting.update(value)
    sample_rate = int(setting.get("sample_rate", 24000) or 24000)
    sample_count = int(setting.get("tokenizer_encoder_sample_count", 0) or 0)
    return {
        "name": _profile_name(profile, index),
        "tokenizer_encoder_sample_count": sample_count,
        "tokenizer_encoder_downsample": int(setting.get("tokenizer_encoder_downsample", 1920) or 1920),
        "talker_window": int(setting.get("talker_window", 0) or 0),
        "tokenizer_decoder_window": int(setting.get("tokenizer_decoder_window", 0) or 0),
        "code_predictor_window": int(setting.get("code_predictor_window", 0) or 0),
        "sample_rate": sample_rate,
        "max_ref_seconds": float(sample_count) / float(sample_rate) if sample_rate > 0 else 0.0,
    }


def _stamp_capability_schema(model: Dict[str, Any]) -> None:
    params = model.get("params", {})
    if not isinstance(params, dict):
        params = {}
    profiles = model.get("profiles", [])
    if not isinstance(profiles, list):
        profiles = []
    profile_names = [_profile_name(profile, index) for index, profile in enumerate(profiles) if isinstance(profile, dict)]
    required_voice_clone = {
        "speaker_encoder": "speaker_encoder" in params,
        "tokenizer_encoder_latent": "tokenizer_encoder_latent" in params,
        "tokenizer_encoder_quantizer": isinstance(model.get("tokenizer_encoder_quantizer"), dict),
        "talker_embeddings": isinstance(model.get("talker_embeddings"), dict),
        "talker_layers": _has_param_prefix(params, "talker_decoder_layer_"),
        "code_predictor_layers": _has_param_prefix(params, "talker_code_predictor_layer_"),
        "tokenizer_decoder_layers": _has_param_prefix(params, "tokenizer_decoder_layer_"),
        "tokenizer_decoder_codebook_lookup": isinstance(model.get("tokenizer_decoder_codebook_lookup"), dict),
        "tokenizer_decoder_split": all(
            name in params
            for name in (
                "tokenizer_decoder_preconv",
                "tokenizer_decoder_input_proj",
                "tokenizer_decoder_final_norm",
                "tokenizer_decoder_output_proj",
                "tokenizer_decoder_vocoder_tail",
            )
        ),
        "talker_split": all(
            name in params
            for name in (
                "talker_final_norm",
                "talker_text_projection",
                "talker_codec_head",
            )
        ),
    }
    missing = sorted(name for name, ok in required_voice_clone.items() if not ok)
    ready = not missing
    native_frontend = "tokenizer_encoder_latent_plus_cpp_mimi_rvq"
    capabilities: Dict[str, Any] = {
        "voice_clone": {
            "status": "ready" if ready else "blocked",
            "reason": (
                "raw deterministic voice clone is supported for inputs fitting exported profiles"
                if ready
                else "missing runtime components: " + ", ".join(missing)
            ),
            "inputs": ["text", "ref_audio", "ref_text"],
            "native": ready,
            "native_frontend": native_frontend,
            "profiles": profile_names if ready else [],
        },
        "custom_voice": {
            "status": "blocked",
            "reason": "requires Qwen3-TTS CustomVoice source weights plus export/runtime support for speaker-id and instruct prompt generation",
            "inputs": ["text", "speaker_id", "voice_prompt"],
            "native": False,
            "native_frontend": native_frontend,
            "profiles": [],
        },
        "voice_design": {
            "status": "blocked",
            "reason": "requires Qwen3-TTS VoiceDesign source weights plus export/runtime support for natural-language style instructions",
            "inputs": ["text", "voice_prompt"],
            "native": False,
            "native_frontend": native_frontend,
            "profiles": [],
        },
        "streaming": {
            "status": "blocked",
            "reason": "true streaming generation is not implemented; current runtime uses fixed-window non-streaming greedy generation",
            "inputs": ["text", "ref_audio", "ref_text"],
            "native": False,
            "native_frontend": native_frontend,
            "profiles": [],
        },
        "full_tokenizer_encoder_graph": {
            "status": "blocked",
            "reason": "current native frontend uses tokenizer_encoder_latent plus C++ Mimi RVQ; full pnnx tokenizer encoder graph still needs non-native op removal",
            "inputs": ["ref_audio"],
            "native": False,
            "native_frontend": native_frontend,
            "profiles": [],
        },
    }
    model["capability_schema_version"] = "1.0"
    model["native_frontend"] = {
        "status": "ready" if ready else "partial",
        "path": native_frontend,
        "reason": "full tokenizer_encoder pnnx graph is bypassed by tokenizer_encoder_latent plus native C++ Mimi split-RVQ",
    }
    model["capabilities"] = capabilities
    model["unsupported_reason"] = {
        name: str(cap.get("reason", ""))
        for name, cap in capabilities.items()
        if cap.get("status") != "ready"
    }
    root_setting = model.get("setting", {})
    if not isinstance(root_setting, dict):
        root_setting = {}
    model["profile_coverage"] = {
        "default_profile": model.get("default_profile", ""),
        "profiles": [
            _profile_coverage_entry(profile, index, root_setting)
            for index, profile in enumerate(profiles)
            if isinstance(profile, dict)
        ],
    }
    ready_caps = [name for name, cap in capabilities.items() if cap.get("status") == "ready"]
    for profile in profiles:
        if isinstance(profile, dict):
            profile["capabilities"] = list(ready_caps)


def _refresh_profile(model: Dict[str, Any], profile_name: str, default_profile: str = "") -> None:
    setting = copy.deepcopy(model.get("setting", {}))
    params = copy.deepcopy(model.get("params", {}))
    modules = copy.deepcopy(model.get("modules", []))
    entry: Dict[str, Any] = {
        "name": profile_name,
        "setting": setting,
        "params": params,
        "modules": modules,
        "limits": {
            "tokenizer_encoder_sample_count": int(setting.get("tokenizer_encoder_sample_count", 0) or 0),
            "tokenizer_encoder_downsample": int(setting.get("tokenizer_encoder_downsample", 1920) or 1920),
            "talker_window": int(setting.get("talker_window", 0) or 0),
            "tokenizer_decoder_window": int(setting.get("tokenizer_decoder_window", 0) or 0),
            "code_predictor_window": int(setting.get("code_predictor_window", 0) or 0),
        },
    }
    profiles = model.get("profiles", [])
    if not isinstance(profiles, list):
        profiles = []
    profiles = [profile for profile in profiles if not isinstance(profile, dict) or profile.get("name") != profile_name]
    profiles.insert(0, entry)
    model["default_profile"] = default_profile or profile_name
    model["profiles"] = profiles


def merge_exports(
    base_dir: Path,
    overlay_dir: Path,
    out_dir: Path,
    overlay_names: List[str],
    version: str,
    profile_name: str,
    profile_subdir: str = "",
    default_profile: str = "",
) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(base_dir, out_dir)

    base_manifest = _load_json(out_dir / "qwen3_tts_ncnn_manifest.json")
    overlay_manifest = _load_json(overlay_dir / "qwen3_tts_ncnn_manifest.json")
    base_model = _load_json(out_dir / "model.json")
    overlay_model = _load_json(overlay_dir / "model.json")

    overlay_by_name = {module.get("name"): module for module in overlay_manifest.get("modules", [])}
    selected: List[Dict[str, Any]] = []
    for name in overlay_names:
        if name not in overlay_by_name:
            continue
        selected.append(_copy_module_files(overlay_dir, out_dir, overlay_by_name[name], profile_subdir))

    for module in selected:
        _replace_module(base_manifest.setdefault("modules", []), module)

    base_manifest["version"] = version
    base_model["version"] = version

    overlay_setting = overlay_model.get("setting", {})
    if isinstance(overlay_setting, dict):
        base_setting = base_model.setdefault("setting", {})
        selected_names = {str(module.get("name", "")) for module in selected}
        window_keys = []
        if any(name.startswith("tokenizer_decoder") for name in selected_names):
            window_keys.append("tokenizer_decoder_window")
        if any(name.startswith("talker_decoder_layer") or name in {"talker_final_norm", "talker_text_projection", "talker_codec_head", "talker_backbone"} for name in selected_names):
            window_keys.append("talker_window")
        if any(name.startswith("talker_code_predictor") for name in selected_names):
            window_keys.append("code_predictor_window")
        if any(name in {"tokenizer_encoder", "tokenizer_encoder_latent"} for name in selected_names):
            window_keys.append("tokenizer_encoder_sample_count")
        if "speaker_encoder" in selected_names:
            window_keys.append("speaker_encoder_frames")
        inferred = {
            "tokenizer_decoder_window": _infer_window(selected, [name for name in selected_names if name.startswith("tokenizer_decoder")]),
            "talker_window": _infer_window(
                selected,
                [
                    name
                    for name in selected_names
                    if name.startswith("talker_decoder_layer")
                    or name in {"talker_final_norm", "talker_text_projection", "talker_codec_head", "talker_backbone"}
                ],
            ),
            "code_predictor_window": _infer_window(selected, [name for name in selected_names if name.startswith("talker_code_predictor")]),
            "tokenizer_encoder_sample_count": _infer_window(
                selected,
                [name for name in selected_names if name in {"tokenizer_encoder", "tokenizer_encoder_latent"}],
            ),
            "speaker_encoder_frames": _infer_window(selected, ["speaker_encoder"] if "speaker_encoder" in selected_names else []),
        }
        for key in window_keys:
            value = inferred.get(key, 0)
            if value <= 0 and key in overlay_setting:
                value = int(overlay_setting[key])
            if value > 0:
                base_setting[key] = value

    base_params = base_model.setdefault("params", {})
    overlay_params = overlay_model.get("params", {})
    for module in selected:
        name = module.get("name")
        if module.get("param") and module.get("bin"):
            base_params[name] = {"param": module["param"], "bin": module["bin"]}
        elif name in overlay_params:
            base_params[name] = overlay_params[name]

    base_modules = base_model.setdefault("modules", [])
    base_modules_by_name = {module.get("name"): module for module in base_modules}
    for module in selected:
        name = module.get("name")
        runtime_entry = {
            "name": name,
            "status": module.get("status", "unknown"),
        }
        if module.get("param") and module.get("bin"):
            runtime_entry["param"] = module["param"]
            runtime_entry["bin"] = module["bin"]
        if module.get("error"):
            runtime_entry["error"] = module["error"]

        if name in base_modules_by_name:
            idx = next(i for i, existing in enumerate(base_modules) if existing.get("name") == name)
            base_modules[idx] = runtime_entry
        else:
            base_modules.append(runtime_entry)

    codebook_key = "tokenizer_decoder_codebook_lookup"
    if codebook_key in overlay_model and isinstance(overlay_model[codebook_key], dict):
        codebook_meta = dict(overlay_model[codebook_key])
        codebook_file = codebook_meta.get("file")
        if isinstance(codebook_file, str) and codebook_file:
            src_file = overlay_dir / codebook_file
            if src_file.exists():
                shutil.copy2(src_file, out_dir / codebook_file)
        meta_file = overlay_dir / "tokenizer_decoder_codebook_lookup.json"
        if meta_file.exists():
            shutil.copy2(meta_file, out_dir / meta_file.name)
        base_model[codebook_key] = codebook_meta

    encoder_quantizer_key = "tokenizer_encoder_quantizer"
    if encoder_quantizer_key in overlay_model and isinstance(overlay_model[encoder_quantizer_key], dict):
        encoder_quantizer_meta = dict(overlay_model[encoder_quantizer_key])
        quantizer_file = encoder_quantizer_meta.get("file")
        if isinstance(quantizer_file, str) and quantizer_file:
            src_file = overlay_dir / quantizer_file
            if src_file.exists():
                shutil.copy2(src_file, out_dir / quantizer_file)
        meta_file = overlay_dir / "tokenizer_encoder_quantizer.json"
        if meta_file.exists():
            shutil.copy2(meta_file, out_dir / meta_file.name)
        base_model[encoder_quantizer_key] = encoder_quantizer_meta

    embeddings_key = "talker_embeddings"
    if embeddings_key in overlay_model and isinstance(overlay_model[embeddings_key], dict):
        embeddings_meta = dict(overlay_model[embeddings_key])
        for section in ("codec", "text", "code_predictor"):
            section_meta = embeddings_meta.get(section)
            if not isinstance(section_meta, dict):
                continue
            table_file = section_meta.get("file")
            if isinstance(table_file, str) and table_file:
                src_file = overlay_dir / table_file
                if src_file.exists():
                    shutil.copy2(src_file, out_dir / table_file)
        meta_file = overlay_dir / "talker_embeddings.json"
        if meta_file.exists():
            shutil.copy2(meta_file, out_dir / meta_file.name)
        base_model[embeddings_key] = embeddings_meta

    final_setting = base_model.setdefault("setting", {})
    final_setting.setdefault("tokenizer_encoder_downsample", 1920)
    final_modules = base_manifest.get("modules", [])
    if isinstance(final_modules, list):
        inferred_tokenizer_encoder_samples = _infer_window(
            final_modules,
            ["tokenizer_encoder", "tokenizer_encoder_latent"],
        )
        inferred_speaker_frames = _infer_window(final_modules, ["speaker_encoder"])
        if inferred_tokenizer_encoder_samples > 0:
            final_setting.setdefault("tokenizer_encoder_sample_count", inferred_tokenizer_encoder_samples)
        if inferred_speaker_frames > 0:
            final_setting.setdefault("speaker_encoder_frames", inferred_speaker_frames)

    _refresh_profile(base_model, profile_name, default_profile)
    base_setting = base_model.get("setting", {})
    if not isinstance(base_setting, dict):
        base_setting = {}
        base_model["setting"] = base_setting
    has_encoder_quantizer = isinstance(base_model.get("tokenizer_encoder_quantizer"), dict) and isinstance(
        base_model.get("tokenizer_encoder_quantizer", {}).get("file"), str
    )
    has_tokenizer_decoder_codebook_lookup = isinstance(base_model.get("tokenizer_decoder_codebook_lookup"), dict) and isinstance(
        base_model.get("tokenizer_decoder_codebook_lookup", {}).get("file"), str
    )
    has_talker_embeddings = isinstance(base_model.get("talker_embeddings"), dict)
    capabilities, unsupported_reason, native_frontend = _infer_qwen3_tts_capabilities(
        params=base_model.get("params", {}),
        setting=base_setting,
        tokenizer_encoder_quantizer=has_encoder_quantizer,
        tokenizer_decoder_codebook_lookup=has_tokenizer_decoder_codebook_lookup,
        talker_embeddings=has_talker_embeddings,
    )
    base_model["capability_schema_version"] = "1.0"
    base_model["capabilities"] = capabilities
    base_model["unsupported_reason"] = unsupported_reason
    base_model["native_frontend"] = native_frontend
    base_model["profile_coverage"] = _infer_profile_coverage(base_model)

    _write_json(out_dir / "qwen3_tts_ncnn_manifest.json", base_manifest)
    _write_json(out_dir / "model.json", base_model)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge Qwen3-TTS partial export directories.")
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--overlay-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--version", default="qwen3_tts_stage1_v10")
    parser.add_argument("--profile-name", default="default")
    parser.add_argument(
        "--default-profile",
        default="",
        help="Optional default profile name to keep after merge. Defaults to --profile-name.",
    )
    parser.add_argument(
        "--profile-subdir",
        default="",
        help="Optional relative directory for copied overlay param/bin files, e.g. profiles/v39_long.",
    )
    parser.add_argument(
        "--overlay-name",
        action="append",
        default=[],
        help="Exact overlay module name to merge. Can be repeated.",
    )
    parser.add_argument(
        "--overlay-prefix",
        action="append",
        default=[],
        help="Overlay module prefix with 00..127 suffix to merge when present. Can be repeated.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    overlay_names = _module_names(args.overlay_prefix, args.overlay_name)
    merge_exports(
        Path(args.base_dir),
        Path(args.overlay_dir),
        Path(args.out_dir),
        overlay_names,
        args.version,
        args.profile_name,
        args.profile_subdir,
        args.default_profile,
    )
    print(f"merged: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
