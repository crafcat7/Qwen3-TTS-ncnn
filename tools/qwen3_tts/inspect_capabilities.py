from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

QWEN3_TTS_CAPABILITIES = (
    "voice_clone",
    "custom_voice",
    "voice_design",
    "streaming",
    "full_tokenizer_encoder_graph",
)


EXPECTED_MODELS = {
    "base_0_6b": {
        "path": "models/Qwen3-TTS-12Hz-0.6B-Base",
        "mode": "voice_clone",
    },
    "base_1_7b": {
        "path": "models/Qwen3-TTS-12Hz-1.7B-Base",
        "mode": "voice_clone",
    },
    "custom_voice_1_7b": {
        "path": "models/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "mode": "custom_voice",
    },
    "voice_design_1_7b": {
        "path": "models/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "mode": "voice_design",
    },
}
QWEN3_TTS_CAPABILITIES = (
    "voice_clone",
    "custom_voice",
    "voice_design",
    "streaming",
    "full_tokenizer_encoder_graph",
)
NATIVE_FRONTEND = "tokenizer_encoder_latent_plus_cpp_mimi_rvq"
DEFAULT_NCNN_MODEL_DIR = "build/qwen3_tts_export"
LEGACY_NCNN_MODEL_DIRS = (
    DEFAULT_NCNN_MODEL_DIR,
    "build/qwen3_tts_export_ai_llm_v45_raw_general_full_tokenizer_encoder_native",
    "build/qwen3_tts_export_ai_llm_v38_raw_general",
)


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _looks_like_qwen3_tts_model_dir(path: Path) -> bool:
    config = _load_json(path / "model.json")
    if not config:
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


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _infer_capabilities_from_config(config: Dict[str, Any]) -> Dict[str, Any]:
    params = config.get("params", {})
    if not isinstance(params, dict):
        params = {}
    setting = config.get("setting", {})
    if not isinstance(setting, dict):
        setting = {}

    encoder_quantizer = bool(isinstance(config.get("tokenizer_encoder_quantizer"), dict))
    codebook_lookup = bool(isinstance(config.get("tokenizer_decoder_codebook_lookup"), dict))
    talker_embeddings = bool(isinstance(config.get("talker_embeddings"), dict))

    required_for_voice_clone = {
        "speaker_encoder": "speaker_encoder" in params,
        "tokenizer_encoder_latent": "tokenizer_encoder_latent" in params,
        "tokenizer_encoder_quantizer": encoder_quantizer,
        "talker_layers": any(str(name).startswith("talker_decoder_layer_") for name in params),
        "code_predictor_layers": any(str(name).startswith("talker_code_predictor_layer_") for name in params),
        "tokenizer_decoder_layers": any(str(name).startswith("tokenizer_decoder_layer_") for name in params),
        "tokenizer_decoder_vocoder_tail": "tokenizer_decoder_vocoder_tail" in params,
        "tokenizer_decoder_codebook_lookup": codebook_lookup,
        "talker_embeddings": talker_embeddings,
        "talker_text_projection": "talker_text_projection" in params,
        "talker_codec_head": "talker_codec_head" in params,
    }
    voice_clone_ready = all(required_for_voice_clone.values())
    full_encoder_ready = "tokenizer_encoder" in params and _as_int(setting.get("tokenizer_encoder_sample_count"), 0) > 0

    capabilities = {
        "voice_clone": {
            "status": "ready" if voice_clone_ready else "blocked",
            "reason": (
                "raw deterministic voice-clone path requires split talker/code predictor/tokenizer-decoder + tokenizer_encoder_latent + RVQ."
            ),
        },
        "custom_voice": {
            "status": "blocked",
            "reason": (
                "requires Qwen3-TTS CustomVoice source checkpoints plus speaker-id path + instruction-prompt export/runtime wiring."
            ),
        },
        "voice_design": {
            "status": "blocked",
            "reason": (
                "requires Qwen3-TTS VoiceDesign source checkpoints plus style-instruction tokenization and export/runtime wiring."
            ),
        },
        "streaming": {
            "status": "blocked",
            "reason": "runtime only supports fixed-window non-streaming generation in this checkpoint.",
        },
        "full_tokenizer_encoder_graph": {
            "status": "ready" if full_encoder_ready else "blocked",
            "reason": (
                "full tokenizer_encoder ncnn graph is exported and available in this profile."
                if full_encoder_ready
                else "native runtime currently uses tokenizer_encoder_latent + C++ RVQ; full graph needs re-export with patched ncnn/PNNX Cdist + ArgMax support and parity validation before runtime switchover."
            ),
        },
    }

    unsupported_reason: Dict[str, str] = {}
    for name in QWEN3_TTS_CAPABILITIES:
        if name == "voice_clone":
            if not voice_clone_ready:
                unsupported_reason[name] = (
                    "missing one or more required exported modules for raw voice clone: "
                    + ", ".join(sorted(k for k, ok in required_for_voice_clone.items() if not ok))
                )
            continue
        if name == "full_tokenizer_encoder_graph" and full_encoder_ready:
            continue
        unsupported_reason[name] = capabilities[name]["reason"]

    native_frontend = {
        "tokenizer_encoder": "latent_plus_cpp_rvq" if "tokenizer_encoder_latent" in params else "missing",
        "tokenizer_decoder": (
            "split_graph"
            if all(
                item in params
                for item in (
                    "tokenizer_decoder_front",
                    "tokenizer_decoder_preconv",
                    "tokenizer_decoder_input_proj",
                    "tokenizer_decoder_output_proj",
                )
            )
            else "missing"
        ),
        "tokenizer_decoder_codebook_lookup": "available" if codebook_lookup else "missing",
        "talker": (
            "split_graph" if any(str(name).startswith("talker_decoder_layer_") for name in params) and "talker_text_projection" in params else "missing"
        ),
        "code_predictor": "split_graph" if any(str(name).startswith("talker_code_predictor_layer_") for name in params) else "missing",
        "speaker_encoder": "available" if "speaker_encoder" in params else "missing",
    }
    return {
        "capabilities": capabilities,
        "unsupported_reason": unsupported_reason,
        "native_frontend": native_frontend,
    }


def _inspect_source_model(root: Path, rel_path: str) -> Dict[str, Any]:
    path = root / rel_path
    config = _load_json(path / "config.json")
    has_weights = any(any(path.glob(pattern)) for pattern in ("model.safetensors", "model-*.safetensors", "pytorch_model*.bin"))
    return {
        "path": str(path),
        "exists": path.exists(),
        "has_config": bool(config),
        "has_weights": has_weights,
        "tts_model_size": config.get("tts_model_size", ""),
        "tts_model_type": config.get("tts_model_type", ""),
    }


def _params(config: Dict[str, Any]) -> Dict[str, Any]:
    params = config.get("params", {})
    return params if isinstance(params, dict) else {}


def _has_split_prefix(params: Dict[str, Any], prefix: str) -> bool:
    return any(str(name).startswith(prefix) for name in params)


def _profile_names(config: Dict[str, Any]) -> List[str]:
    profiles = config.get("profiles", [])
    if not isinstance(profiles, list):
        return []
    out: List[str] = []
    for index, profile in enumerate(profiles):
        if isinstance(profile, dict):
            out.append(str(profile.get("name") or profile.get("id") or f"profile_{index}"))
    return out


def _voice_clone_modules(config: Dict[str, Any]) -> Dict[str, bool]:
    params = _params(config)
    return {
        "speaker_encoder": "speaker_encoder" in params,
        "tokenizer_encoder_latent": "tokenizer_encoder_latent" in params,
        "tokenizer_encoder_quantizer": bool(config.get("tokenizer_encoder_quantizer")),
        "talker_layers": _has_split_prefix(params, "talker_decoder_layer_"),
        "code_predictor_layers": _has_split_prefix(params, "talker_code_predictor_layer_"),
        "tokenizer_decoder_layers": _has_split_prefix(params, "tokenizer_decoder_layer_"),
        "tokenizer_decoder_codebook_lookup": bool(config.get("tokenizer_decoder_codebook_lookup")),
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
        "talker_embeddings": bool(config.get("talker_embeddings")),
        "talker_split": all(
            name in params
            for name in (
                "talker_final_norm",
                "talker_text_projection",
                "talker_codec_head",
            )
        ),
    }


def _build_capabilities(config: Dict[str, Any]) -> Dict[str, Any]:
    profiles = _profile_names(config)
    modules = _voice_clone_modules(config)
    missing = sorted(name for name, ok in modules.items() if not ok)
    voice_clone_ready = not missing
    return {
        "voice_clone": {
            "status": "ready" if voice_clone_ready else "blocked",
            "reason": (
                "raw deterministic voice clone is supported for inputs fitting exported profiles"
                if voice_clone_ready
                else "missing runtime components: " + ", ".join(missing)
            ),
            "inputs": ["text", "ref_audio", "ref_text"],
            "native": voice_clone_ready,
            "native_frontend": NATIVE_FRONTEND,
            "profiles": profiles if voice_clone_ready else [],
        },
        "custom_voice": {
            "status": "blocked",
            "reason": "requires Qwen3-TTS CustomVoice source weights plus export/runtime support for speaker-id and instruct prompt generation",
            "inputs": ["text", "speaker_id", "voice_prompt"],
            "native": False,
            "native_frontend": NATIVE_FRONTEND,
            "profiles": [],
        },
        "voice_design": {
            "status": "blocked",
            "reason": "requires Qwen3-TTS VoiceDesign source weights plus export/runtime support for natural-language style instructions",
            "inputs": ["text", "voice_prompt"],
            "native": False,
            "native_frontend": NATIVE_FRONTEND,
            "profiles": [],
        },
        "streaming": {
            "status": "blocked",
            "reason": "true streaming generation is not implemented; current runtime uses fixed-window non-streaming greedy generation",
            "inputs": ["text", "ref_audio", "ref_text"],
            "native": False,
            "native_frontend": NATIVE_FRONTEND,
            "profiles": [],
        },
        "full_tokenizer_encoder_graph": {
            "status": "blocked",
            "reason": "current native frontend uses tokenizer_encoder_latent plus C++ Mimi RVQ; full pnnx tokenizer encoder graph still needs non-native op removal",
            "inputs": ["ref_audio"],
            "native": False,
            "native_frontend": NATIVE_FRONTEND,
            "profiles": [],
        },
    }


def _profile_coverage(config: Dict[str, Any]) -> Dict[str, Any]:
    root_setting = config.get("setting", {})
    if not isinstance(root_setting, dict):
        root_setting = {}
    sample_rate = int(root_setting.get("sample_rate", 24000) or 24000)
    profiles = config.get("profiles", [])
    if not isinstance(profiles, list):
        profiles = []
    out: List[Dict[str, Any]] = []
    for index, profile in enumerate(profiles):
        if not isinstance(profile, dict):
            continue
        setting = dict(root_setting)
        for key in ("setting", "settings", "limits"):
            value = profile.get(key)
            if isinstance(value, dict):
                setting.update(value)
        sample_count = int(setting.get("tokenizer_encoder_sample_count", 0) or 0)
        out.append(
            {
                "name": str(profile.get("name") or profile.get("id") or f"profile_{index}"),
                "tokenizer_encoder_sample_count": sample_count,
                "tokenizer_encoder_downsample": int(setting.get("tokenizer_encoder_downsample", 1920) or 1920),
                "talker_window": int(setting.get("talker_window", 0) or 0),
                "tokenizer_decoder_window": int(setting.get("tokenizer_decoder_window", 0) or 0),
                "code_predictor_window": int(setting.get("code_predictor_window", 0) or 0),
                "sample_rate": sample_rate,
                "max_ref_seconds": float(sample_count) / float(sample_rate) if sample_rate > 0 else 0.0,
            }
        )
    return {
        "default_profile": config.get("default_profile", ""),
        "profiles": out,
    }


def _stamp_model_json(model_dir: Path) -> None:
    model_json = model_dir / "model.json"
    config = _load_json(model_json)
    if not config:
        raise FileNotFoundError(f"missing model.json: {model_json}")
    capabilities = _build_capabilities(config)
    config["capability_schema_version"] = "1.0"
    config["capabilities"] = capabilities
    config["native_frontend"] = {
        "status": "ready" if capabilities["voice_clone"]["status"] == "ready" else "partial",
        "path": NATIVE_FRONTEND,
        "reason": "full tokenizer_encoder pnnx graph is bypassed by tokenizer_encoder_latent plus native C++ Mimi split-RVQ",
    }
    config["unsupported_reason"] = {
        name: str(cap.get("reason", ""))
        for name, cap in capabilities.items()
        if cap.get("status") != "ready"
    }
    ready_caps = [name for name, cap in capabilities.items() if cap.get("status") == "ready"]
    profiles = config.get("profiles", [])
    if isinstance(profiles, list):
        for profile in profiles:
            if isinstance(profile, dict):
                profile["capabilities"] = list(ready_caps)
    config["profile_coverage"] = _profile_coverage(config)
    model_json.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _inspect_ncnn_model(model_dir: Path) -> Dict[str, Any]:
    config = _load_json(model_dir / "model.json")
    setting = config.get("setting", {})
    if not isinstance(setting, dict):
        setting = {}
    profiles = config.get("profiles", [])
    if not isinstance(profiles, list):
        profiles = []

    voice_clone_modules = _voice_clone_modules(config)
    voice_clone_ready = all(voice_clone_modules.values())

    capabilities = config.get("capabilities")
    if isinstance(capabilities, dict):
        capability_payload = {"capabilities": capabilities}
        if isinstance(config.get("unsupported_reason"), dict):
            capability_payload["unsupported_reason"] = config.get("unsupported_reason")
        if isinstance(config.get("native_frontend"), dict):
            capability_payload["native_frontend"] = config.get("native_frontend")
    else:
        inferred = _build_capabilities(config)
        capability_payload = {
            "capabilities": inferred,
            "unsupported_reason": {
                name: str(cap.get("reason", ""))
                for name, cap in inferred.items()
                if cap.get("status") != "ready"
            },
            "native_frontend": {
                "status": "ready" if inferred["voice_clone"]["status"] == "ready" else "partial",
                "path": NATIVE_FRONTEND,
                "reason": "full tokenizer_encoder pnnx graph is bypassed by tokenizer_encoder_latent plus native C++ Mimi split-RVQ",
            },
        }

    profile_coverage = config.get("profile_coverage")
    if not isinstance(profile_coverage, dict):
        profile_coverage = {}

    return {
        "path": str(model_dir),
        "exists": model_dir.exists(),
        "has_model_json": bool(config),
        "model_type": config.get("model_type") or config.get("type") or "",
        "capability_schema_version": config.get("capability_schema_version", ""),
        "default_profile": config.get("default_profile", ""),
        "profile_count": len(profiles),
        "capability_schema": capability_payload,
        "windows": {
            "tokenizer_encoder_sample_count": setting.get("tokenizer_encoder_sample_count", 0),
            "talker_window": setting.get("talker_window", 0),
            "tokenizer_decoder_window": setting.get("tokenizer_decoder_window", 0),
            "code_predictor_window": setting.get("code_predictor_window", 0),
        },
        "voice_clone_modules": voice_clone_modules,
        "voice_clone_ready": voice_clone_ready,
        "profile_coverage": profile_coverage,
        "unsupported_reason": config.get("unsupported_reason", {}),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect Qwen3-TTS source and ncnn runtime capability coverage.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--ncnn-model-dir", default=DEFAULT_NCNN_MODEL_DIR)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--stamp-model-json", action="store_true", help="Write inferred capability schema back into model.json.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.repo_root).resolve()
    ncnn_model_dir = _resolve_ncnn_model_dir(root, args.ncnn_model_dir)
    if args.stamp_model_json:
        _stamp_model_json(ncnn_model_dir)
    report: Dict[str, Any] = {
        "source_models": {},
        "ncnn_model": _inspect_ncnn_model(ncnn_model_dir),
    }
    for name, info in EXPECTED_MODELS.items():
        item = _inspect_source_model(root, str(info["path"]))
        item["expected_mode"] = info["mode"]
        report["source_models"][name] = item

    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
