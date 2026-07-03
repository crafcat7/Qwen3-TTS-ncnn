from __future__ import annotations

"""
Qwen3-TTS first-stage export scaffold.

Goals:
1) Export configurable 12Hz tokenizer / GPT decoder / speaker/vocoder related modules to torchscript + pnnx.
2) Support HF/local model path, tokenizer path, out-dir, fp16/fp32, pnnx path and dry-run.
3) Generate qwen3_tts_ncnn_manifest.json with module-level param/bin/input/output/shape/sample_rate/version.
4) In dry-run mode, print clear required files and still write a manifest scaffold.

Note:
- This is first-stage scaffolding. Some advanced subgraphs can be skipped with explicit fail notes
  and kept in manifest for follow-up iterations.
"""

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

TORCH_AVAILABLE = True
try:
    import torch
    import torch.nn as nn
except Exception:  # dry-run must still work on machines without torch.
    TORCH_AVAILABLE = False

    class _DummyTorch:
        class dtype:
            pass

        class Tensor:
            pass

        @staticmethod
        def no_grad():
            def decorate(fn):
                return fn
            return decorate

    torch = _DummyTorch()

    class _DummyModule:
        pass

    class _DummyNN:
        Module = _DummyModule

    nn = _DummyNN()

_NUMBA_CACHE_DIR = Path(os.environ.get("NUMBA_CACHE_DIR", Path.cwd() / "build" / "numba_cache"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE_DIR))
_NUMBA_CACHE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class ExportArtifact:
    name: str
    status: str
    param_file: Optional[str] = None
    bin_file: Optional[str] = None
    input_shapes: Optional[List[Dict[str, Any]]] = None
    output_shapes: Optional[List[Dict[str, Any]]] = None
    sample_rate: Optional[int] = None
    version: Optional[str] = None
    error: Optional[str] = None
    notes: Optional[str] = None
    required_files: List[str] = field(default_factory=list)


@dataclass
class RequirementInfo:
    exists_local: bool
    missing: List[str]
    found: List[str]
    missing_candidates: List[str]


def append_qwen3_tts_path() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    qwen3_path = repo_root / "models" / "Qwen3-TTS"
    if str(qwen3_path) not in sys.path:
        sys.path.insert(0, str(qwen3_path))
    return qwen3_path


def dtype_from_name(dtype_name: str) -> torch.dtype:
    normalized = dtype_name.lower()
    if not TORCH_AVAILABLE:
        if normalized in {"fp16", "float16", "half", "fp32", "float32", "float"}:
            return normalized
        raise ValueError(f"Unsupported dtype '{dtype_name}'. Use fp16 or fp32.")
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"fp32", "float32", "float"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype '{dtype_name}'. Use fp16 or fp32.")


def dtype_token(dtype: torch.dtype) -> str:
    if not TORCH_AVAILABLE:
        return "fp16" if str(dtype).lower() in {"fp16", "float16", "half"} else "fp32"
    return "fp16" if dtype == torch.float16 else "fp32"


def _has_modules(params: Dict[str, Dict[str, str]], *names: str) -> bool:
    return all(name in params for name in names)


def _has_module_prefix(params: Dict[str, Dict[str, str]], prefix: str) -> bool:
    return any(str(name).startswith(prefix) for name in params)


OPTIONAL_FULL_GRAPH_MODULES = {
    "tokenizer_encoder",
    "tokenizer_decoder",
    "talker_backbone",
}


def _infer_qwen3_tts_capabilities(
    params: Dict[str, Dict[str, str]],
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
    full_tokenizer_encoder_ready = "tokenizer_encoder" in params and bool(setting.get("tokenizer_encoder_sample_count", 0))
    streaming_ready = False

    unsupported_reason: Dict[str, str] = {}
    capabilities: Dict[str, Any] = {}

    capabilities["voice_clone"] = {
        "status": "ready" if voice_clone_ready else "blocked",
        "reason": "raw deterministic voice-clone path requires split talker/code predictor/tokenizer-decoder + tokenizer_encoder_latent + RVQ.",
    }
    if not voice_clone_ready:
        unsupported_reason["voice_clone"] = "missing one or more required exported modules for raw voice clone: " + ", ".join(
            sorted(name for name, ok in profile_ready.items() if not ok)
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

    if streaming_ready:
        capabilities["streaming"]["status"] = "ready"
        capabilities["streaming"]["reason"] = (
            "runtime supports only fixed-window generation; streaming mode is exposed by upstream wrappers."
        )
        unsupported_reason.pop("streaming", None)
    else:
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
            "reason": "native runtime currently uses tokenizer_encoder_latent + C++ RVQ; full tokenizer_encoder graph needs re-export with the updated ncnn/PNNX Cdist + ArgMax support and end-to-end parity validation before runtime switchover.",
        }
        unsupported_reason["full_tokenizer_encoder_graph"] = capabilities["full_tokenizer_encoder_graph"]["reason"]

    native_frontend = {
        "tokenizer_encoder": "latent_plus_cpp_rvq" if _has_modules(params, "tokenizer_encoder_latent") else "missing",
        "tokenizer_decoder": "split_graph" if (
            _has_modules(params, "tokenizer_decoder_front", "tokenizer_decoder_preconv", "tokenizer_decoder_input_proj", "tokenizer_decoder_output_proj")
        ) else "missing",
        "tokenizer_decoder_codebook_lookup": "available" if tokenizer_decoder_codebook_lookup else "missing",
        "talker": "split_graph" if (_has_module_prefix(params, "talker_decoder_layer_") and "talker_text_projection" in params) else "missing",
        "code_predictor": "split_graph" if _has_module_prefix(params, "talker_code_predictor_layer_") else "missing",
        "speaker_encoder": "available" if "speaker_encoder" in params else "missing",
    }

    return capabilities, unsupported_reason, native_frontend


def _build_profile_coverage_entry(name: str, setting: Dict[str, Any], sample_rate: int) -> Dict[str, Any]:
    sample_count = int(setting.get("tokenizer_encoder_sample_count", 0) or 0)
    downsample = max(1, int(setting.get("tokenizer_encoder_downsample", 1920) or 1920))
    max_ref_seconds = float(sample_count) / float(sample_rate) if sample_rate > 0 else 0.0
    return {
        "name": name,
        "tokenizer_encoder_sample_count": sample_count,
        "tokenizer_encoder_downsample": downsample,
        "talker_window": int(setting.get("talker_window", 0) or 0),
        "tokenizer_decoder_window": int(setting.get("tokenizer_decoder_window", 0) or 0),
        "code_predictor_window": int(setting.get("code_predictor_window", 0) or 0),
        "sample_rate": int(sample_rate),
        "max_ref_seconds": max_ref_seconds,
    }


def _annotate_capability_profiles(capabilities: Dict[str, Any], profile_name: str) -> None:
    for cap in capabilities.values():
        if not isinstance(cap, dict):
            continue
        status = str(cap.get("status") or "")
        if status in {"ready", "supported", "experimental"}:
            cap["profiles"] = [profile_name]
        else:
            cap.pop("profiles", None)


def is_local_path(path: str) -> bool:
    p = Path(path)
    return p.exists()


def find_exec(binary: str) -> Optional[str]:
    if binary:
        if Path(binary).exists() and os.access(binary, os.X_OK):
            return str(Path(binary))
    return shutil.which(binary)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def check_requirements(path: str, patterns: Iterable[str], require_any_weight: bool) -> RequirementInfo:
    if not is_local_path(path):
        return RequirementInfo(
            exists_local=False,
            missing=[],
            found=[],
            missing_candidates=[f"{path} is remote path or not local"],
        )

    root = Path(path)
    found = []
    missing = []
    has_weight = False

    for p in patterns:
        if p == "weights":
            weight_patterns = [
                "pytorch_model.bin",
                "model.bin",
                "pytorch_model.safetensors",
                "model.safetensors",
                "pytorch_model.bin.index.json",
                "model.safetensors.index.json",
                "pytorch_model-*.bin",
                "model-*.bin",
                "model-*.safetensors",
            ]
            for wp in weight_patterns:
                if list(root.glob(wp)):
                    has_weight = True
                    break
            if has_weight:
                found.append("weights")
            elif require_any_weight:
                missing.append("weights")
            continue
        if list(root.glob(p)):
            found.extend(str(x) for x in sorted(root.glob(p)))
        elif p:
            missing.append(p)

    missing_candidates = []
    if not found:
        missing_candidates.extend(patterns)
    if require_any_weight and not has_weight:
        missing_candidates.append("weights (one of: pytorch_model.bin/model*.bin/model*.safetensors or index files)")

    return RequirementInfo(
        exists_local=True,
        missing=missing,
        found=found,
        missing_candidates=missing_candidates,
    )


def collect_requirements(model_path: str, tokenizer_path: str) -> Dict[str, RequirementInfo]:
    return {
        "model": check_requirements(
            model_path,
            [
                "config.json",
                "generation_config.json",
                "speech_tokenizer/config.json",
                "weights",
            ],
            require_any_weight=True,
        ),
        "tokenizer": check_requirements(
            tokenizer_path,
            [
                "config.json",
                "preprocessor_config.json",
                "feature_extractor.json",
            ],
            require_any_weight=False,
        ),
    }


def collect_missing_files(reqs: Dict[str, RequirementInfo]) -> List[str]:
    missing: List[str] = []
    for key in ("model", "tokenizer"):
        info = reqs[key]
        if info.exists_local:
            missing.extend(info.missing_candidates if info.missing_candidates else info.missing)
        else:
            missing.append(f"{key} path is remote or not local: {info.missing_candidates[0] if info.missing_candidates else 'unknown'}")
    # de-dup preserve order
    uniq: List[str] = []
    seen: set[str] = set()
    for item in missing:
        if item not in seen:
            seen.add(item)
            uniq.append(item)
    return uniq


def print_requirements(reqs: Dict[str, RequirementInfo], model_path: str, tokenizer_path: str) -> None:
    print("[requirements]")
    print(f"model-path: {model_path}")
    print(f"tokenizer-path: {tokenizer_path}")
    for key, title in (("model", "Model"), ("tokenizer", "Tokenizer")):
        info = reqs[key]
        print(f"[{title}] local={info.exists_local}")
        if info.found:
            print("  found:")
            for f in info.found:
                print(f"    - {f}")
        if info.missing or info.missing_candidates:
            print("  missing/candidates:")
            for m in (info.missing_candidates or info.missing):
                print(f"    - {m}")
        if info.exists_local:
            print("  note: local path checked successfully.")
        else:
            print("  note: local path unavailable, can be resolved by from_pretrained download.")


class TokenizerEncoderExport(nn.Module):
    """Exportable wrapper for Qwen3 12Hz tokenizer encoder."""

    def __init__(self, tokenizer_model: nn.Module):
        super().__init__()
        self.tokenizer_model = tokenizer_model
        self.encoder = tokenizer_model.encoder
        self.valid_num_quantizers = int(tokenizer_model.encoder_valid_num_quantizers)
        self.encode_downsample_rate = int(tokenizer_model.encode_downsample_rate)

    @torch.no_grad()
    def forward(self, input_values: torch.Tensor, padding_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if input_values.dim() != 2:
            raise ValueError(f"input_values must be [B, T], got {tuple(input_values.shape)}.")
        if padding_mask.dim() != 2:
            raise ValueError(f"padding_mask must be [B, T], got {tuple(padding_mask.shape)}.")

        embeddings = self.encoder.encoder(input_values.unsqueeze(1), padding_cache=None)
        hidden_states = embeddings.transpose(1, 2)
        seq_len = int(hidden_states.shape[1])
        position_ids = torch.arange(seq_len, dtype=torch.long, device=hidden_states.device).view(1, seq_len)
        causal_mask = build_talker_causal_mask(seq_len, hidden_states.dtype, hidden_states.device)
        for layer in self.encoder.encoder_transformer.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                use_cache=False,
                output_attentions=False,
            )[0]
        embeddings = hidden_states.transpose(1, 2)
        embeddings = self.encoder.downsample(embeddings, padding_cache=None)
        codes = self.encoder.quantizer.encode(embeddings, self.valid_num_quantizers)
        audio_codes = codes.transpose(0, 1)[:, : self.valid_num_quantizers].long()
        lengths = (padding_mask.long().sum(dim=-1) + self.encode_downsample_rate - 1) // self.encode_downsample_rate
        lengths = torch.clamp(lengths, min=1, max=audio_codes.shape[-1])
        return audio_codes, lengths.long()


class TokenizerEncoderLatentExport(nn.Module):
    """Tensor-only Mimi encoder front end before residual-vector quantization."""

    def __init__(self, tokenizer_model: nn.Module):
        super().__init__()
        self.encoder = tokenizer_model.encoder
        self.encode_downsample_rate = int(tokenizer_model.encode_downsample_rate)

    @torch.no_grad()
    def forward(self, input_values: torch.Tensor, padding_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if input_values.dim() != 2:
            raise ValueError(f"input_values must be [B, T], got {tuple(input_values.shape)}.")
        if padding_mask.dim() != 2:
            raise ValueError(f"padding_mask must be [B, T], got {tuple(padding_mask.shape)}.")

        embeddings = self.encoder.encoder(input_values.unsqueeze(1), padding_cache=None)
        hidden_states = embeddings.transpose(1, 2)
        seq_len = int(hidden_states.shape[1])
        position_ids = torch.arange(seq_len, dtype=torch.long, device=hidden_states.device).view(1, seq_len)
        causal_mask = build_talker_causal_mask(seq_len, hidden_states.dtype, hidden_states.device)
        for layer in self.encoder.encoder_transformer.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                use_cache=False,
                output_attentions=False,
            )[0]
        embeddings = hidden_states.transpose(1, 2)
        embeddings = self.encoder.downsample(embeddings, padding_cache=None)
        lengths = (padding_mask.long().sum(dim=-1) + self.encode_downsample_rate - 1) // self.encode_downsample_rate
        lengths = torch.clamp(lengths, min=1, max=embeddings.shape[-1])
        return embeddings, lengths.long()


class TokenizerDecoderExport(nn.Module):
    """Exportable wrapper for 12Hz tokenizer decoder (vocoder)."""

    def __init__(self, decoder: nn.Module):
        super().__init__()
        self.decoder = decoder

    @torch.no_grad()
    def forward(self, audio_codes: torch.Tensor) -> torch.Tensor:
        if audio_codes.dim() != 3:
            raise ValueError(f"audio_codes must be [B, Q, T], got {tuple(audio_codes.shape)}.")

        expected_q = getattr(self.decoder.config, "num_quantizers", None)
        if expected_q is not None and int(audio_codes.size(1)) != int(expected_q):
            if int(audio_codes.size(-1)) == int(expected_q):
                audio_codes = audio_codes.transpose(1, 2)
            else:
                raise ValueError(f"decoder expects num_quantizers={expected_q}, got shape={tuple(audio_codes.shape)}.")

        return self.decoder(torch.clamp(audio_codes, min=0)).squeeze(1)


class TokenizerDecoderFrontExport(nn.Module):
    """Decode codec ids into pre-transformer latent states."""

    def __init__(self, decoder: nn.Module):
        super().__init__()
        self.quantizer = decoder.quantizer
        self.pre_conv = decoder.pre_conv
        self.num_quantizers = int(decoder.config.num_quantizers)

    @torch.no_grad()
    def forward(self, audio_codes: torch.Tensor) -> torch.Tensor:
        if audio_codes.dim() != 3:
            raise ValueError(f"audio_codes must be [B, Q, T], got {tuple(audio_codes.shape)}.")
        if int(audio_codes.size(1)) != self.num_quantizers and int(audio_codes.size(-1)) == self.num_quantizers:
            audio_codes = audio_codes.transpose(1, 2)
        hidden = self.quantizer.decode(audio_codes)
        return self.pre_conv(hidden).transpose(1, 2)


class TokenizerDecoderPreConvExport(nn.Module):
    """Run pre-conv after codec table lookup has produced quantized features."""

    def __init__(self, decoder: nn.Module):
        super().__init__()
        self.pre_conv = decoder.pre_conv

    @torch.no_grad()
    def forward(self, quantized: torch.Tensor) -> torch.Tensor:
        if quantized.dim() != 3:
            raise ValueError(f"quantized must be [B, C, T], got {tuple(quantized.shape)}.")
        return self.pre_conv(quantized).transpose(1, 2)


class TokenizerDecoderInputProjExport(nn.Module):
    def __init__(self, pre_transformer: nn.Module):
        super().__init__()
        self.input_proj = pre_transformer.input_proj

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.input_proj(hidden_states)


class TokenizerDecoderOutputProjExport(nn.Module):
    def __init__(self, pre_transformer: nn.Module):
        super().__init__()
        self.output_proj = pre_transformer.output_proj

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.output_proj(hidden_states)


class TokenizerDecoderVocoderTailExport(nn.Module):
    """Run the post-transformer upsample and waveform decoder tail."""

    def __init__(self, decoder: nn.Module):
        super().__init__()
        self.upsample = decoder.upsample
        self.decoder = decoder.decoder

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.dim() != 3:
            raise ValueError(f"hidden_states must be [B, T, C], got {tuple(hidden_states.shape)}.")
        hidden = hidden_states.permute(0, 2, 1)
        for blocks in self.upsample:
            for block in blocks:
                hidden = block(hidden)
        wav = hidden
        for block in self.decoder:
            wav = block(wav)
        return wav.clamp(min=-1, max=1).squeeze(1)


class TokenizerDecoderTransformerLayerExport(nn.Module):
    """Export one 12Hz tokenizer decoder transformer layer with explicit mask and RoPE tensors."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.self_attn = layer.self_attn
        self.mlp = layer.mlp
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.self_attn_layer_scale = layer.self_attn_layer_scale
        self.mlp_layer_scale = layer.mlp_layer_scale
        self.head_dim = int(layer.self_attn.head_dim)
        self.num_attention_heads = int(layer.self_attn.config.num_attention_heads)
        self.num_key_value_heads = int(layer.self_attn.config.num_key_value_heads)
        self.num_key_value_groups = int(layer.self_attn.num_key_value_groups)
        self.scaling = float(layer.self_attn.scaling)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : self.head_dim // 2]
        x2 = x[..., self.head_dim // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def _repeat_kv(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.num_key_value_groups == 1:
            return hidden_states
        batch, num_key_value_heads, seq_len, head_dim = hidden_states.shape
        hidden_states = hidden_states[:, :, None, :, :].expand(
            batch, num_key_value_heads, self.num_key_value_groups, seq_len, head_dim
        )
        return hidden_states.reshape(batch, num_key_value_heads * self.num_key_value_groups, seq_len, head_dim)

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        batch = int(hidden_states.shape[0])
        seq_len = int(hidden_states.shape[1])
        query_states = self.self_attn.q_proj(hidden_states).view(
            batch, seq_len, self.num_attention_heads, self.head_dim
        )
        query_states = query_states.transpose(1, 2)
        key_states = self.self_attn.k_proj(hidden_states).view(
            batch, seq_len, self.num_key_value_heads, self.head_dim
        )
        key_states = key_states.transpose(1, 2)
        value_states = self.self_attn.v_proj(hidden_states).view(
            batch, seq_len, self.num_key_value_heads, self.head_dim
        )
        value_states = value_states.transpose(1, 2)

        query_states = (query_states * cos) + (self._rotate_half(query_states) * sin)
        key_states = (key_states * cos) + (self._rotate_half(key_states) * sin)
        key_states = self._repeat_kv(key_states)
        value_states = self._repeat_kv(value_states)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scaling
        attn_weights = attn_weights + attention_mask
        attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(batch, seq_len, -1)
        hidden_states = residual + self.self_attn_layer_scale(self.self_attn.o_proj(attn_output))

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + self.mlp_layer_scale(hidden_states)


class TokenizerDecoderFinalNormExport(nn.Module):
    def __init__(self, norm: nn.Module):
        super().__init__()
        self.norm = norm

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.norm(hidden_states)


class TalkerBackboneExport(nn.Module):
    """Exportable wrapper for GPT/talker backbone."""

    def __init__(self, talker: nn.Module):
        super().__init__()
        self.talker_model = talker.model

    @torch.no_grad()
    def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.talker_model(
            input_ids=None,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
        )
        if not hasattr(out, "last_hidden_state"):
            raise ValueError("talker model output does not contain last_hidden_state.")
        return out.last_hidden_state


class TalkerDecoderLayerExport(nn.Module):
    """Export one talker decoder layer with explicit mask and preprocessed RoPE tensors."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.self_attn = layer.self_attn
        self.mlp = layer.mlp
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.head_dim = int(layer.self_attn.head_dim)
        self.num_attention_heads = int(layer.self_attn.config.num_attention_heads)
        self.num_key_value_heads = int(layer.self_attn.config.num_key_value_heads)
        self.num_key_value_groups = int(layer.self_attn.num_key_value_groups)
        self.scaling = float(layer.self_attn.scaling)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : self.head_dim // 2]
        x2 = x[..., self.head_dim // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def _repeat_kv(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.num_key_value_groups == 1:
            return hidden_states
        batch, num_key_value_heads, seq_len, head_dim = hidden_states.shape
        hidden_states = hidden_states[:, :, None, :, :].expand(
            batch, num_key_value_heads, self.num_key_value_groups, seq_len, head_dim
        )
        return hidden_states.reshape(batch, num_key_value_heads * self.num_key_value_groups, seq_len, head_dim)

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        batch = int(hidden_states.shape[0])
        seq_len = int(hidden_states.shape[1])
        query_states = self.self_attn.q_proj(hidden_states).view(
            batch, seq_len, self.num_attention_heads, self.head_dim
        )
        query_states = self.self_attn.q_norm(query_states).transpose(1, 2)

        key_states = self.self_attn.k_proj(hidden_states).view(batch, seq_len, self.num_key_value_heads, self.head_dim)
        key_states = self.self_attn.k_norm(key_states).transpose(1, 2)
        value_states = self.self_attn.v_proj(hidden_states).view(
            batch, seq_len, self.num_key_value_heads, self.head_dim
        )
        value_states = value_states.transpose(1, 2)

        query_states = (query_states * cos) + (self._rotate_half(query_states) * sin)
        key_states = (key_states * cos) + (self._rotate_half(key_states) * sin)
        key_states = self._repeat_kv(key_states)
        value_states = self._repeat_kv(value_states)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scaling
        attn_weights = attn_weights + attention_mask
        attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(batch, seq_len, -1)
        hidden_states = residual + self.self_attn.o_proj(attn_output)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class TalkerFinalNormExport(nn.Module):
    def __init__(self, norm: nn.Module):
        super().__init__()
        self.norm = norm

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.norm(hidden_states)


class TalkerTextProjectionExport(nn.Module):
    def __init__(self, talker: Any):
        super().__init__()
        self.text_projection = talker.text_projection

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.text_projection(hidden_states)


class TalkerHeadExport(nn.Module):
    def __init__(self, talker: Any):
        super().__init__()
        self.codec_head = talker.codec_head

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.codec_head(hidden_states)


class LinearHeadExport(nn.Module):
    def __init__(self, head: nn.Module):
        super().__init__()
        self.head = head

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.head(hidden_states)


class AttentiveStatisticsPoolingNoMaskExport(nn.Module):
    def __init__(self, asp: nn.Module):
        super().__init__()
        self.tdnn = asp.tdnn
        self.tanh = asp.tanh
        self.conv = asp.conv
        self.eps = float(getattr(asp, "eps", 1e-12))

    def _compute_statistics(self, hidden_states: torch.Tensor, weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = (weights * hidden_states).sum(dim=2)
        std = torch.sqrt((weights * (hidden_states - mean.unsqueeze(2)).pow(2)).sum(dim=2).clamp(self.eps))
        return mean, std

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        seq_length = int(hidden_states.shape[-1])
        uniform = hidden_states.new_full((hidden_states.shape[0], 1, seq_length), 1.0 / float(seq_length))
        mean, std = self._compute_statistics(hidden_states, uniform)
        mean = mean.unsqueeze(2).repeat(1, 1, seq_length)
        std = std.unsqueeze(2).repeat(1, 1, seq_length)
        attention = torch.cat([hidden_states, mean, std], dim=1)
        attention = self.conv(self.tanh(self.tdnn(attention)))
        attention = torch.nn.functional.softmax(attention, dim=2)
        mean, std = self._compute_statistics(hidden_states, attention)
        return torch.cat((mean, std), dim=1).unsqueeze(2)


class SpeakerEncoderExport(nn.Module):
    def __init__(self, speaker_encoder: nn.Module):
        super().__init__()
        self.blocks = speaker_encoder.blocks
        self.mfa = speaker_encoder.mfa
        self.asp = AttentiveStatisticsPoolingNoMaskExport(speaker_encoder.asp)
        self.fc = speaker_encoder.fc

    @torch.no_grad()
    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # Speaker encoder expects [B, T, 128] mel features.
        hidden_states = mel.transpose(1, 2)
        hidden_states_list: List[torch.Tensor] = []
        for layer in self.blocks:
            hidden_states = layer(hidden_states)
            hidden_states_list.append(hidden_states)
        hidden_states = torch.cat(hidden_states_list[1:], dim=1)
        hidden_states = self.mfa(hidden_states)
        hidden_states = self.asp(hidden_states)
        hidden_states = self.fc(hidden_states)
        return hidden_states.squeeze(-1)


def pnnx_dtype_suffix(tensor: torch.Tensor) -> str:
    if tensor.dtype == torch.float16:
        return "f16"
    if tensor.dtype == torch.float32:
        return "f32"
    if tensor.dtype == torch.float64:
        return "f64"
    if tensor.dtype == torch.int64:
        return "i64"
    if tensor.dtype == torch.int32:
        return "i32"
    if tensor.dtype == torch.bool:
        return "bool"
    return "f32"


def pnnx_inputshape(example_inputs: Tuple[Any, ...]) -> str:
    shapes: List[str] = []
    for item in example_inputs:
        if not TORCH_AVAILABLE or not torch.is_tensor(item):
            continue
        shape = ",".join(str(int(dim)) for dim in item.shape)
        shapes.append(f"[{shape}]{pnnx_dtype_suffix(item)}")
    return ",".join(shapes)


def _resolve_blob_name(name: str, replacements: Dict[str, str]) -> str:
    while name in replacements and replacements[name] != name:
        name = replacements[name]
    return name


def _parse_ncnn_op(line: str) -> Optional[Dict[str, Any]]:
    tokens = line.split()
    if len(tokens) < 4:
        return None
    try:
        bottom_count = int(tokens[2])
        top_count = int(tokens[3])
    except ValueError:
        return None
    cursor = 4
    bottoms = tokens[cursor : cursor + bottom_count]
    cursor += bottom_count
    tops = tokens[cursor : cursor + top_count]
    cursor += top_count
    return {
        "type": tokens[0],
        "name": tokens[1],
        "bottom_count": bottom_count,
        "top_count": top_count,
        "bottoms": bottoms,
        "tops": tops,
        "params": tokens[cursor:],
    }


def _format_ncnn_op(op: Dict[str, Any]) -> str:
    return " ".join(
        [
            op["type"],
            op["name"],
            str(len(op["bottoms"])),
            str(len(op["tops"])),
            *op["bottoms"],
            *op["tops"],
            *op["params"],
        ]
    )


def sanitize_ncnn_param_for_fp32(param_path: Path) -> int:
    """Remove pnnx no-op fp32 cast scaffolding that plain ncnn cannot load."""

    lines = param_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        return 0

    ops: List[Dict[str, Any]] = []
    removed = 0
    replacements: Dict[str, str] = {}

    for line in lines[2:]:
        op = _parse_ncnn_op(line)
        if op is None:
            continue

        op["bottoms"] = [_resolve_blob_name(x, replacements) for x in op["bottoms"]]
        if op["type"] == "aten::to" and op["bottoms"] and op["tops"]:
            source = _resolve_blob_name(op["bottoms"][0], replacements)
            for top in op["tops"]:
                replacements[top] = source
            removed += 1
            continue
        ops.append(op)

    for op in ops:
        op["bottoms"] = [_resolve_blob_name(x, replacements) for x in op["bottoms"]]

    changed = True
    while changed:
        changed = False
        used = {blob for op in ops for blob in op["bottoms"]}
        next_ops: List[Dict[str, Any]] = []
        for op in ops:
            if op["type"] in {"pnnx.Expression", "Split"} and not any(top in used for top in op["tops"]):
                removed += 1
                changed = True
                continue
            next_ops.append(op)
        ops = next_ops

    blob_names = []
    seen: set[str] = set()
    for op in ops:
        for blob in [*op["bottoms"], *op["tops"]]:
            if blob not in seen:
                seen.add(blob)
                blob_names.append(blob)

    header = f"{len(ops)} {len(blob_names)}"
    new_lines = [lines[0], header, *(_format_ncnn_op(op) for op in ops)]
    param_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return removed


def sanitize_ncnn_static_pad(param_path: Path, pnnx_param_path: Path) -> int:
    """Convert fixed pnnx F.pad ops that survive pass_ncnn into native ncnn Padding."""

    if not param_path.exists() or not pnnx_param_path.exists():
        return 0

    pad_specs: Dict[str, Tuple[int, int, int]] = {}
    pattern = re.compile(r"^F\.pad\s+(\S+).*\bmode=(\w+)\s+pad=\((\d+),(\d+)\)")
    for line in pnnx_param_path.read_text(encoding="utf-8").splitlines():
        match = pattern.search(line)
        if not match:
            continue
        name = match.group(1)
        mode = match.group(2)
        left = int(match.group(3))
        right = int(match.group(4))
        if left < 0 or right < 0:
            continue
        mode_id = {"constant": 0, "replicate": 1, "reflect": 2}.get(mode)
        if mode_id is None:
            continue
        pad_specs[name] = (left, right, mode_id)

    if not pad_specs:
        return 0

    lines = param_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        return 0

    ops: List[Dict[str, Any]] = []
    changed = 0
    for line in lines[2:]:
        op = _parse_ncnn_op(line)
        if op is None:
            continue
        if op["type"] == "F.pad" and op["name"] in pad_specs:
            left, right, mode_id = pad_specs[op["name"]]
            op["type"] = "Padding"
            op["name"] = "pad_" + op["name"].split("_", 1)[-1]
            op["params"] = [
                "0=0",
                "1=0",
                f"2={left}",
                f"3={right}",
                f"4={mode_id}",
                "5=0",
                "6=0",
            ]
            changed += 1
        ops.append(op)

    if changed:
        blob_names = []
        seen: set[str] = set()
        for op in ops:
            for blob in [*op["bottoms"], *op["tops"]]:
                if blob not in seen:
                    seen.add(blob)
                    blob_names.append(blob)
        header = f"{len(ops)} {len(blob_names)}"
        param_path.write_text("\n".join([lines[0], header, *(_format_ncnn_op(op) for op in ops)]) + "\n", encoding="utf-8")
    return changed


def run_pnnx(
    pnnx_exe: str,
    module_name: str,
    torchscript_path: Path,
    out_dir: Path,
    example_inputs: Tuple[Any, ...],
    export_dtype: torch.dtype,
) -> Tuple[str, str]:
    pnnx_exe_path = Path(pnnx_exe).resolve()
    target_pnnx_param = out_dir / f"{module_name}.pnnx.param"
    target_pnnx_bin = out_dir / f"{module_name}.pnnx.bin"
    target_pnnx_py = out_dir / f"{module_name}_pnnx.py"
    target_pnnx_onnx = out_dir / f"{module_name}.pnnx.onnx"
    target_param = out_dir / f"{module_name}.ncnn.param"
    target_bin = out_dir / f"{module_name}.ncnn.bin"
    target_ncnn_py = out_dir / f"{module_name}_ncnn.py"

    for path in (
        target_pnnx_param,
        target_pnnx_bin,
        target_pnnx_py,
        target_pnnx_onnx,
        target_param,
        target_bin,
        target_ncnn_py,
    ):
        if path.exists():
            path.unlink()

    inputshape = pnnx_inputshape(example_inputs)
    env = os.environ.copy()
    path_entries: List[str] = []
    path_entries.append(str(pnnx_exe_path.parent))
    if TORCH_AVAILABLE:
        try:
            torch_root = Path(torch.__file__).resolve().parent
            torch_lib_dir = torch_root / "lib"
            if torch_lib_dir.exists():
                path_entries.append(str(torch_lib_dir))
        except Exception:
            pass
    if path_entries:
        existing_path = env.get("PATH", "")
        merged: List[str] = []
        seen: Set[str] = set()
        for entry in [*path_entries, *existing_path.split(os.pathsep)]:
            normalized = entry.strip()
            if not normalized:
                continue
            key = os.path.normcase(normalized)
            if key in seen:
                continue
            seen.add(key)
            merged.append(normalized)
        env["PATH"] = os.pathsep.join(merged)

    cmd = [
        str(pnnx_exe_path),
        str(torchscript_path),
        f"pnnxparam={target_pnnx_param}",
        f"pnnxbin={target_pnnx_bin}",
        f"pnnxpy={target_pnnx_py}",
        f"pnnxonnx={target_pnnx_onnx}",
        f"ncnnparam={target_param}",
        f"ncnnbin={target_bin}",
        f"ncnnpy={target_ncnn_py}",
        f"fp16={1 if export_dtype == torch.float16 else 0}",
        "device=cpu",
    ]
    if inputshape:
        cmd.append(f"inputshape={inputshape}")

    completed = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
        env=env,
    )
    if completed.returncode != 0:
        extra_hint = ""
        if os.name == "nt" and completed.returncode == -1073741515:
            extra_hint = (
                "\nWindows hint: pnnx exited with STATUS_DLL_NOT_FOUND (0xC0000135). "
                "Its runtime DLLs are missing from PATH; ensure the PyTorch torch\\lib directory "
                "for the Python used to build pnnx is available when invoking pnnx."
            )
        raise RuntimeError(
            "pnnx conversion failed.\n"
            "Hint: check pnnx binary, PyTorch version match, and try fp16/fp32 switch.\n"
            f"Exit code: {completed.returncode}{extra_hint}\n"
            f"pnnx output:\n{completed.stdout}"
        )

    if not target_param.exists() or not target_bin.exists():
        raise RuntimeError(
            "No .ncnn.param/.ncnn.bin produced by pnnx; "
            "this module may contain unsupported operators for now."
        )

    if export_dtype == torch.float32:
        removed = sanitize_ncnn_param_for_fp32(target_param)
        if removed:
            print(f"[sanitize] {module_name}: removed {removed} fp32 no-op pnnx layers")
    patched_pad = sanitize_ncnn_static_pad(target_param, target_pnnx_param)
    if patched_pad:
        print(f"[sanitize] {module_name}: converted {patched_pad} static F.pad layer(s) to ncnn Padding")

    return target_param.name, target_bin.name


def verify_pnnx_health(pnnx_exe: str) -> None:
    class _PnnxLinearSelfTest(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(4, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x)

    temp_root = Path(tempfile.mkdtemp(prefix="qwen3_tts_pnnx_selftest_"))
    try:
        module = _PnnxLinearSelfTest().eval()
        example_inputs = (torch.randn(1, 4, dtype=torch.float32),)
        jit_path = temp_root / "linear_selftest.torchscript.pt"
        with torch.inference_mode():
            traced = torch.jit.trace(module, example_inputs, strict=False, check_trace=False)
        traced.save(str(jit_path))
        run_pnnx(
            pnnx_exe=pnnx_exe,
            module_name="linear_selftest",
            torchscript_path=jit_path,
            out_dir=temp_root,
            example_inputs=example_inputs,
            export_dtype=torch.float32,
        )
    except Exception as exc:
        raise RuntimeError(
            "pnnx self-test failed before Qwen3-TTS export. "
            "The selected pnnx executable could not convert a trivial Linear TorchScript graph, "
            "so this run cannot produce a runnable profile package. "
            "Rebuild or replace pnnx first, then rerun the export command.\n"
            f"Self-test error: {exc}"
        ) from exc
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def trace_and_export(
    module_name: str,
    module: nn.Module,
    example_inputs: Tuple[Any, ...],
    out_dir: Path,
    pnnx_exe: str,
    export_dtype: torch.dtype,
    version: str,
    input_shapes: List[Dict[str, Any]],
    output_shapes: List[Dict[str, Any]],
    sample_rate: Optional[int],
) -> ExportArtifact:
    ensure_dir(out_dir)
    module = module.eval()

    try:
        jit_path = out_dir / f"{module_name}.torchscript.pt"
        with torch.inference_mode():
            traced = torch.jit.trace(module, example_inputs, strict=False, check_trace=False)
        traced.save(str(jit_path))
    except Exception as exc:
        return ExportArtifact(
            name=module_name,
            status="failed",
            version=version,
            error=f"TorchScript trace failed: {exc}",
            input_shapes=input_shapes,
            output_shapes=output_shapes,
            sample_rate=sample_rate,
            required_files=[str(out_dir / f"{module_name}.torchscript.pt")],
        )

    try:
        p, b = run_pnnx(pnnx_exe, module_name, jit_path, out_dir, example_inputs, export_dtype)
    except Exception as exc:
        return ExportArtifact(
            name=module_name,
            status="failed",
            version=version,
            error=f"pnnx failed: {exc}",
            input_shapes=input_shapes,
            output_shapes=output_shapes,
            sample_rate=sample_rate,
            notes="Keep this artifact as checkpoint for manual pnnx option tuning.",
        )

    return ExportArtifact(
        name=module_name,
        status="success",
        version=version,
        param_file=p,
        bin_file=b,
        input_shapes=input_shapes,
        output_shapes=output_shapes,
        sample_rate=sample_rate,
    )


def tensor_desc(name: str, shape: List[Any], dtype: str) -> Dict[str, Any]:
    return {"name": name, "shape": shape, "dtype": dtype}


def talker_decoder_layer_name(layer_idx: int) -> str:
    return f"talker_decoder_layer_{layer_idx:02d}"


def talker_code_predictor_layer_name(layer_idx: int) -> str:
    return f"talker_code_predictor_layer_{layer_idx:02d}"


def talker_code_predictor_head_name(head_idx: int) -> str:
    return f"talker_code_predictor_head_{head_idx:02d}"


def tokenizer_decoder_layer_name(layer_idx: int) -> str:
    return f"tokenizer_decoder_layer_{layer_idx:02d}"


def build_talker_causal_mask(seq_len: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    mask = torch.zeros(1, 1, seq_len, seq_len, dtype=dtype, device=device)
    future = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)
    return mask.masked_fill(future.view(1, 1, seq_len, seq_len), torch.finfo(dtype).min)


def build_talker_position_embeddings(tts_model: Any, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    batch = int(hidden_states.shape[0])
    seq_len = int(hidden_states.shape[1])
    position_ids = torch.arange(seq_len, dtype=torch.long, device=hidden_states.device).view(1, seq_len)
    position_ids = position_ids.expand(batch, seq_len).unsqueeze(0).expand(3, -1, -1)
    cos, sin = tts_model.talker.model.rotary_emb(hidden_states, position_ids)
    return cos.to(dtype=hidden_states.dtype), sin.to(dtype=hidden_states.dtype)


def preprocess_talker_mrope_embedding(embedding: torch.Tensor, talker_config: Any) -> torch.Tensor:
    rope_scaling = getattr(talker_config, "rope_scaling", {}) or {}
    if embedding.dim() != 4 or int(embedding.shape[0]) != 3:
        return embedding
    if not bool(rope_scaling.get("interleaved", False)):
        return embedding[0].unsqueeze(1)

    mrope_section = [int(x) for x in rope_scaling.get("mrope_section", [])]
    modality_num = len(mrope_section)
    if modality_num == 0:
        return embedding[0].unsqueeze(1)

    dim = int(embedding.shape[-1])
    first_half = embedding[..., : dim // 2]
    merged = first_half[0].clone()
    for idx, section in enumerate(mrope_section[1:], 1):
        begin = idx
        end = section * modality_num
        merged[..., begin:end:modality_num] = first_half[idx, ..., begin:end:modality_num]
    return torch.cat((merged, merged), dim=-1).unsqueeze(1)


def build_talker_rotary_inputs(tts_model: Any, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    cos, sin = build_talker_position_embeddings(tts_model, hidden_states)
    config = tts_model.talker.config
    return preprocess_talker_mrope_embedding(cos, config), preprocess_talker_mrope_embedding(sin, config)


def build_tokenizer_decoder_rotary_inputs(tokenizer_model: Any, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    seq_len = int(hidden_states.shape[1])
    position_ids = torch.arange(seq_len, dtype=torch.long, device=hidden_states.device).view(1, seq_len)
    cos, sin = tokenizer_model.decoder.pre_transformer.rotary_emb(hidden_states, position_ids)
    return cos.to(dtype=hidden_states.dtype).unsqueeze(1), sin.to(dtype=hidden_states.dtype).unsqueeze(1)


def build_talker_code_predictor_rotary_inputs(tts_model: Any, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    seq_len = int(hidden_states.shape[1])
    position_ids = torch.arange(seq_len, dtype=torch.long, device=hidden_states.device).view(1, seq_len)
    cos, sin = tts_model.talker.code_predictor.model.rotary_emb(hidden_states, position_ids)
    return cos.to(dtype=hidden_states.dtype).unsqueeze(1), sin.to(dtype=hidden_states.dtype).unsqueeze(1)


def write_tokenizer_decoder_codebook_assets(tokenizer_model: Any, out_dir: Path) -> Dict[str, Any]:
    decoder = tokenizer_model.decoder
    quantizer = decoder.quantizer
    first = quantizer.rvq_first
    rest = quantizer.rvq_rest
    first_layers = list(first.vq.layers)
    rest_layers = list(rest.vq.layers)
    all_layers = first_layers + rest_layers
    if not all_layers:
        return {}

    codebook_size = int(all_layers[0]._codebook.codebook_size)
    codebook_dim = int(all_layers[0]._codebook.dim)
    output_dim = int(decoder.config.codebook_dim)
    num_quantizers = int(decoder.config.num_quantizers)
    n_semantic = int(quantizer.n_q_semantic)
    if len(all_layers) != num_quantizers:
        raise RuntimeError(f"Unexpected tokenizer codebook count: {len(all_layers)} != {num_quantizers}")

    path = out_dir / "tokenizer_decoder_codebook_lookup.bin"
    with torch.no_grad(), path.open("wb") as f:
        f.write(b"Q3TSCB1\0")
        f.write(struct.pack("<IIIIII", 1, num_quantizers, codebook_size, codebook_dim, output_dim, n_semantic))

        for layer in all_layers:
            codebook = layer._codebook
            table = codebook.embedding_sum / codebook.cluster_usage.clamp(min=codebook.epsilon)[:, None]
            arr = table.detach().to(dtype=torch.float32, device="cpu").contiguous().numpy().astype("<f4", copy=False)
            f.write(arr.tobytes())

        for proj in (first.output_proj, rest.output_proj):
            weight = proj.weight.detach().to(dtype=torch.float32, device="cpu").contiguous()
            arr = weight.reshape(output_dim, codebook_dim).numpy().astype("<f4", copy=False)
            f.write(arr.tobytes())

    return {
        "file": path.name,
        "format": "q3tts_codebook_lookup_v1",
        "num_quantizers": num_quantizers,
        "codebook_size": codebook_size,
        "codebook_dim": codebook_dim,
        "output_dim": output_dim,
        "semantic_quantizers": n_semantic,
        "notes": "Used by runtime to bypass tokenizer_decoder_front ncnn Embed and feed tokenizer_decoder_preconv.",
    }


def write_tokenizer_encoder_quantizer_assets(tokenizer_model: Any, out_dir: Path) -> Dict[str, Any]:
    encoder = tokenizer_model.encoder
    quantizer = encoder.quantizer
    semantic = quantizer.semantic_residual_vector_quantizer
    acoustic = quantizer.acoustic_residual_vector_quantizer
    valid_num_quantizers = int(tokenizer_model.encoder_valid_num_quantizers)
    semantic_quantizers = int(quantizer.num_semantic_quantizers)
    acoustic_quantizers = max(0, valid_num_quantizers - semantic_quantizers)
    semantic_layers = list(semantic.layers)
    acoustic_layers = list(acoustic.layers)[:acoustic_quantizers]
    all_layers = semantic_layers[:semantic_quantizers] + acoustic_layers
    if len(all_layers) != valid_num_quantizers:
        raise RuntimeError(f"Unexpected tokenizer encoder quantizer count: {len(all_layers)} != {valid_num_quantizers}")

    codebook_size = int(all_layers[0].codebook.codebook_size)
    codebook_dim = int(all_layers[0].codebook.embed_sum.shape[1])
    input_dim = int(semantic.input_proj.weight.shape[1])
    encode_downsample_rate = int(tokenizer_model.encode_downsample_rate)

    path = out_dir / "tokenizer_encoder_quantizer.bin"
    with torch.no_grad(), path.open("wb") as f:
        f.write(b"Q3TSEQ1\0")
        f.write(
            struct.pack(
                "<IIIIIII",
                1,
                valid_num_quantizers,
                semantic_quantizers,
                codebook_size,
                input_dim,
                codebook_dim,
                encode_downsample_rate,
            )
        )

        for proj in (semantic.input_proj, acoustic.input_proj):
            weight = proj.weight.detach().to(dtype=torch.float32, device="cpu").contiguous()
            arr = weight.reshape(codebook_dim, input_dim).numpy().astype("<f4", copy=False)
            f.write(arr.tobytes())

        for layer in all_layers:
            codebook = layer.codebook
            table = codebook.embed_sum / codebook.cluster_usage.clamp(min=codebook.epsilon)[:, None]
            arr = table.detach().to(dtype=torch.float32, device="cpu").contiguous().numpy().astype("<f4", copy=False)
            f.write(arr.tobytes())

    return {
        "file": path.name,
        "format": "q3tts_tokenizer_encoder_quantizer_v1",
        "num_quantizers": valid_num_quantizers,
        "semantic_quantizers": semantic_quantizers,
        "acoustic_quantizers": acoustic_quantizers,
        "codebook_size": codebook_size,
        "input_dim": input_dim,
        "codebook_dim": codebook_dim,
        "encode_downsample_rate": encode_downsample_rate,
        "notes": "Used by runtime to finish tokenizer_encoder_latent with native C++ RVQ nearest-neighbor encode.",
    }


def _write_embedding_table(path: Path, tensor: torch.Tensor, kind: int) -> Dict[str, Any]:
    rows = int(tensor.shape[0])
    dim = int(tensor.shape[1])
    with torch.no_grad(), path.open("wb") as f:
        f.write(b"Q3TSET1\0")
        f.write(struct.pack("<IIII", 1, kind, rows, dim))
        arr = tensor.detach().to(dtype=torch.float32, device="cpu").contiguous().numpy().astype("<f4", copy=False)
        f.write(arr.tobytes())
    return {"file": path.name, "rows": rows, "dim": dim, "kind": kind}


def _write_grouped_embedding_table(path: Path, tensors: List[torch.Tensor], kind: int) -> Dict[str, Any]:
    if not tensors:
        return {}
    groups = len(tensors)
    rows = int(tensors[0].shape[0])
    dim = int(tensors[0].shape[1])
    with torch.no_grad(), path.open("wb") as f:
        f.write(b"Q3TSEM1\0")
        f.write(struct.pack("<IIIII", 1, kind, groups, rows, dim))
        for tensor in tensors:
            if int(tensor.shape[0]) != rows or int(tensor.shape[1]) != dim:
                raise RuntimeError("Grouped embedding tensors have inconsistent shapes.")
            arr = tensor.detach().to(dtype=torch.float32, device="cpu").contiguous().numpy().astype("<f4", copy=False)
            f.write(arr.tobytes())
    return {"file": path.name, "groups": groups, "rows": rows, "dim": dim, "kind": kind}


def write_talker_embedding_assets(tts_model: Any, out_dir: Path) -> Dict[str, Any]:
    talker = tts_model.talker
    code_predictor = talker.code_predictor
    codec_embedding = talker.get_input_embeddings().weight
    text_embedding = talker.get_text_embeddings().weight
    code_predictor_embeddings = [emb.weight for emb in code_predictor.get_input_embeddings()]

    codec_meta = _write_embedding_table(out_dir / "talker_codec_embedding.bin", codec_embedding, 1)
    text_meta = _write_embedding_table(out_dir / "talker_text_embedding.bin", text_embedding, 2)
    cp_meta = _write_grouped_embedding_table(
        out_dir / "talker_code_predictor_codec_embeddings.bin",
        code_predictor_embeddings,
        3,
    )

    talker_cfg = tts_model.config.talker_config
    ids = {
        "tts_bos_token_id": int(tts_model.config.tts_bos_token_id),
        "tts_eos_token_id": int(tts_model.config.tts_eos_token_id),
        "tts_pad_token_id": int(tts_model.config.tts_pad_token_id),
        "codec_eos_token_id": int(talker_cfg.codec_eos_token_id),
        "codec_think_id": int(talker_cfg.codec_think_id),
        "codec_nothink_id": int(talker_cfg.codec_nothink_id),
        "codec_think_bos_id": int(talker_cfg.codec_think_bos_id),
        "codec_think_eos_id": int(talker_cfg.codec_think_eos_id),
        "codec_pad_id": int(talker_cfg.codec_pad_id),
        "codec_bos_id": int(talker_cfg.codec_bos_id),
    }

    return {
        "format": "q3tts_talker_embeddings_v1",
        "codec": codec_meta,
        "text": text_meta,
        "code_predictor": cp_meta,
        "ids": ids,
        "notes": "Raw lookup tables used by C++ deterministic prompt construction and subtalker/code-predictor scheduling.",
    }


def build_manifest(artifacts: List[ExportArtifact], model_path: str, tokenizer_path: str, dtype_name: str,
                   sample_rates: Dict[str, int], required_files: List[str], version: str, out_dir: Path) -> Path:
    manifest = {
        "manifest_version": "1.0",
        "model_type": "qwen3_tts",
        "version": version,
        "source": {
            "model_path": model_path,
            "tokenizer_path": tokenizer_path,
        },
        "dtype": dtype_name,
        "sample_rates": sample_rates,
        "required_files": required_files,
        "modules": [],
    }

    for art in artifacts:
        entry: Dict[str, Any] = {
            "name": art.name,
            "status": art.status,
            "version": art.version or version,
        }
        if art.param_file:
            entry["param"] = art.param_file
        if art.bin_file:
            entry["bin"] = art.bin_file
        if art.input_shapes:
            entry["inputs"] = art.input_shapes
        if art.output_shapes:
            entry["outputs"] = art.output_shapes
        if art.sample_rate is not None:
            entry["sample_rate_hz"] = art.sample_rate
        if art.required_files:
            entry["required_files"] = art.required_files
        if art.notes:
            entry["notes"] = art.notes
        if art.error:
            entry["error"] = art.error
        manifest["modules"].append(entry)

    path = out_dir / "qwen3_tts_ncnn_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def write_runtime_model_json(
    artifacts: List[ExportArtifact],
    model_path: str,
    tokenizer_path: str,
    dtype_name: str,
    sample_rates: Dict[str, int],
    version: str,
    out_dir: Path,
    speaker_encoder_frames: int,
    tokenizer_encoder_sample_count: int,
    profile_name: str,
) -> Path:
    successful = {art.name: art for art in artifacts if art.status == "success" and art.param_file and art.bin_file}
    params: Dict[str, Dict[str, str]] = {
        name: {"param": art.param_file or "", "bin": art.bin_file or ""}
        for name, art in successful.items()
        if name not in OPTIONAL_FULL_GRAPH_MODULES
    }

    tokenizer_entry: Dict[str, Any] = {
        "type": "byte_bpe",
        "additional_special_tokens": ["<|im_start|>", "<|im_end|>"],
    }
    tokenizer_root = Path(tokenizer_path)
    for tokenizer_config_path in (Path(model_path) / "tokenizer_config.json", tokenizer_root / "tokenizer_config.json"):
        if tokenizer_config_path.exists():
            tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
            if isinstance(tokenizer_config.get("additional_special_tokens"), list):
                tokenizer_entry["additional_special_tokens"] = tokenizer_config["additional_special_tokens"]
            if isinstance(tokenizer_config.get("added_tokens_decoder"), dict):
                tokenizer_entry["added_tokens_decoder"] = tokenizer_config["added_tokens_decoder"]
            break
    copied_tokenizer_dir = out_dir / "tokenizer"
    for src_name, dst_key in (("vocab.json", "vocab_file"), ("merges.txt", "merges_file")):
        src = tokenizer_root / src_name
        if not src.exists():
            src = Path(model_path) / src_name
        if src.exists():
            ensure_dir(copied_tokenizer_dir)
            dst = copied_tokenizer_dir / src_name
            shutil.copy2(src, dst)
            tokenizer_entry[dst_key] = str(Path("tokenizer") / src_name).replace("\\", "/")

    num_quantizers = 16
    tokenizer_decoder_window = 0
    talker_window = 0
    code_predictor_window = 0
    for art in artifacts:
        if art.name == "tokenizer_encoder" and art.output_shapes:
            for desc in art.output_shapes:
                if desc.get("name") == "audio_codes":
                    shape = desc.get("shape") or []
                    if len(shape) > 1 and isinstance(shape[1], int) and shape[1] > 0:
                        num_quantizers = shape[1]
        if art.name == "tokenizer_decoder_vocoder_tail" and art.input_shapes:
            for desc in art.input_shapes:
                shape = desc.get("shape") or []
                if len(shape) > 1 and isinstance(shape[1], int) and shape[1] > 0:
                    tokenizer_decoder_window = int(shape[1])
        if art.name.startswith("talker_decoder_layer_") and art.input_shapes:
            for desc in art.input_shapes:
                if desc.get("name") == "hidden_states":
                    shape = desc.get("shape") or []
                    if len(shape) > 1 and isinstance(shape[1], int) and shape[1] > 0:
                        talker_window = max(talker_window, int(shape[1]))
        if art.name.startswith("talker_code_predictor_layer_") and art.input_shapes:
            for desc in art.input_shapes:
                if desc.get("name") == "hidden_states":
                    shape = desc.get("shape") or []
                    if len(shape) > 1 and isinstance(shape[1], int) and shape[1] > 0:
                        code_predictor_window = max(code_predictor_window, int(shape[1]))

    sample_rate = int(sample_rates.get("target_hz", 24000))
    codebook_lookup_meta = out_dir / "tokenizer_decoder_codebook_lookup.json"
    encoder_quantizer_meta = out_dir / "tokenizer_encoder_quantizer.json"
    talker_embeddings_meta = out_dir / "talker_embeddings.json"
    codebook_lookup = codebook_lookup_meta.exists()
    encoder_quantizer = encoder_quantizer_meta.exists()
    talker_embed_present = talker_embeddings_meta.exists()
    setting = {
        "sample_rate": sample_rate,
        "channels": 1,
        "num_quantizers": num_quantizers,
        "tokenizer_decoder_window": tokenizer_decoder_window or 64,
        "talker_window": talker_window or 64,
        "code_predictor_window": code_predictor_window or 64,
        "speaker_encoder_frames": max(1, int(speaker_encoder_frames)),
        "tokenizer_encoder_sample_count": max(1, int(tokenizer_encoder_sample_count)),
        "tokenizer_encoder_downsample": 1920,
    }
    capabilities, unsupported_reason, native_frontend = _infer_qwen3_tts_capabilities(
        params=params,
        setting=setting,
        tokenizer_encoder_quantizer=encoder_quantizer,
        tokenizer_decoder_codebook_lookup=codebook_lookup,
        talker_embeddings=talker_embed_present,
    )
    _annotate_capability_profiles(capabilities, profile_name)
    profile_coverage = {
        "profiles": [_build_profile_coverage_entry(profile_name, setting, sample_rate)],
        "default_profile": profile_name,
    }
    runtime_json = {
        "type": "qwen3_tts",
        "model_type": "qwen3_tts",
        "capability_schema_version": "1.0",
        "version": version,
        "status": "complete" if capabilities.get("voice_clone", {}).get("status") == "ready" else "partial",
        "dtype": dtype_name,
        "source": {
            "model_path": model_path,
            "tokenizer_path": tokenizer_path,
            "manifest": "qwen3_tts_ncnn_manifest.json",
        },
        "setting": setting,
        "tokenizer": tokenizer_entry,
        "params": params,
        "modules": [
            {
                "name": art.name,
                "status": art.status,
                **({"param": art.param_file, "bin": art.bin_file} if art.param_file and art.bin_file else {}),
                **({"error": art.error} if art.error else {}),
            }
            for art in artifacts
        ],
        "capabilities": capabilities,
        "unsupported_reason": unsupported_reason,
        "native_frontend": native_frontend,
        "profile_coverage": profile_coverage,
    }
    profile_entry = {
        "name": profile_name,
        "setting": dict(runtime_json["setting"]),
        "params": dict(params),
        "modules": list(runtime_json["modules"]),
        "capabilities": [name for name, cap in capabilities.items() if cap.get("status") == "ready"],
        "limits": {
            "tokenizer_encoder_sample_count": runtime_json["setting"]["tokenizer_encoder_sample_count"],
            "tokenizer_encoder_downsample": runtime_json["setting"]["tokenizer_encoder_downsample"],
            "talker_window": runtime_json["setting"]["talker_window"],
            "tokenizer_decoder_window": runtime_json["setting"]["tokenizer_decoder_window"],
            "code_predictor_window": runtime_json["setting"]["code_predictor_window"],
        },
    }
    runtime_json["default_profile"] = profile_name
    runtime_json["profiles"] = [profile_entry]
    runtime_json["profile_coverage"] = profile_coverage

    if codebook_lookup_meta.exists():
        runtime_json["tokenizer_decoder_codebook_lookup"] = json.loads(codebook_lookup_meta.read_text(encoding="utf-8"))

    if encoder_quantizer_meta.exists():
        runtime_json["tokenizer_encoder_quantizer"] = json.loads(encoder_quantizer_meta.read_text(encoding="utf-8"))

    if talker_embeddings_meta.exists():
        runtime_json["talker_embeddings"] = json.loads(talker_embeddings_meta.read_text(encoding="utf-8"))

    path = out_dir / "model.json"
    path.write_text(json.dumps(runtime_json, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def module_shape_templates(
    tts_model: Any,
    tokenizer_model: Any,
    dtype: torch.dtype,
    talker_layer_count: int = 1,
    code_predictor_layer_count: int = 0,
    tokenizer_decoder_layer_count: int = 1,
    tokenizer_decoder_seq_len: int = 64,
    talker_seq_len: int = 64,
    code_predictor_seq_len: int = 64,
    speaker_encoder_frames: int = 300,
    tokenizer_encoder_sample_count: int = 24000,
) -> Dict[str, Dict[str, Any]]:
    # Use explicit constants for tokenizer path shape and model-provided dims for talker.
    talker = tts_model.talker
    num_q = int(tokenizer_model.encoder_valid_num_quantizers)
    talker_hidden = int(talker.config.hidden_size)
    talker_text_hidden = int(talker.config.text_hidden_size)
    talker_vocab = int(talker.config.vocab_size)
    talker_head_dim = int(getattr(talker.config, "head_dim", talker_hidden // int(talker.config.num_attention_heads)))
    code_predictor = talker.code_predictor
    code_predictor_hidden = int(code_predictor.config.hidden_size)
    code_predictor_vocab = int(code_predictor.config.vocab_size)
    code_predictor_head_dim = int(
        getattr(
            code_predictor.config,
            "head_dim",
            code_predictor_hidden // int(code_predictor.config.num_attention_heads),
        )
    )
    code_predictor_heads = int(code_predictor.config.num_code_groups) - 1
    tokenizer_encoder_hidden = int(tokenizer_model.encoder.config.hidden_size)
    tokenizer_encoder_sample_count = max(1, int(tokenizer_encoder_sample_count))
    tokenizer_encoder_frames = max(
        1,
        (tokenizer_encoder_sample_count + int(tokenizer_model.encode_downsample_rate) - 1)
        // int(tokenizer_model.encode_downsample_rate),
    )

    input_hz = int(tokenizer_model.get_input_sample_rate())
    output_hz = int(tokenizer_model.get_output_sample_rate())
    tokenizer_decoder = tokenizer_model.decoder.pre_transformer
    tokenizer_decoder_hidden = int(tokenizer_decoder.config.hidden_size)
    tokenizer_decoder_latent = int(tokenizer_decoder.config.latent_dim)
    tokenizer_decoder_codebook = int(tokenizer_decoder.config.codebook_dim)
    tokenizer_decoder_head_dim = int(
        getattr(
            tokenizer_decoder.config,
            "head_dim",
            tokenizer_decoder_hidden // int(tokenizer_decoder.config.num_attention_heads),
        )
    )
    tokenizer_decoder_seq_len = max(1, int(tokenizer_decoder_seq_len))
    tokenizer_decoder_tail_seq_len = tokenizer_decoder_seq_len
    tokenizer_decoder_total_upsample = int(tokenizer_model.decoder.total_upsample)
    talker_seq_len = max(1, int(talker_seq_len))
    code_predictor_seq_len = max(1, int(code_predictor_seq_len))
    dt = dtype_token(dtype)

    templates = {
        "tokenizer_encoder": {
            "sample_rate": input_hz,
            "inputs": [
                tensor_desc("input_values", [1, tokenizer_encoder_sample_count], dt),
                tensor_desc("padding_mask", [1, tokenizer_encoder_sample_count], "i64"),
            ],
            "outputs": [
                tensor_desc("audio_codes", [1, num_q, -1], "i64"),
                tensor_desc("lengths", [1], "i64"),
            ],
        },
        "tokenizer_encoder_latent": {
            "sample_rate": input_hz,
            "inputs": [
                tensor_desc("input_values", [1, tokenizer_encoder_sample_count], dt),
                tensor_desc("padding_mask", [1, tokenizer_encoder_sample_count], "i64"),
            ],
            "outputs": [
                tensor_desc("latent", [1, tokenizer_encoder_hidden, tokenizer_encoder_frames], dt),
                tensor_desc("lengths", [1], "i64"),
            ],
        },
        "tokenizer_decoder": {
            "sample_rate": output_hz,
            "inputs": [
                tensor_desc("audio_codes", [1, num_q, -1], "i64"),
            ],
            "outputs": [
                tensor_desc("waveform", [1, -1], dt),
            ],
        },
        "tokenizer_decoder_front": {
            "inputs": [
                tensor_desc("audio_codes", [1, num_q, tokenizer_decoder_seq_len], "i64"),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, tokenizer_decoder_seq_len, tokenizer_decoder_latent], dt),
            ],
        },
        "tokenizer_decoder_preconv": {
            "inputs": [
                tensor_desc("quantized", [1, tokenizer_decoder_codebook, tokenizer_decoder_seq_len], dt),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, tokenizer_decoder_seq_len, tokenizer_decoder_latent], dt),
            ],
        },
        "tokenizer_decoder_input_proj": {
            "inputs": [
                tensor_desc("hidden_states", [1, tokenizer_decoder_seq_len, tokenizer_decoder_latent], dt),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, tokenizer_decoder_seq_len, tokenizer_decoder_hidden], dt),
            ],
        },
        "tokenizer_decoder_final_norm": {
            "inputs": [
                tensor_desc("hidden_states", [1, tokenizer_decoder_seq_len, tokenizer_decoder_hidden], dt),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, tokenizer_decoder_seq_len, tokenizer_decoder_hidden], dt),
            ],
        },
        "tokenizer_decoder_output_proj": {
            "inputs": [
                tensor_desc("hidden_states", [1, tokenizer_decoder_seq_len, tokenizer_decoder_hidden], dt),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, tokenizer_decoder_seq_len, tokenizer_decoder_latent], dt),
            ],
        },
        "tokenizer_decoder_vocoder_tail": {
            "sample_rate": output_hz,
            "inputs": [
                tensor_desc("hidden_states", [1, tokenizer_decoder_tail_seq_len, tokenizer_decoder_latent], dt),
            ],
            "outputs": [
                tensor_desc("waveform", [1, tokenizer_decoder_tail_seq_len * tokenizer_decoder_total_upsample], dt),
            ],
        },
        "talker_backbone": {
            "inputs": [
                tensor_desc("inputs_embeds", [1, talker_seq_len, talker_hidden], dt),
                tensor_desc("attention_mask", [1, talker_seq_len], "i64"),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, talker_seq_len, talker_hidden], dt),
            ],
        },
        "talker_final_norm": {
            "inputs": [
                tensor_desc("hidden_states", [1, talker_seq_len, talker_hidden], dt),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, talker_seq_len, talker_hidden], dt),
            ],
        },
        "talker_text_projection": {
            "inputs": [
                tensor_desc("text_hidden_states", [1, talker_seq_len, talker_text_hidden], dt),
            ],
            "outputs": [
                tensor_desc("projected_hidden", [1, talker_seq_len, talker_hidden], dt),
            ],
        },
        "talker_codec_head": {
            "inputs": [
                tensor_desc("hidden_states", [1, talker_seq_len, talker_hidden], dt),
            ],
            "outputs": [
                tensor_desc("logits", [1, talker_seq_len, talker_vocab], dt),
            ],
        },
        "talker_code_predictor_final_norm": {
            "inputs": [
                tensor_desc("hidden_states", [1, code_predictor_seq_len, code_predictor_hidden], dt),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, code_predictor_seq_len, code_predictor_hidden], dt),
            ],
        },
    }

    for layer_idx in range(max(0, talker_layer_count)):
        templates[talker_decoder_layer_name(layer_idx)] = {
            "inputs": [
                tensor_desc("hidden_states", [1, talker_seq_len, talker_hidden], dt),
                tensor_desc("attention_mask", [1, 1, talker_seq_len, talker_seq_len], dt),
                tensor_desc("cos", [1, 1, talker_seq_len, talker_head_dim], dt),
                tensor_desc("sin", [1, 1, talker_seq_len, talker_head_dim], dt),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, talker_seq_len, talker_hidden], dt),
            ],
        }

    for layer_idx in range(max(0, code_predictor_layer_count)):
        templates[talker_code_predictor_layer_name(layer_idx)] = {
            "inputs": [
                tensor_desc("hidden_states", [1, code_predictor_seq_len, code_predictor_hidden], dt),
                tensor_desc("attention_mask", [1, 1, code_predictor_seq_len, code_predictor_seq_len], dt),
                tensor_desc("cos", [1, 1, code_predictor_seq_len, code_predictor_head_dim], dt),
                tensor_desc("sin", [1, 1, code_predictor_seq_len, code_predictor_head_dim], dt),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, code_predictor_seq_len, code_predictor_hidden], dt),
            ],
        }

    for head_idx in range(max(0, code_predictor_heads)):
        templates[talker_code_predictor_head_name(head_idx)] = {
            "inputs": [
                tensor_desc("hidden_states", [1, code_predictor_seq_len, code_predictor_hidden], dt),
            ],
            "outputs": [
                tensor_desc("logits", [1, code_predictor_seq_len, code_predictor_vocab], dt),
            ],
        }

    for layer_idx in range(max(0, tokenizer_decoder_layer_count)):
        templates[tokenizer_decoder_layer_name(layer_idx)] = {
            "inputs": [
                tensor_desc("hidden_states", [1, tokenizer_decoder_seq_len, tokenizer_decoder_hidden], dt),
                tensor_desc("attention_mask", [1, 1, tokenizer_decoder_seq_len, tokenizer_decoder_seq_len], dt),
                tensor_desc("cos", [1, 1, tokenizer_decoder_seq_len, tokenizer_decoder_head_dim], dt),
                tensor_desc("sin", [1, 1, tokenizer_decoder_seq_len, tokenizer_decoder_head_dim], dt),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, tokenizer_decoder_seq_len, tokenizer_decoder_hidden], dt),
            ],
        }

    if tts_model.speaker_encoder is not None:
        spk_dim = int(tts_model.speaker_encoder.fc.out_channels)
        templates["speaker_encoder"] = {
            "inputs": [
                tensor_desc("mel", [1, max(1, int(speaker_encoder_frames)), 128], dt),
            ],
            "outputs": [
                tensor_desc("speaker_embedding", [1, spk_dim], dt),
            ],
        }

    return templates


def module_shape_templates_stub() -> Dict[str, Dict[str, Any]]:
    # fallback for dry-run when models are not loaded
    return {
        "tokenizer_encoder": {
            "sample_rate": 24000,
            "inputs": [
                tensor_desc("input_values", [1, 24000], "f32"),
                tensor_desc("padding_mask", [1, 24000], "i64"),
            ],
            "outputs": [
                tensor_desc("audio_codes", [1, 16, -1], "i64"),
                tensor_desc("lengths", [1], "i64"),
            ],
        },
        "tokenizer_encoder_latent": {
            "sample_rate": 24000,
            "inputs": [
                tensor_desc("input_values", [1, 24000], "f32"),
                tensor_desc("padding_mask", [1, 24000], "i64"),
            ],
            "outputs": [
                tensor_desc("latent", [1, 512, 13], "f32"),
                tensor_desc("lengths", [1], "i64"),
            ],
        },
        "tokenizer_decoder": {
            "sample_rate": 24000,
            "inputs": [
                tensor_desc("audio_codes", [1, 16, -1], "i64"),
            ],
            "outputs": [
                tensor_desc("waveform", [1, -1], "f32"),
            ],
        },
        "tokenizer_decoder_front": {
            "inputs": [
                tensor_desc("audio_codes", [1, 16, 64], "i64"),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, 64, 1024], "f32"),
            ],
        },
        "tokenizer_decoder_preconv": {
            "inputs": [
                tensor_desc("quantized", [1, 512, 64], "f32"),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, 64, 1024], "f32"),
            ],
        },
        "tokenizer_decoder_input_proj": {
            "inputs": [
                tensor_desc("hidden_states", [1, 64, 1024], "f32"),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, 64, 512], "f32"),
            ],
        },
        "tokenizer_decoder_layer_00": {
            "inputs": [
                tensor_desc("hidden_states", [1, 64, 512], "f32"),
                tensor_desc("attention_mask", [1, 1, 64, 64], "f32"),
                tensor_desc("cos", [1, 1, 64, 64], "f32"),
                tensor_desc("sin", [1, 1, 64, 64], "f32"),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, 64, 512], "f32"),
            ],
        },
        "tokenizer_decoder_final_norm": {
            "inputs": [
                tensor_desc("hidden_states", [1, 64, 512], "f32"),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, 64, 512], "f32"),
            ],
        },
        "tokenizer_decoder_output_proj": {
            "inputs": [
                tensor_desc("hidden_states", [1, 64, 512], "f32"),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, 64, 1024], "f32"),
            ],
        },
        "tokenizer_decoder_vocoder_tail": {
            "sample_rate": 24000,
            "inputs": [
                tensor_desc("hidden_states", [1, 64, 1024], "f32"),
            ],
            "outputs": [
                tensor_desc("waveform", [1, 122880], "f32"),
            ],
        },
        "talker_backbone": {
            "inputs": [
                tensor_desc("inputs_embeds", [1, 64, 1024], "f32"),
                tensor_desc("attention_mask", [1, 64], "i64"),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, 64, 1024], "f32"),
            ],
        },
        "talker_decoder_layer_00": {
            "inputs": [
                tensor_desc("hidden_states", [1, 64, 1024], "f32"),
                tensor_desc("attention_mask", [1, 1, 64, 64], "f32"),
                tensor_desc("cos", [1, 1, 64, 128], "f32"),
                tensor_desc("sin", [1, 1, 64, 128], "f32"),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, 64, 1024], "f32"),
            ],
        },
        "talker_final_norm": {
            "inputs": [
                tensor_desc("hidden_states", [1, 64, 1024], "f32"),
            ],
            "outputs": [
                tensor_desc("hidden_states", [1, 64, 1024], "f32"),
            ],
        },
        "talker_text_projection": {
            "inputs": [
                tensor_desc("text_hidden_states", [1, 64, 2048], "f32"),
            ],
            "outputs": [
                tensor_desc("projected_hidden", [1, 64, 1024], "f32"),
            ],
        },
        "talker_codec_head": {
            "inputs": [
                tensor_desc("hidden_states", [1, 64, 1024], "f32"),
            ],
            "outputs": [
                tensor_desc("logits", [1, 64, 3072], "f32"),
            ],
        },
        "speaker_encoder": {
            "inputs": [
                tensor_desc("mel", [1, 300, 128], "f32"),
            ],
            "outputs": [
                tensor_desc("speaker_embedding", [1, 1024], "f32"),
            ],
        },
    }


def build_example_inputs(
    name: str,
    tokenizer_model: Any,
    tts_model: Any,
    dtype: torch.dtype,
    tokenizer_decoder_seq_len: int = 64,
    talker_seq_len: int = 64,
    code_predictor_seq_len: int = 64,
    speaker_encoder_frames: int = 300,
    tokenizer_encoder_sample_count: int = 24000,
) -> Tuple[Any, ...]:
    tokenizer_decoder_seq_len = max(1, int(tokenizer_decoder_seq_len))
    talker_seq_len = max(1, int(talker_seq_len))
    code_predictor_seq_len = max(1, int(code_predictor_seq_len))
    if name == "tokenizer_encoder" or name == "tokenizer_encoder_latent":
        device = next(tokenizer_model.parameters()).device
        samples = max(1, int(tokenizer_encoder_sample_count))
        return (
            torch.randn(1, samples, dtype=dtype, device=device),
            torch.ones(1, samples, dtype=torch.long, device=device),
        )
    if name == "tokenizer_decoder":
        device = next(tokenizer_model.parameters()).device
        q = int(tokenizer_model.encoder_valid_num_quantizers)
        return (torch.randint(0, 1024, (1, q, 128), dtype=torch.long, device=device),)
    if name == "tokenizer_decoder_front":
        device = next(tokenizer_model.parameters()).device
        q = int(tokenizer_model.encoder_valid_num_quantizers)
        vocab = int(tokenizer_model.decoder.config.codebook_size)
        return (torch.randint(0, vocab, (1, q, tokenizer_decoder_seq_len), dtype=torch.long, device=device),)
    if name == "tokenizer_decoder_preconv":
        device = next(tokenizer_model.parameters()).device
        h = int(tokenizer_model.decoder.config.codebook_dim)
        return (torch.randn(1, h, tokenizer_decoder_seq_len, dtype=dtype, device=device),)
    if name == "tokenizer_decoder_input_proj":
        device = next(tokenizer_model.parameters()).device
        h = int(tokenizer_model.decoder.pre_transformer.config.latent_dim)
        return (torch.randn(1, tokenizer_decoder_seq_len, h, dtype=dtype, device=device),)
    if name.startswith("tokenizer_decoder_layer_"):
        device = next(tokenizer_model.parameters()).device
        h = int(tokenizer_model.decoder.pre_transformer.config.hidden_size)
        hidden_states = torch.randn(1, tokenizer_decoder_seq_len, h, dtype=dtype, device=device)
        attention_mask = build_talker_causal_mask(tokenizer_decoder_seq_len, dtype, device)
        cos, sin = build_tokenizer_decoder_rotary_inputs(tokenizer_model, hidden_states)
        return hidden_states, attention_mask, cos, sin
    if name == "tokenizer_decoder_final_norm":
        device = next(tokenizer_model.parameters()).device
        h = int(tokenizer_model.decoder.pre_transformer.config.hidden_size)
        return (torch.randn(1, tokenizer_decoder_seq_len, h, dtype=dtype, device=device),)
    if name == "tokenizer_decoder_output_proj":
        device = next(tokenizer_model.parameters()).device
        h = int(tokenizer_model.decoder.pre_transformer.config.hidden_size)
        return (torch.randn(1, tokenizer_decoder_seq_len, h, dtype=dtype, device=device),)
    if name == "tokenizer_decoder_vocoder_tail":
        device = next(tokenizer_model.parameters()).device
        h = int(tokenizer_model.decoder.pre_transformer.config.latent_dim)
        return (torch.randn(1, tokenizer_decoder_seq_len, h, dtype=dtype, device=device),)
    if name == "talker_backbone":
        device = next(tts_model.parameters()).device
        h = int(tts_model.talker.config.hidden_size)
        return (
            torch.randn(1, talker_seq_len, h, dtype=dtype, device=device),
            torch.ones(1, talker_seq_len, dtype=torch.long, device=device),
        )
    if name.startswith("talker_decoder_layer_"):
        device = next(tts_model.parameters()).device
        h = int(tts_model.talker.config.hidden_size)
        hidden_states = torch.randn(1, talker_seq_len, h, dtype=dtype, device=device)
        attention_mask = build_talker_causal_mask(talker_seq_len, dtype, device)
        cos, sin = build_talker_rotary_inputs(tts_model, hidden_states)
        return hidden_states, attention_mask, cos, sin
    if name == "talker_final_norm":
        device = next(tts_model.parameters()).device
        h = int(tts_model.talker.config.hidden_size)
        return (torch.randn(1, talker_seq_len, h, dtype=dtype, device=device),)
    if name == "talker_text_projection":
        device = next(tts_model.parameters()).device
        h = int(tts_model.talker.config.text_hidden_size)
        return (torch.randn(1, talker_seq_len, h, dtype=dtype, device=device),)
    if name == "talker_codec_head":
        device = next(tts_model.parameters()).device
        h = int(tts_model.talker.config.hidden_size)
        return (torch.randn(1, talker_seq_len, h, dtype=dtype, device=device),)
    if name.startswith("talker_code_predictor_layer_"):
        device = next(tts_model.parameters()).device
        h = int(tts_model.talker.code_predictor.config.hidden_size)
        hidden_states = torch.randn(1, code_predictor_seq_len, h, dtype=dtype, device=device)
        attention_mask = build_talker_causal_mask(code_predictor_seq_len, dtype, device)
        cos, sin = build_talker_code_predictor_rotary_inputs(tts_model, hidden_states)
        return hidden_states, attention_mask, cos, sin
    if name == "talker_code_predictor_final_norm":
        device = next(tts_model.parameters()).device
        h = int(tts_model.talker.code_predictor.config.hidden_size)
        return (torch.randn(1, code_predictor_seq_len, h, dtype=dtype, device=device),)
    if name.startswith("talker_code_predictor_head_"):
        device = next(tts_model.parameters()).device
        h = int(tts_model.talker.code_predictor.config.hidden_size)
        return (torch.randn(1, code_predictor_seq_len, h, dtype=dtype, device=device),)
    if name == "speaker_encoder":
        device = next(tts_model.parameters()).device
        frames = max(1, int(speaker_encoder_frames))
        return (torch.randn(1, frames, 128, dtype=dtype, device=device),)
    raise ValueError(f"Unknown module name: {name}")


def parse_module_filter(value: str) -> Optional[Set[str]]:
    names = {part.strip() for part in value.split(",") if part.strip()}
    if not names or "all" in names:
        return None
    return names


def build_export_plan(
    model_path: str,
    tokenizer_path: str,
    pnnx_path: str,
    dry_run: bool,
    dtype: torch.dtype,
    version: str,
    out_dir: Path,
    reqs: Dict[str, RequirementInfo],
    talker_layer_count: int,
    code_predictor_layer_count: int,
    tokenizer_decoder_layer_count: int,
    tokenizer_decoder_seq_len: int,
    talker_seq_len: int,
    code_predictor_seq_len: int,
    speaker_encoder_frames: int,
    tokenizer_encoder_sample_count: int,
    export_talker_embeddings: bool,
    selected_modules: Optional[Set[str]],
) -> List[ExportArtifact]:
    required_missing = collect_missing_files(reqs)

    if dry_run:
        templates = module_shape_templates_stub()
        plans: List[ExportArtifact] = []
        for name, meta in templates.items():
            if selected_modules is not None and name not in selected_modules:
                continue
            plans.append(
                ExportArtifact(
                    name=name,
                    status="dry-run",
                    input_shapes=meta["inputs"],
                    output_shapes=meta["outputs"],
                    sample_rate=meta.get("sample_rate"),
                    version=version,
                    notes="Dry-run mode: no torch/pnnx execution. Add local weight files and rerun without --dry-run.",
                    required_files=required_missing,
                )
            )
        return plans

    pnnx_exec = find_exec(pnnx_path)
    if pnnx_exec is None:
        raise RuntimeError(
            f"Cannot find pnnx executable: {pnnx_path}. "
            "Pass a valid path with --pnnx-path or make sure pnnx is in PATH."
        )
    if not TORCH_AVAILABLE:
        raise RuntimeError("torch is required for real export. Install torch or rerun with --dry-run.")
    verify_pnnx_health(pnnx_exec)

    # Import model classes only when we are doing real export.
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
    from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer

    tokenizer = Qwen3TTSTokenizer.from_pretrained(
        tokenizer_path,
        dtype=dtype,
        attn_implementation="eager",
    )
    tts_wrapper = Qwen3TTSModel.from_pretrained(
        model_path,
        dtype=dtype,
        attn_implementation="eager",
    )
    tts_model = tts_wrapper.model

    tokenizer_type = None
    try:
        tokenizer_type = tokenizer.get_model_type()
    except Exception:
        tokenizer_type = "unknown"
    if tokenizer_type != "qwen3_tts_tokenizer_12hz":
        raise RuntimeError(
            f"Unsupported tokenizer type: {tokenizer_type}. "
            "This script is a first-stage 12Hz-only scaffold. "
            "Please use a 12Hz tokenizer."
        )

    tokenizer.model = tokenizer.model.to(dtype=dtype).eval()
    tts_model = tts_model.to(dtype=dtype).eval()

    effective_talker_layer_count = min(max(0, talker_layer_count), int(tts_model.talker.config.num_hidden_layers))
    effective_code_predictor_layer_count = min(
        max(0, code_predictor_layer_count),
        int(tts_model.talker.code_predictor.config.num_hidden_layers),
    )
    effective_tokenizer_decoder_layer_count = min(
        max(0, tokenizer_decoder_layer_count),
        int(tokenizer.model.decoder.pre_transformer.config.num_hidden_layers),
    )
    templates = module_shape_templates(
        tts_model,
        tokenizer.model,
        dtype,
        effective_talker_layer_count,
        effective_code_predictor_layer_count,
        effective_tokenizer_decoder_layer_count,
        tokenizer_decoder_seq_len,
        talker_seq_len,
        code_predictor_seq_len,
        speaker_encoder_frames,
        tokenizer_encoder_sample_count,
    )
    codebook_meta = write_tokenizer_decoder_codebook_assets(tokenizer.model, out_dir)
    if codebook_meta:
        (out_dir / "tokenizer_decoder_codebook_lookup.json").write_text(
            json.dumps(codebook_meta, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    encoder_quantizer_meta = write_tokenizer_encoder_quantizer_assets(tokenizer.model, out_dir)
    if encoder_quantizer_meta:
        (out_dir / "tokenizer_encoder_quantizer.json").write_text(
            json.dumps(encoder_quantizer_meta, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if export_talker_embeddings:
        talker_embeddings_meta = write_talker_embedding_assets(tts_model, out_dir)
        if talker_embeddings_meta:
            (out_dir / "talker_embeddings.json").write_text(
                json.dumps(talker_embeddings_meta, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
    plans: List[ExportArtifact] = []

    def enabled(module_name: str) -> bool:
        return selected_modules is None or module_name in selected_modules

    def example(module_name: str) -> Tuple[Any, ...]:
        return build_example_inputs(
            module_name,
            tokenizer.model,
            tts_model,
            dtype,
            tokenizer_decoder_seq_len,
            talker_seq_len,
            code_predictor_seq_len,
            speaker_encoder_frames,
            tokenizer_encoder_sample_count,
        )

    if enabled("tokenizer_encoder"):
        enc = TokenizerEncoderExport(tokenizer.model)
        plans.append(
            trace_and_export(
                "tokenizer_encoder",
                enc,
                example("tokenizer_encoder"),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates["tokenizer_encoder"]["inputs"],
                templates["tokenizer_encoder"]["outputs"],
                templates["tokenizer_encoder"].get("sample_rate"),
            )
        )

    if enabled("tokenizer_encoder_latent"):
        enc_latent = TokenizerEncoderLatentExport(tokenizer.model)
        plans.append(
            trace_and_export(
                "tokenizer_encoder_latent",
                enc_latent,
                example("tokenizer_encoder_latent"),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates["tokenizer_encoder_latent"]["inputs"],
                templates["tokenizer_encoder_latent"]["outputs"],
                templates["tokenizer_encoder_latent"].get("sample_rate"),
            )
        )

    if enabled("tokenizer_decoder"):
        dec = TokenizerDecoderExport(tokenizer.model.decoder)
        plans.append(
            trace_and_export(
                "tokenizer_decoder",
                dec,
                example("tokenizer_decoder"),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates["tokenizer_decoder"]["inputs"],
                templates["tokenizer_decoder"]["outputs"],
                templates["tokenizer_decoder"].get("sample_rate"),
            )
        )

    if enabled("tokenizer_decoder_front"):
        tok_front = TokenizerDecoderFrontExport(tokenizer.model.decoder)
        plans.append(
            trace_and_export(
                "tokenizer_decoder_front",
                tok_front,
                example("tokenizer_decoder_front"),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates["tokenizer_decoder_front"]["inputs"],
                templates["tokenizer_decoder_front"]["outputs"],
                templates["tokenizer_decoder_front"].get("sample_rate"),
            )
        )

    if enabled("tokenizer_decoder_preconv"):
        tok_preconv = TokenizerDecoderPreConvExport(tokenizer.model.decoder)
        plans.append(
            trace_and_export(
                "tokenizer_decoder_preconv",
                tok_preconv,
                example("tokenizer_decoder_preconv"),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates["tokenizer_decoder_preconv"]["inputs"],
                templates["tokenizer_decoder_preconv"]["outputs"],
                templates["tokenizer_decoder_preconv"].get("sample_rate"),
            )
        )

    if enabled("tokenizer_decoder_input_proj"):
        tok_input_proj = TokenizerDecoderInputProjExport(tokenizer.model.decoder.pre_transformer)
        plans.append(
            trace_and_export(
                "tokenizer_decoder_input_proj",
                tok_input_proj,
                example("tokenizer_decoder_input_proj"),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates["tokenizer_decoder_input_proj"]["inputs"],
                templates["tokenizer_decoder_input_proj"]["outputs"],
                templates["tokenizer_decoder_input_proj"].get("sample_rate"),
            )
        )

    for layer_idx in range(effective_tokenizer_decoder_layer_count):
        layer_name = tokenizer_decoder_layer_name(layer_idx)
        if not enabled(layer_name):
            continue
        layer = TokenizerDecoderTransformerLayerExport(tokenizer.model.decoder.pre_transformer.layers[layer_idx])
        plans.append(
            trace_and_export(
                layer_name,
                layer,
                example(layer_name),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates[layer_name]["inputs"],
                templates[layer_name]["outputs"],
                None,
            )
        )

    if enabled("tokenizer_decoder_final_norm"):
        tok_norm = TokenizerDecoderFinalNormExport(tokenizer.model.decoder.pre_transformer.norm)
        plans.append(
            trace_and_export(
                "tokenizer_decoder_final_norm",
                tok_norm,
                example("tokenizer_decoder_final_norm"),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates["tokenizer_decoder_final_norm"]["inputs"],
                templates["tokenizer_decoder_final_norm"]["outputs"],
                None,
            )
        )

    if enabled("tokenizer_decoder_output_proj"):
        tok_output_proj = TokenizerDecoderOutputProjExport(tokenizer.model.decoder.pre_transformer)
        plans.append(
            trace_and_export(
                "tokenizer_decoder_output_proj",
                tok_output_proj,
                example("tokenizer_decoder_output_proj"),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates["tokenizer_decoder_output_proj"]["inputs"],
                templates["tokenizer_decoder_output_proj"]["outputs"],
                templates["tokenizer_decoder_output_proj"].get("sample_rate"),
            )
        )

    if enabled("tokenizer_decoder_vocoder_tail"):
        tok_vocoder_tail = TokenizerDecoderVocoderTailExport(tokenizer.model.decoder)
        plans.append(
            trace_and_export(
                "tokenizer_decoder_vocoder_tail",
                tok_vocoder_tail,
                example("tokenizer_decoder_vocoder_tail"),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates["tokenizer_decoder_vocoder_tail"]["inputs"],
                templates["tokenizer_decoder_vocoder_tail"]["outputs"],
                templates["tokenizer_decoder_vocoder_tail"].get("sample_rate"),
            )
        )

    if enabled("talker_backbone"):
        tb = TalkerBackboneExport(tts_model.talker)
        plans.append(
            trace_and_export(
                "talker_backbone",
                tb,
                example("talker_backbone"),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates["talker_backbone"]["inputs"],
                templates["talker_backbone"]["outputs"],
                None,
            )
        )

    for layer_idx in range(effective_talker_layer_count):
        layer_name = talker_decoder_layer_name(layer_idx)
        if not enabled(layer_name):
            continue
        layer = TalkerDecoderLayerExport(tts_model.talker.model.layers[layer_idx])
        plans.append(
            trace_and_export(
                layer_name,
                layer,
                example(layer_name),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates[layer_name]["inputs"],
                templates[layer_name]["outputs"],
                None,
            )
        )

    if enabled("talker_final_norm"):
        norm = TalkerFinalNormExport(tts_model.talker.model.norm)
        plans.append(
            trace_and_export(
                "talker_final_norm",
                norm,
                example("talker_final_norm"),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates["talker_final_norm"]["inputs"],
                templates["talker_final_norm"]["outputs"],
                None,
            )
        )

    if enabled("talker_text_projection"):
        tp = TalkerTextProjectionExport(tts_model.talker)
        plans.append(
            trace_and_export(
                "talker_text_projection",
                tp,
                example("talker_text_projection"),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates["talker_text_projection"]["inputs"],
                templates["talker_text_projection"]["outputs"],
                None,
            )
        )

    if enabled("talker_codec_head"):
        lm = TalkerHeadExport(tts_model.talker)
        plans.append(
            trace_and_export(
                "talker_codec_head",
                lm,
                example("talker_codec_head"),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates["talker_codec_head"]["inputs"],
                templates["talker_codec_head"]["outputs"],
                None,
            )
        )

    for layer_idx in range(effective_code_predictor_layer_count):
        layer_name = talker_code_predictor_layer_name(layer_idx)
        if not enabled(layer_name):
            continue
        layer = TalkerDecoderLayerExport(tts_model.talker.code_predictor.model.layers[layer_idx])
        plans.append(
            trace_and_export(
                layer_name,
                layer,
                example(layer_name),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates[layer_name]["inputs"],
                templates[layer_name]["outputs"],
                None,
            )
        )

    if effective_code_predictor_layer_count > 0 and enabled("talker_code_predictor_final_norm"):
        cp_norm = TalkerFinalNormExport(tts_model.talker.code_predictor.model.norm)
        plans.append(
            trace_and_export(
                "talker_code_predictor_final_norm",
                cp_norm,
                example("talker_code_predictor_final_norm"),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates["talker_code_predictor_final_norm"]["inputs"],
                templates["talker_code_predictor_final_norm"]["outputs"],
                None,
            )
        )

    if effective_code_predictor_layer_count > 0:
        for head_idx, head in enumerate(tts_model.talker.code_predictor.get_output_embeddings()):
            head_name = talker_code_predictor_head_name(head_idx)
            if not enabled(head_name):
                continue
            plans.append(
                trace_and_export(
                    head_name,
                    LinearHeadExport(head),
                    example(head_name),
                    out_dir,
                    pnnx_exec,
                    dtype,
                    version,
                    templates[head_name]["inputs"],
                    templates[head_name]["outputs"],
                    None,
                )
            )

    if tts_model.speaker_encoder is not None and enabled("speaker_encoder"):
        spk = SpeakerEncoderExport(tts_model.speaker_encoder)
        plans.append(
            trace_and_export(
                "speaker_encoder",
                spk,
                example("speaker_encoder"),
                out_dir,
                pnnx_exec,
                dtype,
                version,
                templates["speaker_encoder"]["inputs"],
                templates["speaker_encoder"]["outputs"],
                None,
            )
        )

    return plans


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen3-TTS first-stage pnnx conversion scaffold.")
    parser.add_argument(
        "--model-path",
        default="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        help="HF model id or local model directory.",
    )
    parser.add_argument(
        "--tokenizer-path",
        default="Qwen/Qwen3-TTS-Tokenizer-12Hz",
        help="HF tokenizer id or local tokenizer directory.",
    )
    parser.add_argument(
        "--out-dir",
        default="./build/qwen3_tts_export",
        help="Output directory for the exported ncnn package; the directory name itself is arbitrary.",
    )
    parser.add_argument(
        "--dtype",
        choices=["fp16", "fp32"],
        default="fp16",
        help="Use fp16 or fp32 when tracing/converting.",
    )
    parser.add_argument(
        "--pnnx-path",
        default="pnnx",
        help="Path to pnnx executable.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print dependency checks and write manifest scaffold.",
    )
    parser.add_argument(
        "--modules",
        default="all",
        help="Comma-separated module names to export, or 'all'. Example: --modules speaker_encoder.",
    )
    parser.add_argument(
        "--version-tag",
        default="qwen3_tts_stage1_v1",
        help="Manifest version tag.",
    )
    parser.add_argument(
        "--profile-name",
        default="default",
        help="Runtime profile name stored in model.json profiles[].",
    )
    parser.add_argument(
        "--talker-layer-count",
        type=int,
        default=1,
        help="Number of talker decoder layers to export as explicit-mask layer modules.",
    )
    parser.add_argument(
        "--code-predictor-layer-count",
        type=int,
        default=0,
        help="Number of talker code-predictor decoder layers to export as explicit-mask layer modules.",
    )
    parser.add_argument(
        "--tokenizer-decoder-layer-count",
        type=int,
        default=1,
        help="Number of tokenizer decoder transformer layers to export as explicit-mask layer modules.",
    )
    parser.add_argument(
        "--tokenizer-decoder-seq-len",
        type=int,
        default=128,
        help="Sequence length used for tokenizer decoder split exports, including vocoder tail.",
    )
    parser.add_argument(
        "--talker-seq-len",
        type=int,
        default=110,
        help="Sequence length used for talker backbone/layer/head split exports.",
    )
    parser.add_argument(
        "--code-predictor-seq-len",
        type=int,
        default=2,
        help="Sequence length used for talker code-predictor layer/head split exports.",
    )
    parser.add_argument(
        "--speaker-encoder-frames",
        type=int,
        default=300,
        help="Mel frame length used for speaker_encoder export. pnnx currently specializes pooling Tile ops to this value.",
    )
    parser.add_argument(
        "--tokenizer-encoder-sample-count",
        type=int,
        default=24000,
        help="Sample count used for tokenizer_encoder/tokenizer_encoder_latent exports.",
    )
    parser.add_argument(
        "--export-talker-embeddings",
        action="store_true",
        help="Write raw talker/text/code-predictor embedding lookup assets for C++ deterministic generation.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dtype = dtype_from_name(args.dtype)
    out_dir = Path(args.out_dir).resolve()
    ensure_dir(out_dir)

    reqs = collect_requirements(args.model_path, args.tokenizer_path)
    print_requirements(reqs, args.model_path, args.tokenizer_path)

    append_qwen3_tts_path()

    try:
        artifacts = build_export_plan(
            model_path=args.model_path,
            tokenizer_path=args.tokenizer_path,
            pnnx_path=args.pnnx_path,
            dry_run=args.dry_run,
            dtype=dtype,
            version=args.version_tag,
            out_dir=out_dir,
            reqs=reqs,
            talker_layer_count=args.talker_layer_count,
            code_predictor_layer_count=args.code_predictor_layer_count,
            tokenizer_decoder_layer_count=args.tokenizer_decoder_layer_count,
            tokenizer_decoder_seq_len=args.tokenizer_decoder_seq_len,
            talker_seq_len=args.talker_seq_len,
            code_predictor_seq_len=args.code_predictor_seq_len,
            speaker_encoder_frames=args.speaker_encoder_frames,
            tokenizer_encoder_sample_count=args.tokenizer_encoder_sample_count,
            export_talker_embeddings=args.export_talker_embeddings,
            selected_modules=parse_module_filter(args.modules),
        )
    except Exception as exc:
        print(f"[error] {exc}")
        artifacts = [
            ExportArtifact(
                name="qwen3_tts_stage1",
                status="failed",
                version=args.version_tag,
                error=f"aborted: {exc}",
                required_files=collect_missing_files(reqs),
            )
        ]

    sample_rates = {
        "tokenizer_input_hz": 24000,
        "tokenizer_output_hz": 24000,
        "target_hz": 24000,
    }
    for art in artifacts:
        if art.sample_rate is not None:
            if "tokenizer" in art.name and "input" in art.name:
                sample_rates["tokenizer_input_hz"] = art.sample_rate
            if "tokenizer" in art.name and "output" in art.name:
                sample_rates["tokenizer_output_hz"] = art.sample_rate
            if art.name == "speaker_encoder":
                sample_rates["target_hz"] = 24000

    manifest_path = build_manifest(
        artifacts=artifacts,
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        dtype_name=args.dtype,
        sample_rates=sample_rates,
        required_files=collect_missing_files(reqs),
        version=args.version_tag,
        out_dir=out_dir,
    )
    runtime_model_path = write_runtime_model_json(
        artifacts=artifacts,
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        dtype_name=args.dtype,
        sample_rates=sample_rates,
        version=args.version_tag,
        out_dir=out_dir,
        speaker_encoder_frames=args.speaker_encoder_frames,
        tokenizer_encoder_sample_count=args.tokenizer_encoder_sample_count,
        profile_name=args.profile_name,
    )

    print(f"[done] manifest: {manifest_path}")
    print(f"[done] runtime model: {runtime_model_path}")
    if args.dry_run:
        print("[done] dry-run finished. pnnx not executed.")
    else:
        fail = [a for a in artifacts if a.status != "success"]
        if fail:
            runtime_model = json.loads(Path(runtime_model_path).read_text(encoding="utf-8"))
            voice_clone_ready = (
                str(runtime_model.get("capabilities", {}).get("voice_clone", {}).get("status") or "") == "ready"
            )
            hard_fail = [a for a in fail if a.name not in OPTIONAL_FULL_GRAPH_MODULES]
            if voice_clone_ready and not hard_fail:
                print("[warn] optional full-graph modules failed; release voice-clone profile is still ready.")
                return 0
            print("[warn] some modules failed; keep manifest as dependency note for follow-up.")
            return 3
        print("[ok] all planned modules exported.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
