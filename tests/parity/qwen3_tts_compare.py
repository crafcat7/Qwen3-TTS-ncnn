#!/usr/bin/env python3
# coding=utf-8
"""
Parity comparison script for PyTorch baseline and ncnn baseline outputs.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import soundfile as sf

DEFAULT_WAV_MAX_ABS_THR = 5e-4
DEFAULT_WAV_MAE_THR = 5e-4
DEFAULT_WAV_RMSE_THR = 5e-4

try:
    import librosa
except Exception as err:
    raise RuntimeError("librosa is required for mel comparison.") from err

try:
    import torch
except Exception:
    torch = None


def _parse_bool_arg(value: str) -> bool:
    lower = str(value).strip().lower()
    if lower in {"1", "true", "yes", "y", "on"}:
        return True
    if lower in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute parity report between PyTorch and ncnn Qwen3-TTS outputs."
    )
    parser.add_argument("--pytorch-dir", required=True, help="Baseline run directory.")
    parser.add_argument("--ncnn-dir", required=True, help="ncnn run directory.")
    parser.add_argument(
        "--pytorch-wav",
        default="",
        help="Explicit baseline wav path. Auto-detect if empty.",
    )
    parser.add_argument(
        "--ncnn-wav",
        default="",
        help="Explicit ncnn wav path. Auto-detect if empty.",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Directory to store report artifacts.",
    )
    parser.add_argument(
        "--mel-n-mels",
        type=int,
        default=80,
        help="Mel bins for waveform-to-mel conversion.",
    )
    parser.add_argument("--mel-n-fft", type=int, default=1024, help="Mel FFT size.")
    parser.add_argument("--mel-hop", type=int, default=256, help="Mel hop length.")
    parser.add_argument("--mel-win", type=int, default=1024, help="Mel win length.")
    parser.add_argument("--mel-fmin", type=int, default=0, help="Mel minimum frequency.")
    parser.add_argument("--mel-fmax", type=int, default=0, help="Mel max frequency, 0 means sr/2.")
    parser.add_argument(
        "--report-name",
        default="parity_report.md",
        help="Output markdown report name.",
    )
    parser.add_argument(
        "--json-name",
        default="parity_result.json",
        help="Output JSON result name.",
    )
    parser.add_argument(
        "--length-policy",
        default="trim",
        choices=("trim", "pad", "forbid_mismatch"),
        help="How to align waveform lengths before metric computation.",
    )
    parser.add_argument("--max-abs-thr", type=float, default=DEFAULT_WAV_MAX_ABS_THR, help="Waveform max-abs pass threshold.")
    parser.add_argument("--mae-thr", type=float, default=DEFAULT_WAV_MAE_THR, help="Waveform MAE pass threshold.")
    parser.add_argument("--rmse-thr", type=float, default=DEFAULT_WAV_RMSE_THR, help="Waveform RMSE pass threshold.")
    parser.add_argument("--snr-thr", type=float, default=None, help="Optional pass threshold.")
    parser.add_argument(
        "--require-audible",
        type=_parse_bool_arg,
        default=False,
        help="Require generated wavs to pass a non-silence sanity check before parity is accepted.",
    )
    parser.add_argument("--min-peak", type=float, default=0.01, help="Minimum absolute peak for audible sanity.")
    parser.add_argument("--min-rms", type=float, default=0.001, help="Minimum RMS for audible sanity.")
    parser.add_argument(
        "--active-threshold",
        type=float,
        default=0.001,
        help="Absolute sample threshold used to compute active_ratio.",
    )
    parser.add_argument(
        "--min-active-ratio",
        type=float,
        default=0.01,
        help="Minimum ratio of samples above active-threshold.",
    )
    parser.add_argument("--min-duration", type=float, default=0.25, help="Minimum wav duration in seconds.")
    parser.add_argument(
        "--audio-sanity-target",
        choices=("both", "pytorch", "ncnn"),
        default="both",
        help="Which wavs must pass audible sanity when --require-audible is true.",
    )
    parser.add_argument(
        "--expect-pass",
        type=_parse_bool_arg,
        default=None,
        help="When set, enforce parity result pass flag to equal this value.",
    )
    parser.add_argument(
        "--expect-length-mismatch",
        type=_parse_bool_arg,
        default=None,
        help="When set, enforce actual waveform length mismatch to equal this value.",
    )
    parser.add_argument(
        "--expect-sample-rate-match",
        type=_parse_bool_arg,
        default=None,
        help="When set, enforce sample rates to be equal.",
    )
    return parser.parse_args()


def _safe_read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _find_file(dir_path: Path, explicit: str, names: Iterable[str]) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    for name in names:
        for p in dir_path.rglob(name):
            if p.is_file():
                return p
    return None


def _load_wave(path: Path) -> Tuple[np.ndarray, int]:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    wav = wav.reshape(-1)
    return wav, int(sr)


def _trim_or_pad_for_metrics(
    base: np.ndarray,
    ref: np.ndarray,
    length_policy: str = "trim",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    metadata: Dict[str, Any] = {}
    metadata["len_base"] = int(base.shape[0])
    metadata["len_ref"] = int(ref.shape[0])
    metadata["length_policy"] = length_policy
    if base.shape[0] != ref.shape[0]:
        metadata["length_aligned"] = min(base.shape[0], ref.shape[0])
        metadata["length_mismatch"] = True
    else:
        metadata["length_aligned"] = int(base.shape[0])
        metadata["length_mismatch"] = False

    if length_policy == "pad" and base.shape[0] != ref.shape[0]:
        target = max(base.shape[0], ref.shape[0])
        if base.shape[0] < target:
            base = np.pad(base, (0, target - base.shape[0]))
        if ref.shape[0] < target:
            ref = np.pad(ref, (0, target - ref.shape[0]))
        return base, ref, metadata

    min_len = metadata["length_aligned"]
    return base[:min_len], ref[:min_len], metadata


def _wav_metrics(base: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
    diff = base - ref
    metrics = {
        "max_abs": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "mae": float(np.mean(np.abs(diff))) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean(np.square(diff)))) if diff.size else 0.0,
    }
    signal_power = float(np.mean(np.square(base))) if base.size else 0.0
    noise_power = float(np.mean(np.square(diff))) if diff.size else 0.0
    if noise_power <= 1e-12:
        metrics["snr_db"] = float("inf")
    else:
        metrics["snr_db"] = float(10.0 * np.log10(signal_power / noise_power))
    return metrics


def _audio_sanity_stats(wav: np.ndarray, sr: int, args: argparse.Namespace) -> Dict[str, Any]:
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(wav)))) if wav.size else 0.0
    active_ratio = float(np.mean(np.abs(wav) >= args.active_threshold)) if wav.size else 0.0
    duration = float(wav.shape[0] / sr) if sr > 0 else 0.0
    checks = {
        "peak": peak >= args.min_peak,
        "rms": rms >= args.min_rms,
        "active_ratio": active_ratio >= args.min_active_ratio,
        "duration": duration >= args.min_duration,
    }
    return {
        "peak": peak,
        "rms": rms,
        "active_ratio": active_ratio,
        "active_threshold": args.active_threshold,
        "duration": duration,
        "sample_count": int(wav.shape[0]),
        "sample_rate": int(sr),
        "checks": checks,
        "pass": bool(all(checks.values())),
    }


def _mel_spectrogram(wav: np.ndarray, sr: int, args: argparse.Namespace) -> np.ndarray:
    max_len = wav.shape[0]
    if max_len < args.mel_n_fft:
        wav = np.pad(wav, (0, max(args.mel_n_fft - max_len, 0)))
    mel = librosa.feature.melspectrogram(
        y=wav,
        sr=sr,
        n_fft=args.mel_n_fft,
        hop_length=args.mel_hop,
        win_length=args.mel_win,
        n_mels=args.mel_n_mels,
        fmin=args.mel_fmin,
        fmax=(args.mel_fmax if args.mel_fmax > 0 else None),
    )
    mel = np.log(np.clip(mel, 1e-10, None))
    return mel


def _mel_metrics(base: np.ndarray, base_sr: int, ref: np.ndarray, ref_sr: int, args: argparse.Namespace) -> Dict[str, float]:
    base_mel = _mel_spectrogram(base, base_sr, args)
    ref_mel = _mel_spectrogram(ref, ref_sr, args)
    t = min(base_mel.shape[1], ref_mel.shape[1])
    base_mel = base_mel[:, :t]
    ref_mel = ref_mel[:, :t]
    diff = base_mel - ref_mel
    metrics = {
        "mel_shape_base": list(base_mel.shape),
        "mel_shape_ref": list(ref_mel.shape),
        "mel_frames": int(t),
        "mel_max_abs": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "mel_mae": float(np.mean(np.abs(diff))) if diff.size else 0.0,
        "mel_rmse": float(np.sqrt(np.mean(np.square(diff)))) if diff.size else 0.0,
    }
    return metrics


def _load_dumps(path: Path) -> Dict[str, Any]:
    manifest = _safe_read_json(path / "ncnn_dump_manifest.json")
    if not manifest and (path / "intermediate_tensors.json").exists():
        return _safe_read_json(path / "intermediate_tensors.json")
    if not manifest and (path / "intermediate_tensors.pt").exists() and torch is not None:
        try:
            data = torch.load(path / "intermediate_tensors.pt", map_location="cpu")
            return {"type": "torch", "keys": sorted([k for k in data.keys()])}
        except Exception:
            return {}
    return manifest


def _build_report_text(
    pytorch_cfg: Dict[str, Any],
    ncnn_cfg: Dict[str, Any],
    wav_metrics: Dict[str, Any],
    mel_metrics: Dict[str, float],
    pass_checks: Dict[str, bool],
) -> str:
    snr_text = "inf" if not np.isfinite(wav_metrics["wave_metrics"]["snr_db"]) else f"{wav_metrics['wave_metrics']['snr_db']:.6f}"
    lines = [
        "# Qwen3-TTS Parity Report",
        "",
        "## Runtime config",
        "",
        "| Field | PyTorch Baseline | NCNN |",
        "|---|---|---|",
        f"| seed | {pytorch_cfg.get('seed', '-') } | {ncnn_cfg.get('seed', '-') } |",
        f"| temperature | {pytorch_cfg.get('temperature', '-')} | {ncnn_cfg.get('temperature', '-')} |",
        f"| top_p | {pytorch_cfg.get('top_p', '-')} | {ncnn_cfg.get('top_p', '-')} |",
        f"| top_k | {pytorch_cfg.get('top_k', '-')} | {ncnn_cfg.get('top_k', '-')} |",
        f"| threads | {pytorch_cfg.get('threads', pytorch_cfg.get('thread', '-'))} | {ncnn_cfg.get('threads', ncnn_cfg.get('thread', '-'))} |",
        "",
        "## Data checks",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| sample_rate | {wav_metrics['sample_rate_check']} |",
        f"| length_policy | {wav_metrics['length_policy']} |",
        f"| length_match_or_aligned | {wav_metrics['length_check']} |",
        f"| waveform lengths | {wav_metrics['waveform_lengths']} |",
        "",
        "## Audio sanity",
        "",
        "| Role | Peak | RMS | Active ratio | Duration | Pass |",
        "|---|---:|---:|---:|---:|---|",
        f"| PyTorch | {wav_metrics['audio_sanity']['pytorch']['peak']:.8f} | {wav_metrics['audio_sanity']['pytorch']['rms']:.8f} | {wav_metrics['audio_sanity']['pytorch']['active_ratio']:.6f} | {wav_metrics['audio_sanity']['pytorch']['duration']:.3f}s | {'PASS' if wav_metrics['audio_sanity']['pytorch']['pass'] else 'FAIL'} |",
        f"| ncnn | {wav_metrics['audio_sanity']['ncnn']['peak']:.8f} | {wav_metrics['audio_sanity']['ncnn']['rms']:.8f} | {wav_metrics['audio_sanity']['ncnn']['active_ratio']:.6f} | {wav_metrics['audio_sanity']['ncnn']['duration']:.3f}s | {'PASS' if wav_metrics['audio_sanity']['ncnn']['pass'] else 'FAIL'} |",
        "",
        "## Waveform difference metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| max_abs | {wav_metrics['wave_metrics']['max_abs']:.8f} |",
        f"| mae | {wav_metrics['wave_metrics']['mae']:.8f} |",
        f"| rmse | {wav_metrics['wave_metrics']['rmse']:.8f} |",
        f"| snr_db | {snr_text} |",
        "",
        "## Mel difference metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| mel shape (pytorch) | {mel_metrics['mel_shape_base']} |",
        f"| mel shape (ncnn) | {mel_metrics['mel_shape_ref']} |",
        f"| mel max_abs | {mel_metrics['mel_max_abs']:.8f} |",
        f"| mel mae | {mel_metrics['mel_mae']:.8f} |",
        f"| mel rmse | {mel_metrics['mel_rmse']:.8f} |",
        "",
        "## Pass checks",
        "",
        "| Item | Pass |",
        "|---|---|",
    ]

    for k, v in pass_checks.items():
        lines.append(f"| {k} | {'PASS' if v else 'FAIL'} |")

    lines.extend(["", "## Artifact paths", "", "| Role | Path |", "|---|---|"])
    for item, value in wav_metrics["artifact_paths"].items():
        lines.append(f"| {item} | `{value}` |")

    return "\n".join(lines) + "\n"


def _make_bool(val: Any) -> bool:
    return bool(val)


def run_compare(args: argparse.Namespace) -> Dict[str, Any]:
    base_dir = Path(args.pytorch_dir)
    ncnn_dir = Path(args.ncnn_dir)
    base_wav = _find_file(base_dir, args.pytorch_wav, ("baseline_output.wav", "output.wav", "final_output.wav", "*.wav"))
    ncnn_wav = _find_file(ncnn_dir, args.ncnn_wav, ("final_output.wav", "output.wav", "baseline.wav", "*.wav"))
    if base_wav is None or not base_wav.exists():
        raise FileNotFoundError(f"could not find baseline wav in {base_dir}")
    if ncnn_wav is None or not ncnn_wav.exists():
        raise FileNotFoundError(f"could not find ncnn wav in {ncnn_dir}")

    base_wave, base_sr = _load_wave(base_wav)
    ncnn_wave, ncnn_sr = _load_wave(ncnn_wav)

    sample_rate_match = base_sr == ncnn_sr
    ncnn_sr_report = ncnn_sr
    if not sample_rate_match:
        # Keep reporting parity even when sample rates differ; resample ncnn to baseline rate.
        ncnn_wave = librosa.resample(y=ncnn_wave, orig_sr=ncnn_sr, target_sr=base_sr)
        ncnn_sr = base_sr

    align_base, align_ncnn, align_meta = _trim_or_pad_for_metrics(
        base_wave,
        ncnn_wave,
        args.length_policy,
    )
    length_match = align_meta["length_mismatch"] is False

    wave_metrics = _wav_metrics(align_base, align_ncnn)
    mel_metrics = _mel_metrics(align_base, base_sr, align_ncnn, ncnn_sr, args)
    audio_sanity = {
        "required": bool(args.require_audible),
        "target": args.audio_sanity_target,
        "thresholds": {
            "min_peak": args.min_peak,
            "min_rms": args.min_rms,
            "active_threshold": args.active_threshold,
            "min_active_ratio": args.min_active_ratio,
            "min_duration": args.min_duration,
        },
        "pytorch": _audio_sanity_stats(base_wave, base_sr, args),
        "ncnn": _audio_sanity_stats(ncnn_wave, ncnn_sr, args),
    }
    target_passes = []
    if args.audio_sanity_target in ("both", "pytorch"):
        target_passes.append(bool(audio_sanity["pytorch"]["pass"]))
    if args.audio_sanity_target in ("both", "ncnn"):
        target_passes.append(bool(audio_sanity["ncnn"]["pass"]))
    audio_sanity["pass"] = bool(all(target_passes)) if target_passes else True

    base_cfg = _safe_read_json(base_dir / "baseline_config.json")
    if not base_cfg:
        base_cfg = _safe_read_json(base_dir / "config.json")
    ncnn_cfg = _safe_read_json(ncnn_dir / "ncnn_config.json")
    if not ncnn_cfg:
        ncnn_cfg = _safe_read_json(ncnn_dir / "ncnn_dump_manifest.json")

    length_info = (
        f"pytorch={align_meta['len_base']}, ncnn={align_meta['len_ref']}, "
        f"aligned={align_meta['length_aligned']}"
    )
    wave_metrics_pack = {
        "sample_rate_check": f"pytorch={base_sr}, ncnn={ncnn_sr_report}",
        "length_check": "matched" if length_match else "mismatched",
        "waveform_lengths": length_info,
        "wave_metrics": wave_metrics,
        "length_policy": args.length_policy,
        "artifact_paths": {"pytorch_wav": str(base_wav), "ncnn_wav": str(ncnn_wav)},
        "audio_sanity": audio_sanity,
    }

    passes = {
        "sample_rate_equal": sample_rate_match,
        "length_match": length_match,
        "max_abs_within_threshold": True,
        "mae_within_threshold": True,
        "rmse_within_threshold": True,
        "snr_within_threshold": True,
        "audio_sanity": True,
    }
    if args.length_policy == "forbid_mismatch":
        passes["length_forbidden"] = not align_meta["length_mismatch"]
    if args.max_abs_thr is not None:
        passes["max_abs_within_threshold"] = wave_metrics["max_abs"] <= args.max_abs_thr
    if args.mae_thr is not None:
        passes["mae_within_threshold"] = wave_metrics["mae"] <= args.mae_thr
    if args.rmse_thr is not None:
        passes["rmse_within_threshold"] = wave_metrics["rmse"] <= args.rmse_thr
    if args.snr_thr is not None and np.isfinite(wave_metrics["snr_db"]):
        passes["snr_within_threshold"] = wave_metrics["snr_db"] >= args.snr_thr
    if args.require_audible:
        passes["audio_sanity"] = bool(audio_sanity["pass"])

    all_thresholds_pass = bool(all(_make_bool(v) for v in passes.values()))
    if args.expect_pass is not None:
        passes["expected_pass"] = bool(all_thresholds_pass) is bool(args.expect_pass)
    if args.expect_length_mismatch is not None:
        passes["expected_length_mismatch"] = bool(align_meta["length_mismatch"]) is bool(
            args.expect_length_mismatch
        )
    if args.expect_sample_rate_match is not None:
        passes["expected_sample_rate_match"] = bool(sample_rate_match) is bool(
            args.expect_sample_rate_match
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_md = _build_report_text(base_cfg, ncnn_cfg, wave_metrics_pack, mel_metrics, passes)
    report_path = out_dir / args.report_name
    report_path.write_text(report_md, encoding="utf-8")

    result = {
        "pytorch_dir": str(base_dir),
        "ncnn_dir": str(ncnn_dir),
        "pytorch_wav": str(base_wav),
        "ncnn_wav": str(ncnn_wav),
        "sample_rate_match": sample_rate_match,
        "length_mismatch": not length_match,
        "waveform": {
            "base_len": align_meta["len_base"],
            "ncnn_len": align_meta["len_ref"],
            "aligned_len": align_meta["length_aligned"],
            "max_abs": wave_metrics["max_abs"],
            "mae": wave_metrics["mae"],
            "rmse": wave_metrics["rmse"],
            "snr_db": wave_metrics["snr_db"],
        },
        "mel": mel_metrics,
        "audio_sanity": audio_sanity,
        "passes": passes,
        "pytorch_config": base_cfg,
        "ncnn_config": ncnn_cfg,
        "baseline_dumps": _load_dumps(base_dir),
        "ncnn_dumps": _load_dumps(ncnn_dir),
        "pass": bool(all(_make_bool(v) for v in passes.values())),
    }

    result_path = out_dir / args.json_name
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    return {"status": "ok", "report": str(report_path), "result": str(result_path), "metrics": result}


def main() -> int:
    args = _parse_args()
    out = run_compare(args)
    print(json.dumps({"status": out["status"], "report": out["report"], "result": out["result"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
