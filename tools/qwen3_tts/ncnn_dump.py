#!/usr/bin/env python3
# coding=utf-8
"""
Wrapper to invoke qwen3_tts_ncnn CLI and collect waveform + dump artifacts.
"""

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import shlex


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run qwen3_tts_ncnn and collect dump outputs."
    )
    parser.add_argument(
        "--ncnn-binary",
        default="qwen3_tts_ncnn",
        help="Executable path/name of qwen3_tts_ncnn.",
    )
    parser.add_argument(
        "--command-template",
        default="",
        help=(
            "Optional full command template. Placeholders: "
            "{binary}, {model}, {ref_audio}, {ref_text}, {text}, {language}, "
            "{seed}, {temperature}, {top_p}, {top_k}, {threads}, {output_wav}, {dump_dir}"
        ),
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        help="Model id or local path.",
    )
    parser.add_argument(
        "--ref-audio",
        required=True,
        help="Reference audio path / URL / base64.",
    )
    parser.add_argument(
        "--ref-text",
        required=True,
        help="Reference text for ICL mode.",
    )
    parser.add_argument(
        "--text",
        required=True,
        help="Target synthesis text.",
    )
    parser.add_argument("--language", default="Auto", help="Target language.")
    parser.add_argument("--out-dir", required=True, help="Output directory for one parity run.")
    parser.add_argument("--run-name", default=None, help="Optional run folder name.")
    parser.add_argument("--seed", type=int, default=2026, help="Inference seed.")
    parser.add_argument("--temperature", type=float, default=0.9, help="Generation temperature.")
    parser.add_argument("--top-p", type=float, default=1.0, help="Generation top-p.")
    parser.add_argument("--top-k", type=int, default=50, help="Generation top-k.")
    parser.add_argument("--threads", type=int, default=1, help="Threads used by CLI.")
    parser.add_argument(
        "--collect-dump",
        action="store_true",
        help="Collect any tensor dump files produced by ncnn.",
    )
    parser.add_argument(
        "--output-wav",
        default="",
        help="Expected output wav path for CLI. If empty, wrapper keeps auto-detected wav.",
    )
    parser.add_argument(
        "--extra-args",
        nargs="*",
        default=[],
        help="Additional CLI arguments appended verbatim.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print resolved command and expected output paths.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=0,
        help="Optional timeout seconds for subprocess. 0 means no timeout.",
    )
    return parser.parse_args()


def _build_run_path(base_dir: Path, run_name: Optional[str]) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    if run_name:
        return base_dir / run_name
    import datetime

    return base_dir / f"ncnn_run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"


def _build_default_command(args: argparse.Namespace, output_wav: Path, dump_dir: Path) -> List[str]:
    cmd = [args.ncnn_binary]
    cmd += ["--model", args.model]
    cmd += ["--ref-audio", args.ref_audio]
    cmd += ["--ref-text", args.ref_text]
    cmd += ["--text", args.text]
    cmd += ["--language", args.language]
    cmd += ["--seed", str(args.seed)]
    cmd += ["--temperature", str(args.temperature)]
    cmd += ["--top-p", str(args.top_p)]
    cmd += ["--top-k", str(args.top_k)]
    cmd += ["--threads", str(args.threads)]
    cmd += ["--output", str(output_wav)]
    cmd += ["--dump", str(dump_dir)]
    cmd += list(args.extra_args)
    return cmd


def _split_template(template: str) -> List[str]:
    # shlex handles quotes from future command templates cleanly.
    return shlex.split(template, posix=(os.name != "nt"))


def _render_command_template(args: argparse.Namespace, output_wav: Path, dump_dir: Path) -> List[str]:
    mapping = dict(
        binary=args.ncnn_binary,
        model=args.model,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        text=args.text,
        language=args.language,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        threads=args.threads,
        output_wav=str(output_wav),
        dump_dir=str(dump_dir),
    )
    mapping["extra_args"] = " ".join([shlex.quote(a) for a in args.extra_args])
    rendered = args.command_template.format(**mapping)
    return _split_template(rendered)


def _collect_dump_files(run_dir: Path) -> List[Path]:
    return [p for p in sorted(run_dir.rglob("*")) if p.is_file()]


def _find_primary_wav(candidates: List[Path], preferred: Optional[Path] = None) -> Optional[Path]:
    if preferred and preferred.exists():
        return preferred
    wavs = [p for p in candidates if p.suffix.lower() == ".wav"]
    if len(wavs) == 1:
        return wavs[0]
    if len(wavs) > 1:
        return sorted(wavs, key=lambda p: p.stat().st_mtime, reverse=True)[0]
    return None


def _write_manifest(run_dir: Path, command: List[str], dump_meta: Dict[str, Any]) -> Path:
    path = run_dir / "ncnn_dump_manifest.json"
    payload = {
        "command": command,
        "run_dir": str(run_dir),
        "collected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "files": dump_meta,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def run_ncnn_dump(args: argparse.Namespace) -> Dict[str, Any]:
    run_dir = _build_run_path(Path(args.out_dir), args.run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_dir = run_dir / "dumps"
    dump_dir.mkdir(parents=True, exist_ok=True)
    output_wav = Path(args.output_wav) if args.output_wav else run_dir / "ncnn_output.wav"
    preferred_output_wav = output_wav if output_wav.is_absolute() else run_dir / output_wav

    command = (
        _render_command_template(args, output_wav=output_wav, dump_dir=dump_dir)
        if args.command_template
        else _build_default_command(args, output_wav=output_wav, dump_dir=dump_dir)
    )
    print("Resolved command:", " ".join(command))

    if args.dry_run:
        return {"status": "dry-run", "run_dir": str(run_dir), "command": command}

    if not shutil.which(command[0]) and not Path(command[0]).exists():
        raise RuntimeError(f"ncnn binary not found: {command[0]}")

    start = time.time()
    result = subprocess.run(
        command,
        cwd=str(run_dir),
        capture_output=True,
        text=True,
        timeout=args.timeout if args.timeout > 0 else None,
        check=False,
    )
    elapsed = time.time() - start

    all_files = _collect_dump_files(run_dir)
    all_file_meta = []
    for p in all_files:
        all_file_meta.append(
            {
                "path": str(p),
                "size": p.stat().st_size,
                "suffix": p.suffix.lower(),
            }
        )

    wav_path = _find_primary_wav(all_files, preferred=preferred_output_wav if preferred_output_wav.exists() else None)
    if wav_path is not None and str(wav_path) != str(run_dir / "final_output.wav"):
        shutil.copy2(wav_path, run_dir / "final_output.wav")

    dump_meta = {
        "stdout_tail": result.stdout.splitlines()[-25:],
        "stderr_tail": result.stderr.splitlines()[-25:],
        "returncode": result.returncode,
        "elapsed_sec": elapsed,
        "dump_collected": args.collect_dump,
        "files": all_file_meta,
        "primary_wav": str(run_dir / "final_output.wav") if wav_path else "",
        "dump_dir": str(dump_dir),
    }

    if args.collect_dump and dump_dir.exists():
        for p in dump_dir.rglob("*"):
            if p.is_file():
                dump_meta["files"].append(
                    {
                        "path": str(p),
                        "size": p.stat().st_size,
                        "suffix": p.suffix.lower(),
                        "is_dump": True,
                    }
                )

    config_path = run_dir / "ncnn_config.json"
    ncnn_config = {
        "model": args.model,
        "ref_audio": args.ref_audio,
        "ref_text": args.ref_text,
        "text": args.text,
        "language": args.language,
        "seed": args.seed,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "threads": args.threads,
        "status": "ok" if result.returncode == 0 else "failed",
        "binary": args.ncnn_binary,
    }
    config_path.write_text(json.dumps(ncnn_config, indent=2), encoding="utf-8")

    manifest_path = _write_manifest(run_dir, command=command, dump_meta=dump_meta)

    return {
        "status": "ok" if result.returncode == 0 else "failed",
        "run_dir": str(run_dir),
        "returncode": result.returncode,
        "command": command,
        "elapsed_sec": elapsed,
        "manifest": str(manifest_path),
        "primary_wav": str(wav_path),
        "manifest_json": dump_meta,
    }


def main() -> int:
    args = _parse_args()
    result = run_ncnn_dump(args)
    print(json.dumps(result, indent=2))
    if result["status"] == "failed":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
