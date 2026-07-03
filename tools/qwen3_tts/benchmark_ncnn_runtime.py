#!/usr/bin/env python3
import argparse
import json
import math
import os
import platform
import statistics
import struct
import subprocess
import time
from pathlib import Path


def read_wav_values(path):
    data = Path(path).read_bytes()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"not a wav file: {path}")

    fmt = None
    payload = None
    pos = 12
    while pos + 8 <= len(data):
        chunk_id = data[pos:pos + 4]
        size = struct.unpack_from("<I", data, pos + 4)[0]
        body = data[pos + 8:pos + 8 + size]
        if chunk_id == b"fmt ":
            if len(body) < 16:
                raise ValueError(f"truncated fmt chunk: {path}")
            tag, channels, sample_rate, _byte_rate, _align, bits = struct.unpack_from("<HHIIHH", body, 0)
            fmt = (tag, channels, sample_rate, bits)
        elif chunk_id == b"data":
            payload = body
        pos += 8 + size + (size & 1)

    if fmt is None or payload is None:
        raise ValueError(f"missing fmt/data chunk: {path}")

    tag, channels, sample_rate, bits = fmt
    if tag == 3 and bits == 32:
        values = list(struct.unpack("<%df" % (len(payload) // 4), payload))
    elif tag == 1 and bits == 16:
        values = [x / 32768.0 for x in struct.unpack("<%dh" % (len(payload) // 2), payload)]
    else:
        raise ValueError(f"unsupported wav format tag={tag} bits={bits}: {path}")
    return {
        "format_tag": tag,
        "channels": channels,
        "sample_rate": sample_rate,
        "samples": values,
    }


def wav_stats(path, active_threshold):
    wav = read_wav_values(path)
    values = wav["samples"]
    peak = max((abs(x) for x in values), default=0.0)
    rms = math.sqrt(sum(x * x for x in values) / len(values)) if values else 0.0
    active = sum(1 for x in values if abs(x) > active_threshold) / len(values) if values else 0.0
    duration = len(values) / float(wav["sample_rate"] * max(1, wav["channels"])) if wav["sample_rate"] > 0 else 0.0
    return {
        "format_tag": wav["format_tag"],
        "channels": wav["channels"],
        "sample_rate": wav["sample_rate"],
        "sample_count": len(values),
        "duration_sec": duration,
        "peak": peak,
        "rms": rms,
        "active_threshold": active_threshold,
        "active_ratio": active,
    }


def compact_process_text(text, limit=4000):
    if not text:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]..."


def percentile(values, pct):
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100.0
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def summarize_runs(runs):
    measured = [r for r in runs if not r["warmup"] and r["returncode"] == 0]
    elapsed = [r["elapsed_sec"] for r in measured]
    rtf = [r["rtf"] for r in measured if r.get("rtf") is not None]
    if not elapsed:
        return {
            "measured_runs": 0,
            "pass": False,
        }
    return {
        "measured_runs": len(measured),
        "pass": all(r["returncode"] == 0 and r.get("audio_sanity", {}).get("pass", False) for r in measured),
        "elapsed_sec": {
            "min": min(elapsed),
            "max": max(elapsed),
            "mean": statistics.fmean(elapsed),
            "median": statistics.median(elapsed),
            "p95": percentile(elapsed, 95.0),
        },
        "rtf": {
            "min": min(rtf) if rtf else None,
            "max": max(rtf) if rtf else None,
            "mean": statistics.fmean(rtf) if rtf else None,
            "median": statistics.median(rtf) if rtf else None,
            "p95": percentile(rtf, 95.0) if rtf else None,
        },
    }


def audio_sanity(stats, args):
    checks = {
        "peak": stats["peak"] >= args.min_peak,
        "rms": stats["rms"] >= args.min_rms,
        "active_ratio": stats["active_ratio"] >= args.min_active_ratio,
        "duration": stats["duration_sec"] >= args.min_duration,
    }
    return {
        "checks": checks,
        "pass": all(checks.values()),
        "thresholds": {
            "min_peak": args.min_peak,
            "min_rms": args.min_rms,
            "active_threshold": args.active_threshold,
            "min_active_ratio": args.min_active_ratio,
            "min_duration": args.min_duration,
        },
    }


def build_command(args, output_wav, report_json):
    cmd = [
        args.ncnn_exe,
        "--model",
        args.model_dir,
        "--text",
        args.text,
        "--ref-text",
        args.ref_text,
        "--ref-audio",
        args.ref_audio,
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--top-k",
        str(args.top_k),
        "--top-p",
        str(args.top_p),
        "--temperature",
        str(args.temperature),
        "--output",
        str(output_wav),
    ]
    if args.profile:
        cmd.extend(["--profile", args.profile])
    if report_json is not None:
        cmd.extend(["--report-json", str(report_json)])
    if args.use_vulkan:
        cmd.append("--vulkan")
    if args.threads > 0:
        cmd.extend(["--threads", str(args.threads)])
    return cmd


def run_once(args, out_dir, index, warmup):
    stem = "warmup_%02d" % index if warmup else "run_%02d" % index
    output_wav = out_dir / (stem + ".wav")
    report_json = out_dir / (stem + "_report.json") if args.with_report else None
    cmd = build_command(args, output_wav, report_json)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    elapsed = time.perf_counter() - t0

    item = {
        "name": stem,
        "warmup": warmup,
        "command": cmd,
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "stdout": compact_process_text(proc.stdout),
        "stderr": compact_process_text(proc.stderr),
        "output_wav": str(output_wav),
        "report_json": str(report_json) if report_json is not None else None,
    }
    if proc.returncode == 0 and output_wav.exists():
        stats = wav_stats(output_wav, args.active_threshold)
        item["wav"] = stats
        item["audio_sanity"] = audio_sanity(stats, args)
        item["rtf"] = elapsed / stats["duration_sec"] if stats["duration_sec"] > 0 else None
    return item


def write_markdown(path, result):
    summary = result.get("summary", {})
    lines = [
        "# Qwen3-TTS ncnn Runtime Benchmark",
        "",
        "## Summary",
        "",
        f"- Pass: `{summary.get('pass')}`",
        f"- Measured runs: `{summary.get('measured_runs')}`",
    ]
    elapsed = summary.get("elapsed_sec") or {}
    rtf = summary.get("rtf") or {}
    if elapsed:
        lines.extend([
            f"- Elapsed mean: `{elapsed.get('mean'):.6f}` sec",
            f"- Elapsed median: `{elapsed.get('median'):.6f}` sec",
            f"- Elapsed min/max: `{elapsed.get('min'):.6f}` / `{elapsed.get('max'):.6f}` sec",
        ])
    if rtf and rtf.get("mean") is not None:
        lines.extend([
            f"- RTF mean: `{rtf.get('mean'):.6f}`",
            f"- RTF median: `{rtf.get('median'):.6f}`",
        ])

    lines.extend([
        "",
        "## Environment",
        "",
        f"- Platform: `{result['environment']['platform']}`",
        f"- Python: `{result['environment']['python']}`",
        f"- ncnn exe: `{result['config']['ncnn_exe']}`",
        f"- model dir: `{result['config']['model_dir']}`",
        f"- profile: `{result['config']['profile']}`",
        f"- report enabled: `{result['config']['with_report']}`",
        "",
        "## Runs",
        "",
        "| run | warmup | returncode | elapsed sec | rtf | peak | rms | active | audio pass |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for run in result["runs"]:
        wav = run.get("wav") or {}
        sanity = run.get("audio_sanity") or {}
        lines.append(
            "| {name} | {warmup} | {returncode} | {elapsed:.6f} | {rtf} | {peak} | {rms} | {active} | {audio_pass} |".format(
                name=run["name"],
                warmup=run["warmup"],
                returncode=run["returncode"],
                elapsed=run["elapsed_sec"],
                rtf=("%.6f" % run["rtf"]) if run.get("rtf") is not None else "",
                peak=("%.6f" % wav["peak"]) if wav else "",
                rms=("%.6f" % wav["rms"]) if wav else "",
                active=("%.6f" % wav["active_ratio"]) if wav else "",
                audio_pass=sanity.get("pass", ""),
            )
        )
    lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark Qwen3-TTS ncnn CLI runtime.")
    parser.add_argument("--ncnn-exe", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--profile", default="")
    parser.add_argument("--text", required=True)
    parser.add_argument("--ref-text", required=True)
    parser.add_argument("--ref-audio", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=59)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--use-vulkan", action="store_true")
    parser.add_argument("--with-report", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out-dir", default="build/qwen3_tts_runtime_benchmark")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--markdown-out", default="")
    parser.add_argument("--active-threshold", type=float, default=0.001)
    parser.add_argument("--min-peak", type=float, default=0.01)
    parser.add_argument("--min-rms", type=float, default=0.001)
    parser.add_argument("--min-active-ratio", type=float, default=0.02)
    parser.add_argument("--min-duration", type=float, default=1.0)
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for i in range(args.warmup):
        runs.append(run_once(args, out_dir, i, True))
    for i in range(args.runs):
        runs.append(run_once(args, out_dir, i, False))

    result = {
        "format": "qwen3_tts_ncnn_runtime_benchmark_v1",
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cwd": os.getcwd(),
        },
        "config": {
            "ncnn_exe": args.ncnn_exe,
            "model_dir": args.model_dir,
            "profile": args.profile,
            "text": args.text,
            "ref_text": args.ref_text,
            "ref_audio": args.ref_audio,
            "max_new_tokens": args.max_new_tokens,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "temperature": args.temperature,
            "threads": args.threads,
            "use_vulkan": args.use_vulkan,
            "with_report": args.with_report,
            "warmup": args.warmup,
            "runs": args.runs,
        },
        "runs": runs,
        "summary": summarize_runs(runs),
    }

    json_out = Path(args.json_out) if args.json_out else out_dir / "benchmark.json"
    md_out = Path(args.markdown_out) if args.markdown_out else out_dir / "benchmark.md"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_markdown(md_out, result)
    print(json.dumps({
        "status": "ok" if result["summary"].get("pass") else "failed",
        "json": str(json_out),
        "markdown": str(md_out),
        "summary": result["summary"],
    }, indent=2))
    return 0 if result["summary"].get("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
