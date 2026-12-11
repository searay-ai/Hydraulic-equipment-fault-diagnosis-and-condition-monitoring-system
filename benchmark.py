"""在一个独立进程中测量一种方案的训练、特征和推断开销。"""

import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd

from build_features import MISSING_COLUMNS, OBSERVATION_SECONDS, feature_table_path, stat_columns_for
from evaluate import iter_signals
from prepare import CHANNEL_RATES
from replay import build_model_input, load_models, predict_components
from segment_features import SEGMENTS_BY_VARIANT
from train import TARGET_LEVELS, fit_forest, load_training_table, select_train_and_val


def peak_rss_bytes():
    """进程启动以来的常驻内存峰值，包含本地库分配的内存。"""
    if platform.system() != "Windows":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if platform.system() == "Darwin" else peak * 1024

    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
            )
        ]

    current_process = ctypes.WinDLL("kernel32", use_last_error=True).GetCurrentProcess
    current_process.argtypes = []
    current_process.restype = wintypes.HANDLE
    memory_info = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    memory_info.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD)
    memory_info.restype = wintypes.BOOL
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not memory_info(current_process(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.PeakWorkingSetSize)


def measure_training(variant, manifest):
    stat_columns = stat_columns_for(variant)
    columns = stat_columns + MISSING_COLUMNS
    fit_seconds = {}
    for seconds in OBSERVATION_SECONDS:
        table = load_training_table(feature_table_path(seconds, variant), manifest, columns)
        medians = table.loc[table["split"].eq("train"), list(stat_columns)].median()
        elapsed = 0.0
        fitted_models = []
        for component in TARGET_LEVELS:
            train_x, train_y, _, _ = select_train_and_val(table, component, columns)
            train_x = train_x.fillna(medians)
            started = perf_counter()
            model = fit_forest(train_x, train_y)
            elapsed += perf_counter() - started
            fitted_models.append(model)
        fit_seconds[str(seconds)] = elapsed
    return fit_seconds


def time_cycle(signals, bundles, variant):
    timings = {}
    for seconds in OBSERVATION_SECONDS:
        started = perf_counter()
        prefix = {
            channel: samples[:seconds * CHANNEL_RATES[channel]]
            for channel, samples in signals.items()
        }
        model_input = build_model_input(prefix, bundles[seconds], variant)
        feature_end = perf_counter()
        predict_components(model_input, bundles[seconds])
        prediction_end = perf_counter()
        timings[seconds] = (
            1000 * (feature_end - started),
            1000 * (prediction_end - feature_end),
            1000 * (prediction_end - started),
        )
    return timings


def percentiles(values):
    p50, p95 = np.percentile(values, [50, 95])
    return {"p50": float(p50), "p95": float(p95)}


def measure_inference(variant, bundles, data_dir, manifest, sample_count):
    table = pd.read_csv(manifest, usecols=["split", "source_row"])
    rows = table.loc[table["split"].eq("val"), "source_row"].sort_values().head(sample_count)
    if len(rows) != sample_count:
        raise ValueError(f"验证周期不足 {sample_count} 个")

    times_by_second = {seconds: [] for seconds in OBSERVATION_SECONDS}
    totals = []
    for _, signals in iter_signals(data_dir, rows):
        if not totals:
            time_cycle(signals, bundles, variant)  # 预热三个时点，不计入统计。
        timings = time_cycle(signals, bundles, variant)
        for seconds, durations in timings.items():
            times_by_second[seconds].append(durations)
        totals.append(sum(durations[2] for durations in timings.values()))

    by_second = {}
    for seconds, timings in times_by_second.items():
        feature_ms, predict_ms, total_ms = zip(*timings)
        by_second[str(seconds)] = {
            "features_ms": percentiles(feature_ms),
            "prediction_ms": percentiles(predict_ms),
            "combined_ms": percentiles(total_ms),
        }
    return {
        "source_rows": rows.tolist(),
        "by_second": by_second,
        "all_three_per_cycle_ms": percentiles(totals),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=SEGMENTS_BY_VARIANT, required=True)
    parser.add_argument("--samples", type=int, default=30, help="用于耗时测量的验证周期数")
    parser.add_argument("--output", type=Path, help="测量 JSON 的输出路径")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples 应为正整数")
    output = args.output or Path(f"artifacts/benchmark_{args.variant}.json")
    try:
        manifest = Path("data/manifest.csv")
        artifacts = Path("artifacts")
        print(f"正在测量 {args.variant}，验证周期数为 {args.samples}。", flush=True)
        fit_seconds = measure_training(args.variant, manifest)
        bundles = load_models(artifacts, args.variant)
        model_bytes = {
            str(seconds): (artifacts / f"{args.variant}_{seconds}s.joblib").stat().st_size
            for seconds in OBSERVATION_SECONDS
        }
        inference = measure_inference(args.variant, bundles, Path("data/raw"), manifest, args.samples)
        peak = peak_rss_bytes()
        result = {
            "variant": args.variant,
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "training_fit_seconds_by_budget": fit_seconds,
            "training_fit_seconds_total": sum(fit_seconds.values()),
            "model_bytes_by_budget": model_bytes,
            "model_bytes_total": sum(model_bytes.values()),
            "inference": inference,
            "peak_process_rss_bytes": peak,
            "scope": {
                "training": "four model fits per budget, excluding feature construction and file I/O",
                "inference": "clean validation cycles; prefix, features and four predictions; excludes file I/O and replay waits",
                "memory": "peak resident memory of the entire benchmark process",
            },
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        latency = inference["all_three_per_cycle_ms"]
        print(f"单周期三个时点合计 P50={latency['p50']:.2f} ms，P95={latency['p95']:.2f} ms。")
        print(f"进程内存峰值为 {peak / 1024**2:.1f} MiB。结果保存至 {output}。")
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"性能测量失败：{exc}\n")


if __name__ == "__main__":
    main()
