"""检查未来信号和回放倍率是否影响已经输出的结果。"""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

import replay
from features import CYCLE_SECONDS
from prepare import CHANNEL_RATES


def trace_cycle(cycle_id, signals, bundles, variant, speed):
    """用模拟时钟运行真实回放逻辑，保留完整特征、预测和告警。"""
    features, predictions = {}, {}
    current_time = 0.0

    def sleep(seconds):
        nonlocal current_time
        current_time += seconds

    def capture_features(prefix, bundle, scheme):
        result = build_input(prefix, bundle, scheme)
        features[bundle["seconds"]] = result
        return result

    def capture_predictions(model_input, bundle):
        result = predict(model_input, bundle)
        predictions[bundle["seconds"]] = result
        return result

    build_input = replay.build_model_input
    predict = replay.predict_components
    clock = SimpleNamespace(monotonic=lambda: current_time, sleep=sleep)
    with (
        patch.object(replay, "time", clock),
        patch.object(replay, "build_model_input", capture_features),
        patch.object(replay, "predict_components", capture_predictions),
        redirect_stdout(StringIO()) as terminal,
    ):
        alarms = replay.run_cycle(cycle_id, signals, bundles, variant, speed)
    if features.keys() != bundles.keys() or predictions.keys() != bundles.keys():
        raise ValueError("回放未输出全部时点")
    if not math.isclose(current_time, CYCLE_SECONDS / speed):
        raise ValueError("模拟时钟的回放时长与设定倍率不一致")
    return features, predictions, alarms, terminal.getvalue()


def alarms_at(alarms, seconds):
    # 用该时点之前的记录重建告警状态，避免拿后来更新的等级做比较。
    visible = []
    for event in alarms:
        if event["first_seconds"] <= seconds:
            updates = [update for update in event["updates"] if update["seconds"] <= seconds]
            visible.append({
                **event,
                "updates": updates,
                "final_level": updates[-1]["level"] if updates else event["first_level"],
            })
    return visible


def check_cycle(cycle_id, signals, bundles, variant):
    features, predictions, alarms, terminal = trace_cycle(cycle_id, signals, bundles, variant, 1)
    fast_features, fast_predictions, fast_alarms, fast_terminal = trace_cycle(
        cycle_id, signals, bundles, variant, 30
    )
    for seconds, frame in features.items():
        pd.testing.assert_frame_equal(frame, fast_features[seconds], check_exact=True)
    if (predictions, alarms, terminal) != (fast_predictions, fast_alarms, fast_terminal):
        raise ValueError("改变回放倍率后，源时间输出、预测或告警发生变化")

    for cutoff in (10, 30):
        changed_signals = {}
        for channel, samples in signals.items():
            changed = samples.copy()
            split = cutoff * CHANNEL_RATES[channel]
            changed[split:] += max(float(samples.std()), 1.0) * 10
            changed_signals[channel] = changed
        changed_features, changed_predictions, changed_alarms, _ = trace_cycle(
            cycle_id, changed_signals, bundles, variant, 30
        )
        for seconds, frame in features.items():
            if seconds <= cutoff:
                pd.testing.assert_frame_equal(frame, changed_features[seconds], check_exact=True)
                if predictions[seconds] != changed_predictions[seconds]:
                    raise ValueError(f"修改 {cutoff} 秒后的信号改变了 {seconds} 秒的预测")
        if alarms_at(alarms, cutoff) != alarms_at(changed_alarms, cutoff):
            raise ValueError(f"修改 {cutoff} 秒后的信号改变了此前的正式告警")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycle", type=int, nargs="+", default=[100, 101], help="待检查的周期编号")
    parser.add_argument("--output", type=Path, default=Path("artifacts/causality.json"))
    args = parser.parse_args()
    try:
        manifest = pd.read_csv("data/manifest.csv", usecols=["cycle_id", "source_row"]).set_index("cycle_id")
        rows = [int(manifest.at[cycle, "source_row"]) for cycle in args.cycle]
        channels = list(CHANNEL_RATES)
        traces = replay.read_plot_signals(Path("data/raw"), channels, rows)
        checks = []
        for variant in replay.SEGMENTS_BY_VARIANT:
            bundles = replay.load_models(Path("artifacts"), variant)
            for cycle, row in zip(args.cycle, rows):
                for condition in ("clean", "mask_fs1"):
                    signals = {
                        channel: traces[channel, row] for channel in channels
                        if condition == "clean" or channel != "FS1"
                    }
                    try:
                        check_cycle(cycle, signals, bundles, variant)
                    except (AssertionError, ValueError) as exc:
                        raise ValueError(f"{variant} / 周期 {cycle} / {condition}：{exc}") from exc
                    checks.append({"variant": variant, "cycle_id": cycle, "condition": condition, "passed": True})
        result = {"cutoffs_seconds": [10, 30], "replay_speeds": [1, 30], "clock": "simulated", "checks": checks}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"{len(checks)} 组因果检查通过，结果保存至 {args.output}。")
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"因果检查失败：{exc}\n")


if __name__ == "__main__":
    main()
