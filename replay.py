"""本地回放液压周期，在 10、30、60 秒更新诊断并记录告警。"""

import argparse
import json
import math
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from alarms import NORMAL_LEVELS, update_alarms
from analyze_validation import read_plot_signals
from build_features import MISSING_COLUMNS, OBSERVATION_SECONDS, stat_columns_for
from features import CYCLE_SECONDS, extract_channel_features
from prepare import CHANNEL_RATES
from segment_features import SEGMENTS_BY_VARIANT, extract_segment_features
from train import TARGET_LEVELS


PLOT_CHANNELS = ("PS1", "FS1", "TS1")
PLOT_LABELS = ("PS1 (bar)", "FS1 (L/min)", "TS1 (deg C)")


def load_models(model_dir, variant):
    """读取同一方案三个观测时长的四部件模型。"""
    bundles = {}
    columns = stat_columns_for(variant) + MISSING_COLUMNS
    for seconds in OBSERVATION_SECONDS:
        path = model_dir / f"{variant}_{seconds}s.joblib"
        bundle = joblib.load(path)
        if (
            bundle["seconds"] != seconds
            or bundle.get("variant", "b0") != variant
            or tuple(bundle["feature_columns"]) != columns
            or bundle["models"].keys() != TARGET_LEVELS.keys()
        ):
            raise ValueError(f"{path.name} 的时长、特征列、方案或部件不匹配")
        bundles[seconds] = bundle
    return bundles


def build_model_input(prefix, bundle, variant):
    """根据已到达的信号构造一行与训练时相同顺序的特征表。"""
    # TODO 1：复用已有特征函数，给缺失的通道使用训练中位数。
    #
    # 1. 新建空列表 stats 和 missing_flags，一个存统计量，一个存缺失标记。
    #    新建 segment_count，值取 SEGMENTS_BY_VARIANT[variant]。
    #    写 for 循环遍历 CHANNEL_RATES.items()，取到 channel 和 sample_rate。
    # 2. 用 prefix.get(channel) 取当前前缀 samples。若 samples is None，
    #    表示该路被屏蔽。用 stat_columns_for(variant) 找出以
    #    f"{channel}_" 开头的列名，按列名从 bundle["feature_medians"] 取值。
    #    依次追加到 stats，在 missing_flags 追加 1，最后用 continue 跳到下一路。
    # 3. 有信号时，先调用 extract_channel_features(samples, sample_rate)。
    #    如果 segment_count 大于 0，再调用 extract_segment_features()，
    #    把这一路的全段统计和分段统计合起来，再用 .extend() 加入 stats。
    #    在 missing_flags 追加 0。prefix 已经按源时间截好，直接计算即可。
    # 4. 所有通道处理完后，用 stats + missing_flags 得到一行数据。
    #    创建 pd.DataFrame([这一行], columns=bundle["feature_columns"]) 并返回。
    #    完整 B0 的形状应为 (1, 98)，屏蔽 FS1 后形状相同。
    #    写完后删除下面的占位代码。
    stats = []
    missing_flags = []
    segment_count = SEGMENTS_BY_VARIANT[variant]
    stat_columns = stat_columns_for(variant)
    for channel, sample_rate in CHANNEL_RATES.items():
        samples = prefix.get(channel)
        if samples is None:
            for column in stat_columns:
                if column.startswith(f"{channel}_"):
                    stats.append(bundle["feature_medians"][column])
            missing_flags.append(1)
            continue

        stats.extend(extract_channel_features(samples, sample_rate))
        if segment_count > 0:
            stats.extend(extract_segment_features(samples, segment_count))
        missing_flags.append(0)
    return pd.DataFrame([stats + missing_flags], columns=bundle["feature_columns"])


def predict_components(model_input, bundle):
    """返回 {部件: {level: 预测等级, scores: {等级: 得分}}}。"""
    # TODO 2：用当前时长的四个分类器对这一行特征预测。
    #
    # 1. 新建空字典 predictions。写 for 循环遍历 bundle["models"].items()。
    #    每轮取到 component 和 model。
    # 2. 调用 model.predict(model_input)[0] 得到唯一一行的预测等级，
    #    用 int() 转成 Python 整数，存成 level。
    # 3. 调用 model.predict_proba(model_input)[0] 得到这一行的类别得分。
    #    新建 scores 字典，用 zip(model.classes_, probabilities) 遍历
    #    每个等级和得分。把等级转成 int、得分转成 float，再存入字典。
    #    classes_ 与概率列顺序对应，用它给得分配上正确的等级。
    # 4. 将 {"level": level, "scores": scores} 存到 predictions[component]。
    #    循环结束后返回 predictions，删除下面的占位代码。
    predictions = {}
    for component, model in bundle["models"].items():
        level = int(model.predict(model_input)[0])
        probabilities = model.predict_proba(model_input)[0]
        scores = {}
        for label, score in zip(model.classes_, probabilities):
            scores[int(label)] = float(score)
        predictions[component] = {"level": level, "scores": scores}
    return predictions


def create_plot(plt):
    figure, axes = plt.subplots(len(PLOT_CHANNELS), 1, sharex=True, figsize=(10, 7))
    figure.subplots_adjust(top=0.80, hspace=0.18)
    lines = []
    for axis, label in zip(axes, PLOT_LABELS):
        axis.set_ylabel(label)
        lines.append(axis.plot([], [])[0])
    axes[-1].set_xlabel("Source time (s)")
    axes[-1].set_xlim(0, CYCLE_SECONDS)
    plt.show(block=False)
    return figure, axes, lines


def update_plot(plot, prefix, cycle_id, seconds, status):
    figure, axes, lines = plot
    for axis, line, channel in zip(axes, lines, PLOT_CHANNELS):
        samples = prefix.get(channel)
        if samples is None:
            line.set_data([], [])
            axis.set_ylim(0, 1, auto=True)
        else:
            times = np.arange(samples.size) / CHANNEL_RATES[channel]
            line.set_data(times, samples)
            axis.relim()
            axis.autoscale_view(scalex=False)
    figure.suptitle(f"Cycle {cycle_id} | {seconds}s\n{status}")
    figure.canvas.draw_idle()


def run_cycle(cycle_id, signals, bundles, variant, speed, plt=None, plot=None):
    """推进一个独立周期，返回该周期的正式告警记录。"""
    # 每次进入函数都创建新字典，避免上一个周期的状态影响当前周期。
    previous_levels = {}
    events = {}
    missing = ", ".join(channel for channel in CHANNEL_RATES if channel not in signals)
    print(f"\n周期 {cycle_id}，缺失通道：{missing or '无'}", flush=True)
    status = f"Missing: {missing or 'none'} | Waiting for 10s"
    if plot is not None:
        update_plot(plot, {}, cycle_id, 0, status)
    started_at = time.monotonic()
    for seconds in range(1, CYCLE_SECONDS + 1):
        delay = started_at + seconds / speed - time.monotonic()
        if plot is None:
            time.sleep(max(0.0, delay))
        else:
            plt.pause(max(0.001, delay))
            if not plt.fignum_exists(plot[0].number):
                break

        # 当前曲线与推断都只接收这个前缀。回放速度只控制等待时长。
        prefix = {
            channel: samples[:seconds * CHANNEL_RATES[channel]]
            for channel, samples in signals.items()
        }
        if seconds in bundles:
            print(f"[源时间 {seconds}s] 更新诊断", flush=True)
            bundle = bundles[seconds]
            predictions = predict_components(build_model_input(prefix, bundle, variant), bundle)
            levels = {component: result["level"] for component, result in predictions.items()}
            for component, result in predictions.items():
                scores = "，".join(f"{label}={score:.3f}" for label, score in result["scores"].items())
                print(f"  {component}: 等级 {result['level']}，得分 {scores}")
            new_alarms = update_alarms(levels, seconds, previous_levels, events)
            candidates = [
                component for component, level in levels.items()
                if level != NORMAL_LEVELS[component] and component not in events
            ]
            print(f"  异常候选：{', '.join(candidates) or '无'}")
            print(f"  本次正式告警：{', '.join(new_alarms) or '无'}")
            level_text = " | ".join(
                f"{name}: {result['level']} ({result['scores'][result['level']]:.2f})"
                for name, result in predictions.items()
            )
            status = (
                f"{level_text}\nMissing: {missing or 'none'} | "
                f"Candidates: {', '.join(candidates) or 'none'} | Alarms: {', '.join(events) or 'none'}"
            )
        if plot is not None:
            update_plot(plot, prefix, cycle_id, seconds, status)
    return [{"cycle_id": cycle_id, "component": component, **event} for component, event in events.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycle", nargs="+", type=int, required=True, help="一个或多个周期编号")
    parser.add_argument("--variant", choices=SEGMENTS_BY_VARIANT, default="b0")
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--speed", type=float, default=1.0, help="回放倍速")
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--models", type=Path, default=Path("artifacts"))
    parser.add_argument("--mask", nargs="+", choices=CHANNEL_RATES, default=[], help="屏蔽的传感器")
    parser.add_argument("--no-plot", action="store_true", help="仅在终端输出诊断")
    parser.add_argument("--alarms-output", type=Path, help="将正式告警写入 JSON")
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed 应为有限的正数")

    try:
        # 回放只读取定位周期所需的两列。
        manifest = pd.read_csv(args.manifest, usecols=["cycle_id", "source_row"]).set_index("cycle_id")
        if not manifest.index.is_unique:
            raise ValueError("清单中的 cycle_id 有重复项")
        unknown = set(args.cycle) - set(manifest.index)
        if unknown:
            raise ValueError(f"清单中没有周期 {sorted(unknown)}")
        bundles = load_models(args.models, args.variant)
        channels = [channel for channel in CHANNEL_RATES if channel not in args.mask]
        plt, plot = None, None
        if not args.no_plot:
            import matplotlib.pyplot as plt
            plot = create_plot(plt)

        alarms = []
        for cycle_id in args.cycle:
            if plot is not None and not plt.fignum_exists(plot[0].number):
                break
            source_row = int(manifest.at[cycle_id, "source_row"])
            traces = read_plot_signals(args.data, channels, [source_row])
            signals = {channel: traces[channel, source_row] for channel in channels}
            alarms.extend(run_cycle(cycle_id, signals, bundles, args.variant, args.speed, plt, plot))
        if args.alarms_output is not None:
            args.alarms_output.parent.mkdir(parents=True, exist_ok=True)
            args.alarms_output.write_text(json.dumps(alarms, ensure_ascii=False, indent=2), encoding="utf-8")
        if plot is not None and plt.fignum_exists(plot[0].number):
            plt.show()
    except (OSError, KeyError, ValueError, NotImplementedError) as exc:
        parser.exit(1, f"回放未完成：{exc}\n")


if __name__ == "__main__":
    main()
