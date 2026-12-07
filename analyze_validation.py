"""从三个 B0 预测文件筛选验证集误判周期，导出对照表和原始信号图。"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from build_features import OBSERVATION_SECONDS
from features import CYCLE_SECONDS
from prepare import CHANNEL_RATES


PREDICTION_COLUMNS = ("source_row", "split", "seconds", "component", "true_label", "predicted_label")
PREDICTION_NAMES = [f"pred_{seconds}s" for seconds in OBSERVATION_SECONDS]


def load_validation_comparison(prediction_dir):
    """按原始行号和部件对齐，把三个时长的预测放到同一行。"""
    tables = []
    for seconds in OBSERVATION_SECONDS:
        path = prediction_dir / f"b0_{seconds}s_predictions.csv"
        table = pd.read_csv(path, usecols=PREDICTION_COLUMNS)
        if table.empty or not table["split"].eq("val").all() or not table["seconds"].eq(seconds).all():
            raise ValueError(f"{path.name} 中的集合或观测时长不符合预期")
        tables.append(table)
    combined = pd.concat(tables, ignore_index=True)
    wide = combined.pivot(
        index=["source_row", "component", "true_label"],
        columns="seconds",
        values="predicted_label",
    )
    if wide.isna().any().any():
        raise ValueError("三个预测文件的周期、部件或真值不一致")
    wide.columns = PREDICTION_NAMES
    return wide.reset_index()


def select_error_cases(comparison, limit):
    """返回最多 limit 个不同周期，每行列出一个主要诊断错误。"""
    # TODO：优先找阀的短时正确、长时误判案例，再补充蓄能器误报和其他错误。
    #
    # 1. 新建 valve_mask，用 & 连接四个条件，每个条件用括号包起来：
    #    component 等于 "valve"，true_label 等于 90，pred_10s 等于 true_label，
    #    pred_60s 不等于 true_label。用 comparison.loc[valve_mask] 得到 valve_cases。
    # 2. 再创建 accumulator_mask：component 等于 "accumulator"，
    #    true_label 等于 130，pred_60s 等于 90。筛出 accumulator_cases。
    # 3. 新建 error_mask，找 60 秒预测与真值不同的记录，筛出 other_cases。
    #    这批记录在优先案例不足时补足名额。
    # 4. 用 pd.concat() 依次拼接 valve_cases.head(2)、accumulator_cases.head(2)
    #    和 other_cases。每类先取两个，默认五个案例里就能观察到不同错误。
    #    用 .drop_duplicates(subset="source_row") 保留每个周期第一次出现的记录，
    #    再用 .head(limit) 取前 limit 行并返回。删除下面的占位代码。
    component = comparison["component"]
    true_label = comparison["true_label"]
    pred_10s = comparison["pred_10s"]
    pred_60s = comparison["pred_60s"]

    valve_mask = (component == "valve") & (true_label == 90) & (pred_10s == true_label) & (pred_60s != true_label)
    valve_cases = comparison.loc[valve_mask]
    accumulator_mask = (component == "accumulator") & (true_label == 130) & (pred_60s == 90)
    accumulator_cases = comparison.loc[accumulator_mask]
    error_mask = (pred_60s != true_label)
    other_cases = comparison.loc[error_mask]
    candidates = pd.concat(
        [valve_cases.head(2), accumulator_cases.head(2), other_cases],
        ignore_index=True
    )
    unique_cases = candidates.drop_duplicates(subset="source_row")
    return unique_cases.head(limit)


def read_plot_signals(data_dir, channels, source_rows):
    """每路文件顺序读一次，保留所选周期的完整原始信号。"""
    traces = {}
    wanted = set(source_rows)
    for channel in channels:
        path = data_dir / f"{channel}.txt"
        seen = set()
        with path.open(encoding="utf-8") as source:
            for row_index, line in enumerate(source):
                if row_index not in wanted:
                    continue
                signal = np.asarray(line.split(), dtype=float)
                if signal.size != CYCLE_SECONDS * CHANNEL_RATES[channel] or not np.isfinite(signal).all():
                    raise ValueError(f"{path.name} 的 source_row={row_index} 采样数据无效")
                traces[channel, row_index] = signal
                seen.add(row_index)
                if seen == wanted:
                    break
        if seen != wanted:
            raise ValueError(f"{path.name} 缺少原始行号 {sorted(wanted - seen)}")
    return traces


def save_case_plots(cases, channels, traces, output_dir):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    for case in cases.itertuples(index=False):
        figure = Figure(figsize=(10, 2.2 * len(channels) + 1), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots(len(channels), 1, sharex=True, squeeze=False)[:, 0]
        for axis, channel in zip(axes, channels):
            signal = traces[channel, case.source_row]
            time = np.arange(signal.size) / CHANNEL_RATES[channel]
            axis.plot(time, signal)
            for seconds in OBSERVATION_SECONDS:
                axis.axvline(seconds, linestyle="--", linewidth=1, color="0.5")
            axis.set_ylabel(channel)
        axes[-1].set_xlabel("Time (s)")
        axes[-1].set_xlim(0, CYCLE_SECONDS)
        figure.suptitle(
            f"row={case.source_row} | {case.component} | true={case.true_label} | "
            f"predictions at 10/30/60 s: {case.pred_10s}/{case.pred_30s}/{case.pred_60s}"
        )
        figure.savefig(output_dir / f"row_{case.source_row}.png", dpi=130)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("artifacts"), help="B0 验证预测目录")
    parser.add_argument("--data", type=Path, default=Path("data/raw"), help="原始数据目录")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/validation_errors"))
    parser.add_argument("--limit", type=int, default=5, help="分析周期数")
    parser.add_argument("--channels", nargs="+", choices=CHANNEL_RATES, default=["PS1", "FS1", "TS1"])
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit 应为正整数")
    try:
        comparison = load_validation_comparison(args.predictions)
        print(f"已将三个时长的 {len(comparison)} 条验证记录对齐。", flush=True)
        cases = select_error_cases(comparison, args.limit)
        if len(cases) != args.limit or cases["source_row"].duplicated().any():
            raise ValueError(f"应选出 {args.limit} 个不重复的原始周期")
        traces = read_plot_signals(args.data, args.channels, cases["source_row"])
        args.output_dir.mkdir(parents=True, exist_ok=True)
        cases.to_csv(args.output_dir / "cases.csv", index=False)
        save_case_plots(cases, args.channels, traces, args.output_dir)
        print(f"案例表和曲线已写入 {args.output_dir}。")
    except (OSError, ValueError, NotImplementedError) as exc:
        parser.exit(1, f"错误分析未完成：{exc}\n")


if __name__ == "__main__":
    main()
