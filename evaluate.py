"""在固定测试集上批量评测诊断与正式告警。"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from alarms import NORMAL_LEVELS, update_alarms
from build_features import OBSERVATION_SECONDS
from features import CYCLE_SECONDS
from prepare import CHANNEL_RATES
from replay import build_model_input, load_models, predict_components
from segment_features import SEGMENTS_BY_VARIANT
from train import TARGET_LEVELS, score_predictions


TEST_CYCLES = 559
TRAIN_CYCLES = 1128
NOISE_SEED = 2026
MANIFEST_COLUMNS = ("cycle_id", "source_row", "stable_flag", "split", *TARGET_LEVELS)
MASKED_CHANNELS = {
    "clean": (),
    "mask_fs1": ("FS1",),
    "mask_fs1_fs2": ("FS1", "FS2"),
}
NOISE_MULTIPLIERS = {"noise_005": 0.05, "noise_010": 0.10}


def load_test_cycles(path):
    """返回按原始行号索引的固定测试清单。"""
    manifest = pd.read_csv(path, usecols=MANIFEST_COLUMNS)
    test_cycles = manifest.loc[manifest["split"].eq("test")].sort_values("source_row")
    if len(test_cycles) != TEST_CYCLES:
        raise ValueError(f"固定测试集应有 {TEST_CYCLES} 个周期，实际有 {len(test_cycles)} 个")
    for name in ("source_row", "cycle_id"):
        values = test_cycles[name]
        if not pd.api.types.is_integer_dtype(values) or not values.is_unique or values.lt(0).any():
            raise ValueError(f"测试清单的 {name} 应为不重复的非负整数")
    return test_cycles.set_index("source_row")


def iter_signals(data_dir, source_rows):
    """顺序扫描原始文件，每次只把同一个指定周期的 14 路信号转为数组。"""
    remaining = set(source_rows)
    with ExitStack() as stack:
        files = {
            channel: stack.enter_context((data_dir / f"{channel}.txt").open(encoding="utf-8"))
            for channel in CHANNEL_RATES
        }
        for source_row, lines in enumerate(zip(*files.values(), strict=True)):
            if source_row not in remaining:
                continue
            signals = {}
            for channel, line in zip(files, lines):
                try:
                    samples = np.asarray(line.split(), dtype=float)
                except ValueError as exc:
                    raise ValueError(f"{channel} 的 source_row={source_row} 含有非数字数据") from exc
                if samples.size != CYCLE_SECONDS * CHANNEL_RATES[channel] or not np.isfinite(samples).all():
                    raise ValueError(f"{channel} 的 source_row={source_row} 点数或数值无效")
                signals[channel] = samples
            remaining.remove(source_row)
            yield source_row, signals
            if not remaining:
                return
    raise ValueError(f"原始信号缺少指定行号 {sorted(remaining)}")


def training_channel_std(data_dir, manifest_path):
    """对训练周期的原始采样点按通道计算总体标准差。"""
    manifest = pd.read_csv(manifest_path, usecols=["source_row", "split"])
    source_rows = manifest["source_row"]
    if not pd.api.types.is_integer_dtype(source_rows) or not source_rows.is_unique or source_rows.lt(0).any():
        raise ValueError("清单的 source_row 应为不重复的非负整数")
    train_rows = source_rows.loc[manifest["split"].eq("train")]
    if len(train_rows) != TRAIN_CYCLES:
        raise ValueError(f"固定训练集应有 {TRAIN_CYCLES} 个周期，实际有 {len(train_rows)} 个")

    # 合并各周期的样本数、均值和离均差平方和，无需把所有训练波形存入内存。
    moments = dict.fromkeys(CHANNEL_RATES, (0, 0.0, 0.0))
    for _, signals in iter_signals(data_dir, train_rows):
        for channel, samples in signals.items():
            count, mean, squared_deviations = moments[channel]
            new_count = count + samples.size
            delta = float(samples.mean()) - mean
            squared_deviations += float(samples.var()) * samples.size
            squared_deviations += delta**2 * count * samples.size / new_count
            mean += delta * samples.size / new_count
            moments[channel] = (new_count, mean, squared_deviations)
    return {
        channel: float(np.sqrt(squared_deviations / count))
        for channel, (count, _, squared_deviations) in moments.items()
    }


def add_gaussian_noise(signals, source_row, channel_std, multiplier):
    """对整周期加噪，按原始行号固定随机序列，供三个前缀和各模型复用。"""
    rng = np.random.default_rng([NOISE_SEED, source_row])
    return {
        channel: signals[channel] + rng.standard_normal(signals[channel].shape) * (multiplier * channel_std[channel])
        for channel in CHANNEL_RATES
    }


def evaluate_cycle(cycle, signals, bundles, variant):
    """返回一个周期的 (预测记录列表, 正式告警列表)。"""
    # TODO 1：把回放的三个诊断时点搬到批量评测中。
    #
    # 1. 新建空列表 rows，以及空字典 previous_levels、events。
    #    这些变量每次调用时都重新创建。cycle.name 是 source_row，
    #    cycle["cycle_id"] 是周期编号，cycle["stable_flag"] 是稳定性标志。
    # 2. 写 for 循环遍历 OBSERVATION_SECONDS。每次新建空字典 prefix。
    #    再写 for 循环遍历 signals.items()，取到 channel 和 samples，
    #    用 samples[:seconds * CHANNEL_RATES[channel]] 得到已经到达的信号。
    # 3. 用 bundles[seconds] 取出这个时点的模型包，调用
    #    build_model_input(prefix, bundle, variant) 得到 model_input，
    #    再调用 predict_components(model_input, bundle) 得到 predictions。
    # 4. 新建空字典 levels，写 for 循环遍历 predictions.items()。
    #    用 result["level"] 填入 levels[component]，再向 rows 追加一条字典。
    #    字典包含 cycle_id、source_row、stable_flag、seconds、component、
    #    true_label、predicted_label、scores_json。真值用 int(cycle[component])
    #    读取，只用于此处评分。得分列用 json.dumps(result["scores"]) 得到字符串。
    # 5. 处理完四个部件后，仍在时点循环内，调用
    #    update_alarms(levels, seconds, previous_levels, events)。
    #    三个时点都跑完后，再遍历 events.items()，往 alarms 列表追加
    #    {"cycle_id": int(cycle["cycle_id"]), "component": component, **event}。
    # 6. 返回 rows, alarms。单周期应有 12 条预测，首次告警秒数应是 30 或 60。
    #    删除下面的占位代码。
    rows = []
    previous_levels = {}
    events = {}
    for seconds in OBSERVATION_SECONDS:
        prefix = {}
        for channel, samples in signals.items():
            prefix[channel] = samples[:seconds * CHANNEL_RATES[channel]]

        bundle = bundles[seconds]
        model_input = build_model_input(prefix, bundle, variant)
        predictions = predict_components(model_input, bundle)
        levels = {}
        for component, result in predictions.items():
            levels[component] = result["level"]
            rows.append({
                "cycle_id": int(cycle["cycle_id"]),
                "source_row": int(cycle.name),
                "stable_flag": int(cycle["stable_flag"]),
                "seconds": seconds,
                "component": component,
                "true_label": int(cycle[component]),
                "predicted_label": result["level"],
                "scores_json": json.dumps(result["scores"])
            })
        update_alarms(levels, seconds, previous_levels, events)
    alarms = []
    for component, event in events.items():
        alarms.append({"cycle_id": int(cycle["cycle_id"]), "component": component, **event})
    return rows, alarms


def summarize_diagnosis(at_time):
    """汇总单个时点或单个稳定性子组的诊断结果。"""
    # 第一步：用固定等级顺序给每个部件单独评分。
    by_component = {}
    for component, levels in TARGET_LEVELS.items():
        part = at_time.loc[at_time["component"].eq(component)]
        macro_f1, recalls, matrix = score_predictions(
            part["true_label"], part["predicted_label"], levels
        )
        by_component[component] = {
            "labels": list(levels),
            "sample_count": len(part),
            "macro_f1": float(macro_f1),
            "recalls": recalls.tolist(),
            "confusion_matrix": matrix.tolist(),
        }

    # 第二步：每个周期只有四个等级都正确，才计为一次联合正确。
    cycle_ids = at_time["cycle_id"]
    correct = at_time["true_label"].eq(at_time["predicted_label"])
    joint_correct = correct.groupby(cycle_ids).all()

    # 第三步：在「周期 × 部件」上评价异常定位，并单独检查全正常周期。
    normal_level = at_time["component"].map(NORMAL_LEVELS)
    true_abnormal = at_time["true_label"].ne(normal_level)
    predicted_abnormal = at_time["predicted_label"].ne(normal_level)
    healthy_cycles = ~true_abnormal.groupby(cycle_ids).any()
    cycles_with_alert = predicted_abnormal.groupby(cycle_ids).any()
    return {
        "cycle_count": len(joint_correct),
        "by_component": by_component,
        "mean_macro_f1": sum(part["macro_f1"] for part in by_component.values()) / len(by_component),
        "joint_accuracy": float(joint_correct.mean()),
        "abnormal_localization": {
            "precision": float(precision_score(true_abnormal, predicted_abnormal, zero_division=0)),
            "recall": float(recall_score(true_abnormal, predicted_abnormal, zero_division=0)),
            "f1": float(f1_score(true_abnormal, predicted_abnormal, zero_division=0)),
        },
        "healthy_cycles": {
            "false_positives": int((healthy_cycles & cycles_with_alert).sum()),
            "sample_count": int(healthy_cycles.sum()),
        },
    }


def summarize_alarms(predictions, alarms):
    """在测试集的所有「周期 × 部件」对上评估正式告警。"""
    # 一个周期的真值在三个时点相同，用 60 秒记录给每个部件取一次真值。
    final_rows = predictions.loc[predictions["seconds"].eq(CYCLE_SECONDS)]
    alarm_by_pair = {
        (event["cycle_id"], event["component"]): event
        for event in alarms
    }
    true_abnormal = []
    predicted_abnormal = []
    correct_first_level = 0
    true_alarms_by_second = {30: 0, 60: 0}
    for row in final_rows.itertuples(index=False):
        abnormal = row.true_label != NORMAL_LEVELS[row.component]
        event = alarm_by_pair.get((row.cycle_id, row.component))
        has_alarm = event is not None
        true_abnormal.append(abnormal)
        predicted_abnormal.append(has_alarm)
        if abnormal and has_alarm:
            # 同一个告警可以定位正确，也可以报错具体等级。
            true_alarms_by_second[event["first_seconds"]] += 1
            if event["first_level"] == row.true_label:
                correct_first_level += 1

    paired = list(zip(true_abnormal, predicted_abnormal))
    healthy_count = true_abnormal.count(False)
    false_alarms = sum(not abnormal and has_alarm for abnormal, has_alarm in paired)
    missed_alarms = sum(abnormal and not has_alarm for abnormal, has_alarm in paired)
    true_alarm_count = sum(true_alarms_by_second.values())
    return {
        "precision": float(precision_score(true_abnormal, predicted_abnormal, zero_division=0)),
        "recall": float(recall_score(true_abnormal, predicted_abnormal, zero_division=0)),
        "f1": float(f1_score(true_abnormal, predicted_abnormal, zero_division=0)),
        "healthy_component_count": healthy_count,
        "false_alarms": false_alarms,
        "healthy_component_false_alarm_rate": false_alarms / healthy_count if healthy_count else None,
        "missed_alarms": missed_alarms,
        "true_alarms_by_first_second": true_alarms_by_second,
        "correct_first_level_count": correct_first_level,
        "alarm_level_accuracy": correct_first_level / true_alarm_count if true_alarm_count else None,
    }


def write_outputs(output_dir, predictions, alarms, metrics):
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    (output_dir / "alarms.json").write_text(
        json.dumps(alarms, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if metrics is not None:
        (output_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=SEGMENTS_BY_VARIANT, default="b0")
    parser.add_argument(
        "--condition", choices=(*MASKED_CHANNELS, *NOISE_MULTIPLIERS), default="clean",
        help="原始输入、传感器屏蔽，或 0.05/0.10 倍训练标准差的高斯噪声",
    )
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--models", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path, help="结果输出目录")
    parser.add_argument("--limit", type=int, help="只跑前 N 个测试周期，便于调试")
    parser.add_argument("--predictions-only", action="store_true", help="只导出预测和告警")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= TEST_CYCLES:
        parser.error(f"--limit 应在 1 到 {TEST_CYCLES} 之间")

    suffix = "_debug" if args.limit is not None else ""
    if args.predictions_only:
        suffix += "_predictions"
    output_dir = args.output_dir or Path("artifacts") / f"test_{args.variant}_{args.condition}{suffix}"
    try:
        cycles = load_test_cycles(args.manifest)
        bundles = load_models(args.models, args.variant)
        if args.limit is not None:
            cycles = cycles.head(args.limit)
        masked_channels = MASKED_CHANNELS.get(args.condition, ())
        noise_multiplier = NOISE_MULTIPLIERS.get(args.condition)
        channel_std = None
        condition_name = f"屏蔽 {'+'.join(masked_channels)}" if masked_channels else "原始输入"
        if noise_multiplier is not None:
            condition_name = f"高斯噪声 {noise_multiplier:.2f}σ"
            print("正在从训练周期计算各通道的标准差。", flush=True)
            channel_std = training_channel_std(args.data, args.manifest)
        print(f"{args.variant} {condition_name}，待评测测试周期数：{len(cycles)}。", flush=True)
        rows, alarms = [], []
        for source_row, signals in iter_signals(args.data, cycles.index):
            if masked_channels:
                # 在截取三个前缀前屏蔽整路信号，由已有逻辑补偿缺失特征。
                signals = {
                    channel: samples for channel, samples in signals.items()
                    if channel not in masked_channels
                }
            if channel_std is not None:
                signals = add_gaussian_noise(signals, source_row, channel_std, noise_multiplier)
            cycle_rows, cycle_alarms = evaluate_cycle(cycles.loc[source_row], signals, bundles, args.variant)
            rows.extend(cycle_rows)
            alarms.extend(cycle_alarms)
        expected_rows = len(cycles) * len(OBSERVATION_SECONDS) * len(TARGET_LEVELS)
        if len(rows) != expected_rows:
            raise ValueError(f"应有 {expected_rows} 条预测，实际有 {len(rows)} 条")
        predictions = pd.DataFrame(rows).assign(
            variant=args.variant,
            condition=args.condition,
            missing_channels=json.dumps(list(masked_channels)),
            missing_channel_count=len(masked_channels),
        )
        if predictions.duplicated(["cycle_id", "seconds", "component"]).any():
            raise ValueError("有重复的周期、时点和部件预测")
        alarm_keys = {(event["cycle_id"], event["component"]) for event in alarms}
        if len(alarm_keys) != len(alarms) or any(event["first_seconds"] not in (30, 60) for event in alarms):
            raise ValueError("存在重复告警或首次告警时点有误")

        metrics = None
        if not args.predictions_only:
            metrics = {
                "variant": args.variant, "condition": args.condition, "split": "test",
                "cycle_count": len(cycles), "limited": args.limit is not None,
                "diagnosis": {},
            }
            if channel_std is not None:
                metrics["noise"] = {
                    "seed": NOISE_SEED,
                    "multiplier": noise_multiplier,
                    "training_channel_std": channel_std,
                }
            for seconds in OBSERVATION_SECONDS:
                at_time = predictions.loc[predictions["seconds"].eq(seconds)]
                metrics["diagnosis"][str(seconds)] = {
                    "overall": summarize_diagnosis(at_time),
                    "by_stable_flag": {
                        str(flag): summarize_diagnosis(group)
                        for flag, group in at_time.groupby("stable_flag")
                    },
                }
            metrics["alarms"] = summarize_alarms(predictions, alarms)
        write_outputs(output_dir, predictions, alarms, metrics)
        print(f"已写入 {len(predictions)} 条预测和 {len(alarms)} 条正式告警，目录为 {output_dir}。")
    except (OSError, KeyError, ValueError, NotImplementedError) as exc:
        parser.exit(1, f"评测未完成：{exc}\n")


if __name__ == "__main__":
    main()
