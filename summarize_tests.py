"""汇总 B0/B1/B2 的完整独立测试结果。"""

import argparse
import json
from pathlib import Path

from evaluate import MASKED_CHANNELS, NOISE_MULTIPLIERS, TEST_CYCLES
from features import CYCLE_SECONDS
from build_features import OBSERVATION_SECONDS
from segment_features import SEGMENTS_BY_VARIANT
from train import TARGET_LEVELS


def load_results(artifacts):
    results = {}
    for variant in SEGMENTS_BY_VARIANT:
        for condition in (*MASKED_CHANNELS, *NOISE_MULTIPLIERS):
            path = artifacts / f"test_{variant}_{condition}" / "metrics.json"
            metrics = json.loads(path.read_text(encoding="utf-8"))
            if (
                metrics["variant"] != variant
                or metrics["condition"] != condition
                or metrics["split"] != "test"
                or metrics["cycle_count"] != TEST_CYCLES
                or metrics["limited"]
            ):
                raise ValueError(f"{path} 不是对应方案和条件的完整测试结果")
            results[variant, condition] = metrics

    for condition, multiplier in NOISE_MULTIPLIERS.items():
        reference = results["b0", condition]["noise"]
        if reference["multiplier"] != multiplier or any(
            results[variant, condition]["noise"] != reference for variant in SEGMENTS_BY_VARIANT
        ):
            raise ValueError(f"{condition} 的噪声参数在各方案之间不一致")
    return results


def print_table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(str(value) for value in row) + " |")


def percent(value):
    return f"{value:.2%}" if value is not None else "—"


def print_summary(results):
    robustness = []
    components = []
    clean_prefixes = []
    for (variant, condition), metrics in results.items():
        diagnosis = metrics["diagnosis"][str(CYCLE_SECONDS)]["overall"]
        alarms = metrics["alarms"]
        healthy = diagnosis["healthy_cycles"]
        robustness.append((
            variant.upper(), condition, percent(diagnosis["mean_macro_f1"]),
            percent(diagnosis["joint_accuracy"]), percent(diagnosis["abnormal_localization"]["f1"]),
            f"{healthy['false_positives']}/{healthy['sample_count']}", percent(alarms["f1"]),
            alarms["false_alarms"], alarms["missed_alarms"], percent(alarms["alarm_level_accuracy"]),
        ))
        components.append((
            variant.upper(), condition,
            *(percent(diagnosis["by_component"][part]["macro_f1"]) for part in TARGET_LEVELS),
        ))
        if condition == "clean":
            for seconds in OBSERVATION_SECONDS:
                prefix = metrics["diagnosis"][str(seconds)]["overall"]
                clean_prefixes.append((
                    variant.upper(), seconds, percent(prefix["mean_macro_f1"]),
                    percent(prefix["joint_accuracy"]), percent(prefix["abnormal_localization"]["f1"]),
                ))

    print("## 五种条件的 60 秒诊断与周期告警\n")
    print_table(
        ("方案", "条件", "平均 Macro-F1", "严格联合准确率", "异常定位 F1", "全正常周期误报",
         "告警 F1", "告警误报数", "告警漏报数", "告警等级准确率"),
        robustness,
    )
    print("\n## 60 秒逐部件 Macro-F1\n")
    print_table(("方案", "条件", *TARGET_LEVELS), components)
    print("\n## 原始输入的 10 / 30 / 60 秒诊断\n")
    print_table(("方案", "观测秒数", "平均 Macro-F1", "严格联合准确率", "异常定位 F1"), clean_prefixes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"), help="测试结果所在目录")
    args = parser.parse_args()
    try:
        print_summary(load_results(args.artifacts))
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"汇总失败：{exc}\n")


if __name__ == "__main__":
    main()
