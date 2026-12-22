"""按清单对齐 14 路信号，为每个周期构建指定观测时长的特征。"""

import argparse
import csv
from pathlib import Path

import numpy as np

from features import CYCLE_SECONDS, FEATURE_NAMES, extract_channel_features
from prepare import CHANNEL_RATES
from segment_features import SEGMENTS_BY_VARIANT, extract_segment_features, segment_feature_names


OBSERVATION_SECONDS = (10, 30, CYCLE_SECONDS)
STAT_COLUMNS = tuple(
    f"{channel}_{feature}"
    for channel in CHANNEL_RATES
    for feature in FEATURE_NAMES
)
MISSING_COLUMNS = tuple(f"{channel}_missing" for channel in CHANNEL_RATES)
FEATURE_COLUMNS = STAT_COLUMNS + MISSING_COLUMNS


def stat_columns_for(variant):
    segment_names = segment_feature_names(SEGMENTS_BY_VARIANT[variant])
    return tuple(
        f"{channel}_{feature}"
        for channel in CHANNEL_RATES
        for feature in (*FEATURE_NAMES, *segment_names)
    )


def feature_table_path(seconds, variant):
    suffix = "" if variant == "b0" else f"_{variant}"
    return Path(f"data/features{suffix}_{seconds}s.csv")


def load_source_rows(manifest_path, limit):
    """读取从 0 开始的原始行号，保留清单中的顺序。"""
    source_rows = []
    with manifest_path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if "source_row" not in (reader.fieldnames or ()):
            raise ValueError(f"{manifest_path.name} 缺少 source_row 列")
        for line_number, row in enumerate(reader, start=2):
            try:
                source_row = int(row["source_row"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{manifest_path.name} 第 {line_number} 行的 source_row 应为整数"
                ) from exc
            if source_row < 0:
                raise ValueError(f"{manifest_path.name} 第 {line_number} 行的 source_row 不能为负数")
            source_rows.append(source_row)
            if limit is not None and len(source_rows) == limit:
                break
    if not source_rows:
        raise ValueError(f"{manifest_path.name} 没有周期记录")
    if len(set(source_rows)) != len(source_rows):
        raise ValueError(f"{manifest_path.name} 存在重复的 source_row")
    return source_rows


def read_channel_features(path, sample_rate, source_rows, seconds=CYCLE_SECONDS, segment_count=0):
    """顺序读取一个通道，只用指定前缀计算统计特征。"""
    if seconds not in OBSERVATION_SECONDS:
        raise ValueError(f"观测时长须为 {OBSERVATION_SECONDS} 秒之一")
    expected_samples = CYCLE_SECONDS * sample_rate
    observed_samples = seconds * sample_rate

    # TODO 1：一次打开一个传感器文件，提取指定周期的特征。

    wanted_rows = set(source_rows)
    features_by_row = {}
    with path.open(encoding = "utf-8") as source:
        for row_index, line in enumerate(source, start=0):
            if row_index not in wanted_rows:
                continue
            tokens = line.split()
            if len(tokens) != expected_samples:
                raise ValueError(f"采样点数校验失败，文件名: {path.name} 原始行号: {row_index}")
            values = []
            for token in tokens[:observed_samples]:
                try:
                    value = float(token)
                except ValueError as exc:
                    raise ValueError(f"{path.name} 第 {row_index} 行的 {token!r} 无法转换为数字") from exc
                values.append(value)
            samples = np.asarray(values, dtype=float)
            features = extract_channel_features(samples, sample_rate)
            if segment_count:
                features += extract_segment_features(samples, segment_count)
            features_by_row[row_index] = features
            if len(features_by_row) == len(wanted_rows):
                break

        missing_rows = wanted_rows - features_by_row.keys()
        if missing_rows:
            raise ValueError(f"{path.name} 缺少原始行号：{sorted(missing_rows)}")
        return features_by_row


def build_feature_rows(data_dir, source_rows, seconds=CYCLE_SECONDS, variant="b0"):
    """按清单顺序返回统计特征和 14 个缺失标记。"""
    segment_count = SEGMENTS_BY_VARIANT[variant]
    stat_columns = stat_columns_for(variant)
    # TODO 2：拼接同一周期的 14 路特征。

    stats_by_row = {}
    for source_row in source_rows:
        stats_by_row[source_row] = []
    for channel, sample_rate in CHANNEL_RATES.items():
        path = data_dir / f"{channel}.txt"
        channel_features = read_channel_features(path, sample_rate, source_rows, seconds, segment_count)
        for source_row in source_rows:
            stats_by_row[source_row].extend(channel_features[source_row])
    feature_rows = []
    for source_row in source_rows:
        stats = stats_by_row[source_row]
        if len(stats) != len(stat_columns):
            raise ValueError(f"特征长度校验失败：source_row= {source_row}")
        missing_flags = [0] * len(MISSING_COLUMNS)
        feature_rows.append(stats + missing_flags)
    return feature_rows


def write_features(path, source_rows, feature_rows, feature_columns=FEATURE_COLUMNS):
    """写入带原始行号的特征表，方便后续与清单对齐。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(("source_row", *feature_columns))
        for source_row, row in zip(source_rows, feature_rows):
            writer.writerow((source_row, *row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"), help="原始数据目录")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"), help="周期清单")
    parser.add_argument("--seconds", type=int, choices=OBSERVATION_SECONDS, default=CYCLE_SECONDS, help="观测前缀秒数")
    parser.add_argument("--variant", choices=SEGMENTS_BY_VARIANT, default="b0", help="特征方案")
    parser.add_argument("--limit", type=int, help="只处理清单中的前 N 个周期")
    parser.add_argument("--output", type=Path, help="特征 CSV 输出路径")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 应为正整数")

    try:
        source_rows = load_source_rows(args.manifest, args.limit)
        print(f"已从清单选中 {len(source_rows)} 个周期，首个 source_row 为 {source_rows[0]}。", flush=True)
        feature_columns = stat_columns_for(args.variant) + MISSING_COLUMNS
        feature_rows = build_feature_rows(args.data, source_rows, args.seconds, args.variant)
        if len(feature_rows) != len(source_rows) or any(
            len(row) != len(feature_columns) for row in feature_rows
        ):
            raise ValueError("特征表的行数或列数与预期不符")
        print(f"特征矩阵形状为 ({len(feature_rows)}, {len(feature_columns)})。")
        for name, value in zip(feature_columns[:len(FEATURE_NAMES)], feature_rows[0]):
            print(f"{name} = {value:.6g}")
        if args.output is not None:
            write_features(args.output, source_rows, feature_rows, feature_columns)
            print(f"特征已写入 {args.output}")
    except (OSError, ValueError, NotImplementedError) as exc:
        parser.exit(1, f"构建特征失败：{exc}\n")


if __name__ == "__main__":
    main()
