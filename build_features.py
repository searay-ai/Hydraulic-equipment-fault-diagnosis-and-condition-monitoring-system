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
    #
    # 1. 用 set(source_rows) 创建 wanted_rows，方便判断一个行号是否需要读取。
    #    再创建空字典 features_by_row，用来保存每个目标周期的六项特征。
    # 2. 用 with path.open(encoding="utf-8") as source 打开文件。写一个
    #    for 循环遍历 enumerate(source, start=0)，得到 row_index 和 line。
    #    清单的 source_row 从 0 开始，所以第一行的 row_index 应是 0。
    #    如果 row_index 不在 wanted_rows 中，用 continue 跳过该行。
    # 3. 对目标行，用 line.split() 得到 tokens。比较 len(tokens) 和
    #    expected_samples。点数不同就抛出 ValueError，注明文件名和原始行号。
    #    参考 features.py 的 load_first_cycle，用 for 循环将 token 转成
    #    float 并收集到 values，再用 np.asarray(values, dtype=float) 得到 samples。
    #    如果转换失败，把文件名、原始行号和出错的 token 写进错误信息。
    # 4. 调用 extract_channel_features(samples, sample_rate)，将返回值存入
    #    features_by_row[row_index]。这个函数也会拒绝 NaN 和 Inf。
    #    当字典中的条目数等于 len(wanted_rows) 时，可以用 break 提前结束读取。
    # 5. 读完后检查所有目标行是否都找到了。可以用
    #    wanted_rows - features_by_row.keys() 得到缺失的行号。
    #    如有缺失，抛出带文件名的 ValueError。否则返回 features_by_row。
    #    写完后删除下面的占位代码。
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
    #
    # 1. 新建空字典 stats_by_row。遍历 source_rows，每次用 source_row
    #    作为键，给它单独创建一个空列表，存放该周期的统计特征。
    # 2. 写 for 循环遍历 CHANNEL_RATES.items()，拿到 channel 和 sample_rate。
    #    用 data_dir / f"{channel}.txt" 构造 path，然后调用 TODO 1 的
    #    read_channel_features(path, sample_rate, source_rows) 得到 channel_features。
    #    把这个调用放在按通道的外层循环里，每个文件就只会打开一次。
    # 3. 在通道循环内，再写一个 for 遍历 source_rows。用同一个 source_row
    #    取出 channel_features 中的六项特征，并用 .extend() 把它们加入
    #    stats_by_row[source_row]。这样各通道特征与 STAT_COLUMNS 的顺序一致。
    # 4. 处理完所有通道后，创建空列表 feature_rows。遍历 source_rows，
    #    从 stats_by_row 取出当前周期的 len(STAT_COLUMNS) 个统计量。
    #    为完整输入追加 len(MISSING_COLUMNS) 个 0，再用 .append() 把
    #    这一行加入 feature_rows。缺失标记全部放在统计特征之后。
    # 5. 返回 feature_rows，删除下面的占位代码。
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
