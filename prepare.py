"""检查液压数据集，按状态组合划分周期并生成 manifest.csv。"""

import argparse
import csv
import math
import numpy as np
from collections import Counter
from pathlib import Path


EXPECTED_CYCLES = 2205
SPLIT_SEED = 2026
HEALTHY_GROUP = (100, 100, 0, 130)
CHANNEL_RATES = {
    **dict.fromkeys(("PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1"), 100),
    **dict.fromkeys(("FS1", "FS2"), 10),
    **dict.fromkeys(("TS1", "TS2", "TS3", "TS4", "VS1"), 1),
}
MANIFEST_FIELDS = (
    "cycle_id", "source_row", "cooler", "valve", "pump", "accumulator",
    "group_id", "stable_flag", "split",
)


def load_profile(path):
    """按原始顺序读取四列部件标签和一列稳定性标志。"""
    profile = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                row = tuple(int(value) for value in line.split())
            except ValueError as exc:
                raise ValueError(f"{path.name} 第 {line_number} 行应为整数") from exc
            if len(row) != 5 or row[4] not in (0, 1):
                raise ValueError(f"{path.name} 第 {line_number} 行的列数或稳定性标志有误")
            profile.append(row)
    if len(profile) != EXPECTED_CYCLES:
        raise ValueError(f"{path.name} 有 {len(profile)} 行，预期 {EXPECTED_CYCLES} 行")
    return profile


def validate_sensor_files(data_dir, expected_cycles):
    """校验 14 路传感器文件。成功时返回 None，发现问题时抛出异常。"""
    # TODO 1：从外到内写三个循环，分别处理通道、文件中的行、行中的值。
    #
    # 1. 写一个 for 循环遍历 CHANNEL_RATES.items()。每次取到两个变量：
    #    channel 是通道名（例如 "PS1"），rate 是每秒采样点数（例如 100）。
    #    在循环里创建 path，用 data_dir / f"{channel}.txt" 拼出文件路径。
    #    创建 expected_samples，保存一行应有的采样点数（60 * rate）。
    # 2. 每打开一个新文件前，将 row_count 初始化为 0，用来数该文件的行。
    #    参考上面的 load_profile，用 with path.open(...) 打开文件。
    #    在 with 内写 for 循环，遍历 enumerate(source, start=1)。
    #    每次取到 line_number（从 1 开始的行号）和 line（这一行的文本）。
    # 3. 在逐行循环里，让 row_count 加 1，再用 line.split() 得到 tokens。
    #    每个 token 是一个采样点的字符串。比较 len(tokens) 与 expected_samples。
    #    如果数量不对，抛出 ValueError，写明通道、行号、实际值和预期值。
    #    空行分割后长度为 0，也会进入这个检查。
    # 4. 在逐行循环里再写一个 for 循环遍历 tokens。用 float(token) 得到 value。
    #    可以用 try/except ValueError 捕获无法转换的文本，补上通道和行号再报错。
    #    NaN 和 Inf 能被 float 转换，所以还要检查 math.isfinite(value)；
    #    返回 False 时抛出 ValueError。记得在文件顶部添加 import math。
    # 5. 读完当前文件后，在逐行循环外、通道循环内比较 row_count 与 expected_cycles。
    #    不相等就报错。全部通道通过时，函数可以自然结束。
    #    写完后删除下面这行占位代码。
    for channel, rate in CHANNEL_RATES.items():
        path = data_dir / f"{channel}.txt"
        expected_samples = 60 * rate
        row_count = 0
        with path.open(encoding="utf-8") as file:

            # 处理文件中的行
            for line_number, line in enumerate(file, start=1):
                row_count += 1
                tokens = line.split()
                if len(tokens) != expected_samples:
                    raise ValueError(
                        f"{channel} 第 {line_number} 行有 {len(tokens)} 个采样点，"
                        f"预期 {expected_samples} 个"
                    )

                # 处理行中的值
                for token in tokens:
                    try:
                        value = float(token)
                    except ValueError as exc:
                        raise ValueError(
                            f"{channel} 第 {line_number} 行的 {token!r} 无法转换为数字"
                        ) from exc
                    if not math.isfinite(value):
                        raise ValueError(
                            f"{channel} 第 {line_number} 行含有非有限值 {token!r}"
                        )

            if row_count != EXPECTED_CYCLES:
                raise ValueError(
                    f"{channel} 有 {row_count} 行，预期 {expected_cycles} 行"
                )


def assign_group_splits(profile, seed):
    """返回 {四部件标签元组: 'train' / 'val' / 'test'}。"""
    # TODO 2：先准备组合列表，再把组合映射到三个集合。
    #
    # 1. 新建空集合 unique_groups（用 set()）。写 for 循环遍历 profile，
    #    每次拿到一行 row。用 row[:4] 取前四个标签，再用集合的 .add() 加入。
    #    例如 (3, 100, 0, 130, 1) 只取 (3, 100, 0, 130)。集合会自动去重。
    # 2. 对 unique_groups 调用 sorted()，把排序后的列表存为 groups。
    #    先确认 HEALTHY_GROUP 在列表中，然后用 .remove() 取出它。
    #    取出前应有 144 个组合，取出后应有 143 个。
    # 3. 在文件顶部添加 import numpy as np。用 np.random.default_rng(seed)
    #    创建 rng，再用 rng.permutation(len(groups)) 生成打乱后的索引。
    #    新建空列表 shuffled_groups。写 for 循环遍历这些索引，每次用
    #    groups[index] 找到对应的原始组合，再用 .append() 加入新列表。
    # 4. 用切片得到三个列表：训练 [:86]，验证 [86:115]，测试 [115:]。
    #    例如 [86:115] 从下标 86 开始、到 115 之前，共 29 个组合。
    #    在测试列表末尾用 .append() 放回 HEALTHY_GROUP。
    # 5. 新建空字典 split_by_group（用 {}）。分别遍历三个列表，把当前
    #    组合 group 作为键，值分别写成 "train"、"val" 或 "test"。
    #    例如训练循环内可写 split_by_group[group] = "train"。
    #    最后 return split_by_group，并删除下面这行占位代码。
    unique_groups = set()
    for row in profile:
        unique_groups.add(row[:4])
    groups = sorted(unique_groups)
    if HEALTHY_GROUP not in groups:
        raise ValueError("标签中缺少全正常组合")
    groups.remove(HEALTHY_GROUP)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(groups))
    shuffled_groups = []
    for index in indices:
        shuffled_groups.append(groups[index])
    train = shuffled_groups[:86]
    val = shuffled_groups[86:115]
    test = shuffled_groups[115:]
    test.append(HEALTHY_GROUP)
    split_by_group = {}
    for group in train:
        split_by_group[group] = "train"
    for group in val:
        split_by_group[group] = "val"
    for group in test:
        split_by_group[group] = "test"
    return split_by_group


def check_split(profile, split_by_group, seed):
    """在写文件前检查 TODO 2 的返回值。"""
    groups = {row[:4] for row in profile}
    if len(groups) != 144:
        raise ValueError(f"原始数据有 {len(groups)} 种组合，预期 144 种")
    if groups != split_by_group.keys():
        raise ValueError("划分字典必须覆盖数据中恰好出现的全部组合")
    if split_by_group[HEALTHY_GROUP] != "test":
        raise ValueError("全正常组合应归入测试集")

    group_counts = Counter(split_by_group.values())
    if group_counts != {"train": 86, "val": 29, "test": 29}:
        raise ValueError(f"组合数不符合任务书：{dict(group_counts)}")

    cycle_counts = Counter(split_by_group[row[:4]] for row in profile)
    if seed == SPLIT_SEED and cycle_counts != {"train": 1128, "val": 518, "test": 559}:
        raise ValueError(f"固定划分的周期数有误：{dict(cycle_counts)}")
    return group_counts, cycle_counts


def write_manifest(path, profile, split_by_group):
    """按原始顺序写出清单；cycle_id 和 source_row 均从 0 开始。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(MANIFEST_FIELDS)
        for source_row, row in enumerate(profile):
            group = row[:4]
            group_id = "_".join(map(str, group))
            writer.writerow((source_row, source_row, *group, group_id, row[4], split_by_group[group]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"), help="原始数据目录")
    parser.add_argument("--seed", type=int, default=SPLIT_SEED, help="组合划分的随机种子")
    parser.add_argument("--output", type=Path, default=Path("data/manifest.csv"), help="清单输出路径")
    args = parser.parse_args()

    try:
        profile = load_profile(args.data / "profile.txt")
        print(f"已读取 {len(profile)} 个周期的标签。")
        validate_sensor_files(args.data, len(profile))
        split_by_group = assign_group_splits(profile, args.seed)
        group_counts, cycle_counts = check_split(profile, split_by_group, args.seed)
        write_manifest(args.output, profile, split_by_group)
    except (OSError, ValueError, NotImplementedError) as exc:
        parser.exit(1, f"准备数据失败：{exc}\n")

    for split in ("train", "val", "test"):
        print(f"{split}: {group_counts[split]} 组，{cycle_counts[split]} 个周期")
    print(f"清单已写入 {args.output}")


if __name__ == "__main__":
    main()
