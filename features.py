"""从一个传感器的首个工作周期提取 B0 统计特征。"""

import argparse
from pathlib import Path

import numpy as np

from prepare import CHANNEL_RATES


CYCLE_SECONDS = 60
FEATURE_NAMES = ("mean", "std", "min", "max", "rms", "slope")


def load_first_cycle(path, sample_rate):
    """读取文件第一行，返回包含一个完整周期的浮点数组。"""
    expected_samples = CYCLE_SECONDS * sample_rate
    with path.open(encoding="utf-8") as source:
        line = source.readline()
    if not line:
        raise ValueError(f"{path.name} 是空文件")

    # TODO 1：将第一行文本转换为 NumPy 数组。

    tokens = line.split()
    actual_samples = len(tokens)
    if actual_samples != expected_samples:
        raise ValueError(
            f"文件名: {path.name} 实际点数: {actual_samples} 预期点数: {expected_samples}"
        )
    values = []
    for token in tokens:
        try:
            value = float(token)
        except ValueError as exc:
            raise ValueError(f"{path.name} 第一行的 {token!r} 无法转换为数字") from exc
        values.append(value)
    samples = np.asarray(values, dtype=float)
    if not np.isfinite(samples).all():
        raise ValueError(f"{path.name} 第一行含有 NaN 或 Inf")
    return samples


def linear_slope(samples, sample_rate):
    """拟合一条直线，返回每秒变化量。"""
    if samples.size < 2:
        return 0.0

    # TODO 3：计算采样值随时间的线性趋势。

    time_seconds = np.arange(samples.size) / sample_rate
    if np.max(samples) - np.min(samples) <= 1e-12:
        return 0.0
    centered_time = time_seconds - np.mean(time_seconds)
    centered_samples = samples - np.mean(samples)
    numerator = np.sum(centered_time * centered_samples)
    denominator = np.sum(centered_time ** 2)
    return numerator / denominator


def extract_channel_features(samples, sample_rate):
    """按 FEATURE_NAMES 的顺序返回六个统计特征。"""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("samples 应是非空的一维数组")
    if not np.isfinite(samples).all():
        raise ValueError("samples 含有 NaN 或 Inf")
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate 应是有限的正数")

    # TODO 2：计算五个基础统计量，再调用 linear_slope 得到第六个值。

    mean = np.mean(samples)
    std = np.std(samples)
    minimum = np.min(samples)
    maximum = np.max(samples)
    squared_samples = np.mean(samples ** 2)
    rms = np.sqrt(squared_samples)
    slope = linear_slope(samples, sample_rate)
    return mean, std, minimum, maximum, rms, slope


def check_feature_examples():
    """用结果可手算的短序列检查特征顺序和斜率单位。"""
    cases = (
        ("常数序列", [3, 3, 3, 3], (3, 0, 3, 3, 3, 0)),
        ("等差序列", [1, 3, 5, 7], (4, np.sqrt(5), 1, 7, np.sqrt(21), 4)),
    )
    for name, samples, expected in cases:
        actual = extract_channel_features(samples, sample_rate=2)
        if not np.allclose(actual, expected):
            raise ValueError(f"{name}自测失败，得到 {actual}，预期 {expected}")
    print("常数和等差序列自测通过。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"), help="原始数据目录")
    parser.add_argument("--channel", choices=CHANNEL_RATES, default="PS1", help="传感器通道")
    args = parser.parse_args()

    sample_rate = CHANNEL_RATES[args.channel]
    path = args.data / f"{args.channel}.txt"
    try:
        samples = load_first_cycle(path, sample_rate)
        print(f"{args.channel} 首个周期的形状为 {samples.shape}，前五个值为 {samples[:5]}。")
        features = extract_channel_features(samples, sample_rate)
        for name, value in zip(FEATURE_NAMES, features):
            print(f"{name} = {value:.6g}")
        check_feature_examples()
    except (OSError, ValueError, NotImplementedError) as exc:
        parser.exit(1, f"提取特征失败：{exc}\n")


if __name__ == "__main__":
    main()
