"""B1/B2 的分段特征定义与计算练习。"""

import numpy as np


SEGMENTS_BY_VARIANT = {"b0": 0, "b1": 3, "b2": 2}


def segment_feature_names(segment_count):
    """返回单路信号新增特征的名称，顺序与计算函数一致。"""
    if segment_count == 0:
        return ()
    return tuple(f"segment_{number}_mean" for number in range(1, segment_count + 1)) + (
        "last_minus_first_mean",
    )


def extract_segment_features(samples, segment_count):
    """返回各段均值，最后一项为末段均值减首段均值。"""
    # TODO：只在传入的观测前缀内计算分段特征。

    segments = np.array_split(samples, segment_count)
    segment_means = []
    for segment in segments:
        segment_means.append(np.mean(segment))
    mean_delta = segment_means[-1] - segment_means[0]
    segment_means.append(mean_delta)
    return tuple(segment_means)
