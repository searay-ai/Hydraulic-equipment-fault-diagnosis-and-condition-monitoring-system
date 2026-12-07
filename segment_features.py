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
    #
    # 1. 新建 segments，用 np.array_split(samples, segment_count) 切段。
    #    samples 已经是当前时点能看到的数据。点数不能整除时，前面的段多一个点。
    #    例如 10 个点切三段，长度为 4、3、3。
    # 2. 新建空列表 segment_means。写 for 循环遍历 segments，
    #    每轮的 segment 是一段数组。用 np.mean(segment) 计算该段均值，
    #    再用 .append() 按时间顺序存入 segment_means。
    # 3. 新建 mean_delta，用 segment_means[-1] 减去 segment_means[0]。
    #    [-1] 取最后一个值，[0] 取第一个值。把 mean_delta 追加到列表末尾。
    # 4. 返回 tuple(segment_means)，删除下面的占位代码。
    #    自测例子：对 [1, 2, 3, 4, 5, 6] 切三段，期望 (1.5, 3.5, 5.5, 4.0)；
    #    切两段，期望 (2.0, 5.0, 3.0)。
    segments = np.array_split(samples, segment_count)
    segment_means = []
    for segment in segments:
        segment_means.append(np.mean(segment))
    mean_delta = segment_means[-1] - segment_means[0]
    segment_means.append(mean_delta)
    return tuple(segment_means)
