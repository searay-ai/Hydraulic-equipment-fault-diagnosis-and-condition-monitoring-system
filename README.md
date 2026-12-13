# 多传感器液压设备故障诊断与状态监测

本项目离线回放液压试验台的压力、流量、温度、振动和电机功率信号，在周期开始后的 10、30、60 秒分别输出冷却器、阀、泵和蓄能器的状态等级与类别得分。四个部件可以同时异常。同一部件在相邻两个诊断时点连续得到同一异常等级时，系统发出一次正式告警。

## 环境与数据

在项目根目录打开 PowerShell。实验运行于 Windows 和 Python 3.11，CPU 即可完成。

```powershell
conda create -n hydraulic -c conda-forge python=3.11 numpy=2.4.6 pandas=3.1.2 scikit-learn=1.9.1 matplotlib=3.11.2 joblib=1.6.0 -y
conda activate hydraulic
```

准备原始发布版压缩包，把 `profile.txt` 与 14 路传感器文件直接放到 `data/raw/`。测试使用 2,205 个 60 秒周期。数据来自 Helwig、Pignanelli 和 Schütze 的 UCI 数据集，许可为 CC BY 4.0。 [UCI 数据及下载](https://archive.ics.uci.edu/dataset/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems)

```powershell
$archive = 'condition+monitoring+of+hydraulic+systems.zip'
Get-FileHash -Algorithm SHA256 -LiteralPath $archive
Expand-Archive -LiteralPath $archive -DestinationPath 'data/raw'
python -X utf8 prepare.py --data data/raw --seed 2026
```

本次使用的压缩包 SHA-256 为 `24128AAD2EE45EEA7E6B63EBBD9992CDF25D0483A2CEBEFBFC13BC69079AF1F2`。清单按四部件状态组合分组，训练、验证、测试分别有 1,128、518、559 个周期。全正常组合的 21 个周期均在测试集。

## 方案与复现

| 方案 | 每通道特征 | 输入列数 |
| --- | --- | ---: |
| B0 | 均值、标准差、最小值、最大值、均方根、每秒线性斜率 | 98 |
| B1 | B0 加三段均值和末段均值减首段均值 | 154 |
| B2 | B0 加两段均值和末段均值减首段均值 | 140 |

输入列数均含 14 个缺失标记。每个时长分别训练四个随机森林，每个森林有 100 棵树，随机种子为 2026。缺失统计量使用对应方案和时长的训练集特征中位数填补。三个时长复用清单，所有特征在截取原采样率前缀后计算。

先重建 B0 的特征和模型。执行 PowerShell 命令后，`artifacts/` 下会出现对应时长的模型和验证预测。

```powershell
foreach ($seconds in 10, 30, 60) {
    python -X utf8 build_features.py --variant b0 --seconds $seconds --output "data/features_${seconds}s.csv"
    if ($LASTEXITCODE -ne 0) { throw "B0 特征构建失败：$seconds 秒" }
    python -X utf8 train.py --variant b0 --seconds $seconds --target all
    if ($LASTEXITCODE -ne 0) { throw "B0 训练失败：$seconds 秒" }
}
.un_full_validation.ps1
python -X utf8 analyze_validation.py
```

`run_full_validation.ps1` 构建并训练 B1/B2 的三个时长模型。`analyze_validation.py` 根据已有 B0 验证预测挑选五个误判周期并保存曲线，输出到 `artifacts/validation_errors/`。

### 回放和告警

```powershell
python -X utf8 replay.py --variant b0 --cycle 100 --speed 30 --no-plot
python -X utf8 replay.py --variant b0 --cycle 100 101 --speed 5 --mask FS1 --alarms-output artifacts/replay_alarms.json
```

默认窗口显示压力、流量和温度的已到达信号。终端输出四部件等级和类别得分。每个周期重置告警状态。同一部件每周期最多发出一次正式告警，后续等级变化会写入告警的更新记录。告警秒数从周期开始计时，表示形成诊断所需的观测时长。

### 独立测试与性能

```powershell
python -X utf8 evaluate.py --variant b0 --condition clean
.un_robustness_tests.ps1
python -X utf8 summarize_tests.py
python -X utf8 check_causality.py
.un_benchmark_repeats.ps1
```

第一条单独评测 B0 原始输入，可作为快速的全量流程检查。正式矩阵脚本依次评测 B0/B1/B2 的五种输入条件，包括完整输入、屏蔽 FS1、屏蔽 FS1+FS2、加入 `0.05σ` 或 `0.10σ` 的独立高斯噪声。每路 `σ` 仅用训练周期原始采样点计算。噪声先加到整周期，再按时长截取，固定随机种子 2026，三个方案共享扰动。复测脚本每轮使用相同的 30 个验证周期，共轮换三个运行顺序，记录各轮 P50/P95 和进程内存峰值。

## 输出位置

| 文件 | 内容 |
| --- | --- |
| `data/manifest.csv` | 周期与原始行号、部件真值、组合编号、稳定性标志和集合 |
| `data/features*.csv` | 固定列顺序的各方案、各前缀特征 |
| `artifacts/b{0,1,2}_{10,30,60}s.joblib` | 四个部件模型、观测时长、列顺序、类别、训练中位数和随机种子 |
| `artifacts/test_<方案>_<条件>/predictions.csv` | 每个「周期 × 时点 × 部件」的真值、预测、`scores_json`、`variant`、`condition`、`missing_channels`、`missing_channel_count` |
| `artifacts/test_<方案>_<条件>/alarms.json` | 正式告警的部件、首次时间、首次等级、最终等级和更新记录 |
| `artifacts/test_<方案>_<条件>/metrics.json` | 诊断、告警、稳定性分层和实验配置 |
| `artifacts/causality.json`、`artifacts/benchmark_repeats_*/` | 前缀检查与性能复测 |

`missing_channels` 是 JSON 数组，完整通道时为 `[]`。`stable_flag` 表示试验条件的稳定性，可用于分层统计。每组全量测试有 559 个周期和 6,708 条预测。`--limit` 生成调试结果，汇总脚本只读取完整测试。重跑同一方案和条件会更新同名产物。

项目仅验证了同一试验台上的未见组合，结论的适用范围为该数据集及所测扰动。实验由课程任务书规定，开发中使用了 AI 辅助代码编写、调试与文档整理。
