"""训练指定方案和观测时长的模型，保存模型和逐周期验证预测。"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from build_features import (
    FEATURE_COLUMNS, MISSING_COLUMNS, OBSERVATION_SECONDS, feature_table_path, stat_columns_for,
)
from features import CYCLE_SECONDS
from prepare import SPLIT_SEED
from segment_features import SEGMENTS_BY_VARIANT


TARGET_LEVELS = {
    "cooler": (100, 20, 3),
    "valve": (100, 90, 80, 73),
    "pump": (0, 1, 2),
    "accumulator": (130, 115, 100, 90),
}


def load_training_table(features_path, manifest_path, feature_columns=FEATURE_COLUMNS):
    """按 source_row 一对一合并特征和标签，检查两侧周期是否匹配。"""
    features = pd.read_csv(features_path, usecols=["source_row", *feature_columns])
    manifest = pd.read_csv(manifest_path, usecols=["source_row", "split", *TARGET_LEVELS])
    if features["source_row"].isna().any() or manifest["source_row"].isna().any():
        raise ValueError("特征表或清单的 source_row 有空值")

    table = features.merge(manifest, on="source_row", how="inner", validate="one_to_one")
    if table.empty or len(table) != len(features) or len(table) != len(manifest):
        raise ValueError("特征表与清单的 source_row 不完全匹配")
    return table


def select_train_and_val(table, target, feature_columns=FEATURE_COLUMNS):
    """返回 X_train、y_train、X_val、y_val，模型输入按固定列顺序排列。"""
    # TODO 1：根据 split 选出训练行和验证行，再分别取输入和标签。

    train_mask = table["split"] == "train"
    val_mask = table["split"] == "val"
    train_rows = table.loc[train_mask]
    val_rows = table.loc[val_mask]
    if len(train_rows) != 1128:
        raise ValueError(f"应有 1128 个训练周期，实际有 {len(train_rows)} 个训练周期")
    if len(val_rows) != 518:
        raise ValueError(f"应有 518 个验证周期，实际有 {len(val_rows)} 个验证周期")
    feature_names = list(feature_columns)
    x_train = train_rows[feature_names]
    x_val = val_rows[feature_names]
    y_train = train_rows[target]
    y_val = val_rows[target]
    return x_train, y_train, x_val, y_val


def fit_forest(x_train, y_train):
    """拟合并返回一个随机森林分类器。"""
    # TODO 2：用训练集拟合分类器。

    model = RandomForestClassifier(n_estimators=100, random_state=SPLIT_SEED)
    model.fit(x_train, y_train)
    return model


def score_predictions(y_val, predictions, levels):
    """返回 Macro-F1、逐等级召回率和混淆矩阵。"""
    # TODO 3：按固定的部件等级顺序计算验证指标。

    macro_f1 = f1_score(y_val, predictions, labels=levels, average="macro", zero_division=0)
    recalls = recall_score(y_val, predictions, labels=levels, average=None, zero_division=0)
    matrix = confusion_matrix(y_val, predictions, labels=levels)
    return macro_f1, recalls, matrix


def make_prediction_table(source_rows, target, y_val, predictions, model, X_val, seconds):
    """每行记录一个周期和一个部件，得分列按实际类别命名。"""
    result = pd.DataFrame({
        "source_row": source_rows.to_numpy(),
        "split": "val",
        "seconds": seconds,
        "component": target,
        "true_label": y_val.to_numpy(),
        "predicted_label": predictions,
    })
    scores = model.predict_proba(X_val)
    for index, label in enumerate(model.classes_):
        result[f"score_{label}"] = scores[:, index]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, help="特征表，默认按方案和秒数选择")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"), help="周期清单")
    parser.add_argument("--target", choices=(*TARGET_LEVELS, "all"), default="cooler", help="要诊断的部件")
    parser.add_argument("--seconds", type=int, choices=OBSERVATION_SECONDS, default=CYCLE_SECONDS, help="观测前缀秒数")
    parser.add_argument("--variant", choices=SEGMENTS_BY_VARIANT, default="b0", help="特征方案")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"), help="模型和预测的输出目录")
    args = parser.parse_args()
    targets = tuple(TARGET_LEVELS) if args.target == "all" else (args.target,)
    features_path = args.features or feature_table_path(args.seconds, args.variant)
    stat_columns = stat_columns_for(args.variant)
    feature_columns = stat_columns + MISSING_COLUMNS
    run_name = f"{args.variant}_{args.seconds}s"
    if args.target != "all":
        run_name += f"_{args.target}"

    try:
        table = load_training_table(features_path, args.manifest, feature_columns)
        print(f"已对齐 {len(table)} 个周期。", flush=True)
        models = {}
        prediction_tables = []
        # 只从训练周期拟合统计量的补偿值，缺失标记保留原值。
        medians = table.loc[table["split"] == "train", list(stat_columns)].median()
        if not np.isfinite(medians.to_numpy()).all():
            raise ValueError("训练集存在无法计算有限中位数的统计特征")
        for target in targets:
            print(f"\n当前部件为 {target}。", flush=True)
            X_train, y_train, X_val, y_val = select_train_and_val(table, target, feature_columns)
            if X_train.empty or X_val.empty:
                raise ValueError("训练集和验证集均需要至少一个周期")
            X_train = X_train.fillna(medians)
            X_val = X_val.fillna(medians)
            print(f"训练输入形状为 {X_train.shape}，验证输入形状为 {X_val.shape}。", flush=True)
            model = fit_forest(X_train, y_train)
            predictions = model.predict(X_val)
            levels = TARGET_LEVELS[target]
            macro_f1, recalls, matrix = score_predictions(y_val, predictions, levels)
            models[target] = model
            prediction_tables.append(make_prediction_table(
                table.loc[X_val.index, "source_row"], target, y_val, predictions, model, X_val, args.seconds
            ))

            print(f"验证集 Macro-F1 为 {macro_f1:.4f}。")
            for level, recall in zip(levels, recalls):
                print(f"等级 {level} 的召回率为 {recall:.4f}。")
            print(f"混淆矩阵的行和列均按等级 {levels} 排列。")
            print(matrix)

        results = pd.concat(prediction_tables, ignore_index=True)
        if args.target == "all":
            correct = results["true_label"].eq(results["predicted_label"])
            joint = correct.groupby(results["source_row"]).all().mean()
            print(f"验证集严格联合准确率为 {joint:.4f}。")

        args.output_dir.mkdir(parents=True, exist_ok=True)
        model_path = args.output_dir / f"{run_name}.joblib"
        predictions_path = args.output_dir / f"{run_name}_predictions.csv"
        joblib.dump({
            "models": models,
            "feature_columns": feature_columns,
            "target_levels": {target: TARGET_LEVELS[target] for target in targets},
            "feature_medians": medians.to_dict(),
            "seconds": args.seconds,
            "random_seed": SPLIT_SEED,
            "variant": args.variant,
        }, model_path)
        results.to_csv(predictions_path, index=False)
        print(f"模型已保存至 {model_path}。")
        print(f"已导出 {len(results)} 条验证预测至 {predictions_path}。")
    except (OSError, ValueError, NotImplementedError) as exc:
        parser.exit(1, f"训练流程未完成：{exc}\n")


if __name__ == "__main__":
    main()
