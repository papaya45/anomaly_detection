"""
CICIDS 2017 多元分類 - XGBoost 訓練
輸入：./pre_processed/cleaned.csv
輸出：./model_output/xgboost/

基礎參數
{
    "n_estimators": 100,
    "max_depth": 8,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_jobs": -1,
    "random_state": 42,
    "verbosity": 1,
    "tree_method": "hist",   # 速度較快
}
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 設定區
# ============================================================
INPUT_PATH  = "./pre_processed/cleaned.csv"
OUTPUT_DIR  = "./model_output/xgboost"

TEST_SIZE   = 0.2
RANDOM_SEED = 42
SMOTE_TARGET_RATIO = 0.05  # 少數類別補到最多類別的 10%

XGB_PARAMS = {
    "n_estimators": 100,
    "max_depth": 8,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_jobs": -1,
    "random_state": RANDOM_SEED,
    "verbosity": 1,
    "tree_method": "hist",   # 速度較快
}
# ============================================================


def load_data():
    print("[Step 1] 載入資料...")
    df = pd.read_csv(INPUT_PATH, low_memory=False)
    print(f"  總筆數：{len(df):,}，欄位數：{len(df.columns)}")

    feature_cols = [c for c in df.columns if c != "label"]
    X = df[feature_cols].values
    y = df["label"].values

    print(f"  類別分佈：")
    counts = pd.Series(y).value_counts()
    for label, count in counts.items():
        print(f"    {label:<40} {count:>8,} 筆")

    return X, y, feature_cols


def split_data(X, y):
    print(f"\n[Step 2] 切分訓練集 / 測試集（{int((1-TEST_SIZE)*100)}:{int(TEST_SIZE*100)}）...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y
    )
    print(f"  訓練集：{len(X_train):,} 筆")
    print(f"  測試集：{len(X_test):,} 筆")
    return X_train, X_test, y_train, y_test


def apply_smote(X_train, y_train):
    print(f"\n[Step 3] SMOTE 過採樣...")

    counts = pd.Series(y_train).value_counts()
    majority_count = counts.max()
    target_counts = {}
    for label, count in counts.items():
        if count < majority_count * SMOTE_TARGET_RATIO:
            target_counts[label] = int(majority_count * SMOTE_TARGET_RATIO)
        else:
            target_counts[label] = count

    le = LabelEncoder()
    y_encoded = le.fit_transform(y_train)
    target_encoded = {
        int(le.transform([k])[0]): v
        for k, v in target_counts.items()
    }

    smote = SMOTE(
        sampling_strategy=target_encoded,
        random_state=RANDOM_SEED,
        k_neighbors=5
    )
    X_res, y_res_encoded = smote.fit_resample(X_train, y_encoded)
    y_res = le.inverse_transform(y_res_encoded)

    print(f"  SMOTE 後各類別筆數：")
    new_counts = pd.Series(y_res).value_counts()
    for label, count in new_counts.items():
        print(f"    {label:<40} {count:>8,} 筆")

    return X_res, y_res, le


def train(X_train, y_train, le):
    print(f"\n[Step 4] 訓練 XGBoost...")
    print(f"  參數：{XGB_PARAMS}")

    # XGBoost 需要數字 label
    y_encoded = le.transform(y_train)

    model = XGBClassifier(**XGB_PARAMS)
    model.fit(X_train, y_encoded)
    print(f"  訓練完成！")
    return model


def evaluate(model, X_test, y_test, feature_cols, le):
    print(f"\n[Step 5] 評估模型...")

    y_test_encoded = le.transform(y_test)
    y_pred_encoded = model.predict(X_test)
    y_pred = le.inverse_transform(y_pred_encoded)

    report = classification_report(y_test, y_pred)
    print("\n分類報告：")
    print(report)

    report_path = os.path.join(OUTPUT_DIR, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  分類報告已儲存：{report_path}")

    labels = sorted(set(y_test))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plot_confusion_matrix(cm, labels)
    plot_feature_importance(model, feature_cols)


def plot_confusion_matrix(cm, labels):
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix - XGBoost", fontsize=14)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  混淆矩陣已儲存：{path}")


def plot_feature_importance(model, feature_cols, top_n=20):
    importances = pd.Series(model.feature_importances_, index=feature_cols)
    top = importances.nlargest(top_n)

    plt.figure(figsize=(10, 8))
    top.sort_values().plot(kind="barh", color="darkorange")
    plt.title(f"Top {top_n} Feature Importances - XGBoost", fontsize=14)
    plt.xlabel("Importance")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  特徵重要性已儲存：{path}")


def save_model(model, feature_cols, le):
    print(f"\n[Step 6] 儲存模型...")
    joblib.dump(model, os.path.join(OUTPUT_DIR, "model.pkl"))
    joblib.dump(feature_cols, os.path.join(OUTPUT_DIR, "feature_columns.pkl"))
    joblib.dump(le, os.path.join(OUTPUT_DIR, "label_encoder.pkl"))
    print(f"  模型已儲存：{OUTPUT_DIR}/model.pkl")
    print(f"  特徵欄位已儲存：{OUTPUT_DIR}/feature_columns.pkl")
    print(f"  LabelEncoder 已儲存：{OUTPUT_DIR}/label_encoder.pkl")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    X, y, feature_cols = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_res, y_train_res, le = apply_smote(X_train, y_train)
    model = train(X_train_res, y_train_res, le)
    evaluate(model, X_test, y_test, feature_cols, le)
    save_model(model, feature_cols, le)

    print(f"\n[完成] 所有結果輸出至：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()