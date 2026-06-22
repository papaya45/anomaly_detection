"""
CICIDS 2017 資料前處理
輸出：cleaned.csv（合併、清洗、排除無效類別）

合併-合併 6 個檔案
清洗-去除欄位空白，處理無限值、NaN
排除無效類別-排除 Infiltration、SQL Injection
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ============================================================
# 設定區
# ============================================================
CSV_DIR = "./raw"

FILES = [
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]

# 排除的類別（使用關鍵字比對，避免特殊字元問題）
EXCLUDE_KEYWORDS = ["Infiltration", "Sql Injection"]

# 輸出路徑
OUTPUT_PATH = "./pre_processed/cleaned.csv"
# ============================================================


def load_and_merge():
    """讀取並合併所有 CSV"""
    print("[Step 1] 載入並合併 CSV 檔案...")
    dfs = []
    for fname in FILES:
        path = os.path.join(CSV_DIR, fname)
        if not os.path.exists(path):
            print(f"  [SKIP] 找不到檔案：{fname}")
            continue
        df = pd.read_csv(path, encoding="utf-8", low_memory=False)
        print(f"  [OK] {fname}：{len(df):,} 筆")
        dfs.append(df)

    merged = pd.concat(dfs, ignore_index=True)
    print(f"  合併後總筆數：{len(merged):,}")
    return merged


def clean(df):
    """清洗資料"""
    print("\n[Step 2] 清洗資料...")

    # 去除欄位名稱空白
    df.columns = df.columns.str.strip()

    # 統一 Label 欄位
    df = df.rename(columns={"Label": "label"})
    df["label"] = df["label"].str.strip()
    df["label"] = df["label"].str.replace(r'[^\x00-\x7F]+', '-', regex=True)

    # 排除無效類別（關鍵字比對，避免特殊字元問題）
    before = len(df)
    exclude_mask = df["label"].apply(
        lambda x: any(kw in x for kw in EXCLUDE_KEYWORDS)
    )
    df = df[~exclude_mask]
    print(f"  排除無效類別：{before:,} → {len(df):,} 筆")

    # 把特徵欄位轉成數值
    feature_cols = [c for c in df.columns if c != "label"]
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")

    # 移除無限值
    inf_count = np.isinf(df[feature_cols].values).sum()
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    print(f"  移除無限值：{inf_count:,} 個")

    # 移除缺值超過 50% 的欄位
    null_ratio = df[feature_cols].isnull().mean()
    drop_cols = null_ratio[null_ratio > 0.5].index.tolist()
    if drop_cols:
        df = df.drop(columns=drop_cols)
        feature_cols = [c for c in feature_cols if c not in drop_cols]
        print(f"  移除高缺值欄位：{drop_cols}")

    # 用中位數填補剩餘缺值
    null_count = df[feature_cols].isnull().sum().sum()
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())
    print(f"  填補缺值（中位數）：{null_count:,} 個")

    print(f"  清洗完成：{len(df):,} 筆，{len(feature_cols)} 個特徵欄位")
    return df


def show_distribution(df):
    """顯示最終類別分佈"""
    print("\n[Step 3] 最終類別分佈：")
    counts = df["label"].value_counts()
    total = len(df)
    for label, count in counts.items():
        print(f"  {label:<40} {count:>8,} 筆  ({count/total*100:.2f}%)")


def main():
    os.makedirs("./pre_processed", exist_ok=True)

    df = load_and_merge()
    df = clean(df)
    show_distribution(df)

    print(f"\n[Step 4] 儲存為 CSV...")
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"  已儲存：{OUTPUT_PATH}")
    print(f"  檔案大小約：{os.path.getsize(OUTPUT_PATH) / 1024 / 1024:.1f} MB")
    print("\n[完成]")


if __name__ == "__main__":
    main()