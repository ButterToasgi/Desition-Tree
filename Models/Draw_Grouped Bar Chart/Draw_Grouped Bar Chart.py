import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# ============================================================
# 1. 基本設定
# ============================================================

BASIC_PATH = Path("Model_Comparison_Basic.csv")
FS_PATH = Path("Model_Comparison_FeatureSelection.csv")

OUTPUT_PATH = Path("Basic_vs_FeatureSelection.png")

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "AP"
]


# ============================================================
# 2. 讀取資料
# ============================================================

basic_df = pd.read_csv(BASIC_PATH)
fs_df = pd.read_csv(FS_PATH)


# ============================================================
# 3. 拆解平均值與標準差
# ============================================================

def split_mean_std(df, suffix):

    result = df[["Model"]].copy()

    for metric in metrics:

        values = df[metric].astype(str).str.split("±", regex=False)

        result[f"{metric}_Mean"] = values.str[0].str.strip().astype(float)
        result[f"{metric}_Std"] = values.str[1].str.strip().astype(float)

    return result


basic = split_mean_std(basic_df, "Basic")
fs = split_mean_std(fs_df, "FS")


# ============================================================
# 4. 合併兩組資料
# ============================================================

compare_df = pd.merge(
    basic,
    fs,
    on="Model",
    suffixes=("_Basic", "_FS"),
    how="inner"
)

# 依基礎模型 F1 排序
compare_df = compare_df.sort_values(
    "F1_Mean_Basic",
    ascending=False
)


# ============================================================
# 5. 繪製六項指標比較圖
# ============================================================

models = compare_df["Model"].tolist()

x = np.arange(len(models))
width = 0.36

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

axes = axes.flatten()

for i, metric in enumerate(metrics):

    ax = axes[i]

    basic_mean = compare_df[f"{metric}_Mean_Basic"]
    basic_std = compare_df[f"{metric}_Std_Basic"]

    fs_mean = compare_df[f"{metric}_Mean_FS"]
    fs_std = compare_df[f"{metric}_Std_FS"]

    bars1 = ax.bar(
        x - width / 2,
        basic_mean,
        width,
        yerr=basic_std,
        capsize=3,
        label="Basic"
    )

    bars2 = ax.bar(
        x + width / 2,
        fs_mean,
        width,
        yerr=fs_std,
        capsize=3,
        label="Feature Selection"
    )

    # 標題與座標軸
    ax.set_title(metric, fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(
        models,
        rotation=45,
        ha="right",
        fontsize=8
    )

    ax.set_ylim(0.7, 1)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    # 第一張子圖顯示圖例
    if i == 0:
        ax.legend()

fig.suptitle(
    "Basic Models vs Feature Selection",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("圖表已儲存：", OUTPUT_PATH)
