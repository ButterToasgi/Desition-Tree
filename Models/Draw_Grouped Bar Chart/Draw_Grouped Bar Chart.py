#比較選特徵前後
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

Feature_Selected=5
OUTPUT_PATH = Path("Draw_Results")
#多模型
# ============================================================
# 1. 基本設定
# ============================================================

BASIC_PATH = Path("Model_Comparison_Basic.csv")
FS_PATH = Path("Model_Comparison_FeatureSelection.csv")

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
        label="All Features"
    )

    bars2 = ax.bar(
        x + width / 2,
        fs_mean,
        width,
        yerr=fs_std,
        capsize=3,
        label=f"Top {Feature_Selected} Features"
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
    "All Features vs Feature Selection",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH/"Basic_vs_FeatureSelection.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("圖表已儲存：", OUTPUT_PATH)



#label_LR
# ============================================================
# 1. 基本設定
# ============================================================

BASIC_PATH = Path("label_LogisticRegression_No_Feature_Selection.csv")
FS_PATH = Path("label_LogisticRegression_Has_Feature_Selection.csv")

metrics = [
    "Precision",
    "Recall",
    "F1"
]

# ============================================================
# 2. 讀取資料
# ============================================================

basic_df = pd.read_csv(BASIC_PATH)
fs_df = pd.read_csv(FS_PATH)

# ============================================================
# 3. 合併兩組資料
# ============================================================

compare_df = pd.merge(
    basic_df,
    fs_df,
    on=["Label", "Class"],
    suffixes=("_Basic", "_FS"),
    how="inner"
)

# 確保 Label 順序為 1、2、3
compare_df["Label_Number"] = (
    compare_df["Label"].str.extract(r"(\d+)").astype(int)
)

compare_df = compare_df.sort_values("Label_Number")

print("\n各類別特徵選取前後比較：")
print(compare_df[
    ["Label", "Class",
     "Precision_Basic", "Precision_FS",
     "Recall_Basic", "Recall_FS",
     "F1_Basic", "F1_FS"]
].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ============================================================
# 4. 繪製三項分類指標比較圖
# ============================================================

labels = compare_df["Label"] + "\n" + compare_df["Class"]

x = np.arange(len(labels))
width = 0.36

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5)
)

for i, metric in enumerate(metrics):

    ax = axes[i]

    basic_values = compare_df[f"{metric}_Basic"]
    fs_values = compare_df[f"{metric}_FS"]

    ax.bar(
        x - width / 2,
        basic_values,
        width,
        label="All Features"
    )

    ax.bar(
        x + width / 2,
        fs_values,
        width,
        label=f"Top {Feature_Selected} Features"
    )

    ax.set_title(metric, fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    if i == 0:
        ax.legend(fontsize=8)

fig.suptitle(
    "Logistic Regression: Class-wise Performance Comparison",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "LR_Label_Basic_vs_FeatureSelection.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\n圖表已儲存：", OUTPUT_PATH)
