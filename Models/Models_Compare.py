#比較10模型:DT、RF、XGBRF、XGBoost、LightGBM、CatBoost、Logistic Regression、SVM、MLP、KNN

# 評估指標：Accuracy、Macro Precision、Macro Recall、
#           Macro F1、Macro ROC-AUC、Macro AP
# ============================================================
#pip install scikit-learn pandas numpy matplotlib xgboost lightgbm catboost

import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# 前處理
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    LabelEncoder
)

# 評估指標
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)
from sklearn.metrics import classification_report
from sklearn.preprocessing import label_binarize

# 模型
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBRFClassifier, XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
#其他
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import SelectKBest, mutual_info_classif

# ============================================================
# 1. 基本設定
# ============================================================
start_time = time.time()

BASE_DIR = Path(__file__).resolve().parent.parent #projects
DATA_PATH = BASE_DIR / "datasets/Social_media_impact_on_life.csv"
OUTPUT_DIR = BASE_DIR / "Models/Models_Results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 目標欄位
TARGET = "Overall_Impact"
# 排除欄位
# 如果不確定，可以先留空，程式會自動排除 Unnamed 欄位
DROP_COLUMNS = ["Student_ID"]

TEST_SIZE = 0.3
RANDOM_STATE = 42
N_SPLITS = 5  # N折

# 特徵選取設定
USE_FEATURE_SELECTION = True  # True：啟用；False：不啟用
K_FEATURES = 5                # 選取特徵數量

# ============================================================
# 2. 讀取資料
# ============================================================

df = pd.read_csv(DATA_PATH)

# 移除 CSV 可能產生的索引欄位
df = df.loc[
    :, ~df.columns.astype(str).str.startswith("Unnamed:")
]

# 排除指定的無關欄位
df = df.drop(columns=DROP_COLUMNS, errors="ignore")

# 檢查目標欄位
if TARGET not in df.columns:
    raise ValueError(f"找不到目標欄位：{TARGET}")

# 移除目標欄位缺失的資料
df = df.dropna(subset=[TARGET]).copy()

X = df.drop(columns=[TARGET])
y = df[TARGET]

print("=" * 55)
print("資料集資訊")
print("=" * 55)

print("資料筆數：", len(df))
print("特徵數量：", X.shape[1])

print("\n目標類別分布：")
print(y.value_counts())

# 將文字類別標籤轉換成數字
# 例如 Beneficial、Neutral、Negative
# 轉換成 0、1、2 等數字標籤
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

classes = np.arange(len(label_encoder.classes_))
n_classes = len(classes)

print("\n類別對應：")
for i, name in enumerate(label_encoder.classes_):
    print(f"{i}：{name}")


# ============================================================
# 3. 訓練集與測試集切分
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\n訓練集筆數：", len(X_train))
print("測試集筆數：", len(X_test))


# ============================================================
# 4. 資料前處理
# ============================================================

# 自動區分數值型與類別型欄位
numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

# 數值型：中位數補值 + 標準化
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 類別型：眾數補值 + One-Hot Encoding
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
    ],verbose_feature_names_out=False)


# ============================================================
# 5. 建立模型
# ============================================================

models = {
    "DecisionTree": DecisionTreeClassifier(
        random_state=RANDOM_STATE
    ),

    "RandomForest": RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        objective="multi:softprob",
        num_class=n_classes,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "XGBRF": XGBRFClassifier(
        n_estimators=200,
        objective="multi:softprob",
        num_class=n_classes,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "LightGBM": LGBMClassifier(
        n_estimators=200,
        objective="multiclass",
        num_class=n_classes,
        random_state=RANDOM_STATE,
        verbosity=-1
    ),

    "CatBoost": CatBoostClassifier(
        iterations=300,
        loss_function="MultiClass",
        random_seed=RANDOM_STATE,
        verbose=0,
        allow_writing_files=False
    ),
    
    "LogisticRegression": LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE
    ),
        
    "SVM": SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=True,
        random_state=RANDOM_STATE
    ),

    "MLPClassifier": MLPClassifier(
        hidden_layer_sizes=(100, 50),
        max_iter=1000,
        random_state=RANDOM_STATE
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5
    )
}


# 建立模型 Pipeline
def create_pipeline(estimator):

    if USE_FEATURE_SELECTION:       
        # 啟用特徵選取
        steps = [
            ("preprocessor", preprocessor),
            ("feature_selection", SelectKBest(score_func=mutual_info_classif, k=K_FEATURES)),
            ("model", estimator)
        ]
    
    else:        
        # 不啟用特徵選取
        steps = [
            ("preprocessor", preprocessor),
            ("model", estimator)
        ]

    return Pipeline(steps)

# ============================================================
# 5-1. 特徵互資訊分數與前 K 特徵
# ============================================================

if USE_FEATURE_SELECTION:

    # 使用訓練集進行前處理
    mi_preprocessor = preprocessor

    X_train_processed = mi_preprocessor.fit_transform(
        X_train,
        y_train
    )

    # 取得前處理後的特徵名稱
    feature_names = mi_preprocessor.get_feature_names_out()

    # 計算互資訊分數
    mi_scores = mutual_info_classif(
        X_train_processed,
        y_train,
        random_state=RANDOM_STATE
    )

    # 建立結果表
    mi_df = pd.DataFrame({
        "Feature": feature_names,
        "MI_Score": mi_scores
    })

    # 依互資訊分數由高到低排序
    mi_df = mi_df.sort_values(
        "MI_Score",
        ascending=False
    ).reset_index(drop=True)

    # 標記前 K 個特徵
    mi_df["Selected"] = False
    mi_df.loc[:K_FEATURES - 1, "Selected"] = True

    # 儲存 CSV
    mi_df.to_csv(
        OUTPUT_DIR / "Mutual_Information_Scores.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 長條圖
    plt.figure(figsize=(10, 6))

    plot_df = mi_df.sort_values(
        "MI_Score",
        ascending=True
    )

    plt.barh(
        plot_df["Feature"],
        plot_df["MI_Score"]
    )

    plt.title("Feature Mutual Information Scores")
    plt.xlabel("Mutual Information Score")
    plt.ylabel("Feature")

    plt.grid(
        axis="x",
        linestyle="--",
        alpha=0.4
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "Mutual_Information_Importance.png",
        dpi=300
    )

    plt.show()


# ============================================================
# 6. 5 折分層交叉驗證與模型評估
# ============================================================

# 交叉驗證使用訓練集，測試集保留到最後
skf = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

# 儲存每一折的結果
fold_results = []

# 評估指標名稱
metric_columns = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "AP"
]

for model_name, estimator in models.items():

    print("\n" + "=" * 60)
    print(f"正在進行 5 折交叉驗證：{model_name}")
    print("=" * 60)

    try:
        # 每個模型使用相同的前處理方式
        model = create_pipeline(estimator)

        # 進行 5 折交叉驗證
        for fold, (train_idx, val_idx) in enumerate(
            skf.split(X_train, y_train), start=1
        ):

            # 取得當折訓練集與驗證集
            X_fold_train = X_train.iloc[train_idx]
            X_fold_val = X_train.iloc[val_idx]

            y_fold_train = y_train[train_idx]
            y_fold_val = y_train[val_idx]

            # 訓練模型
            model.fit(X_fold_train, y_fold_train)

            # 預測類別與機率
            pred = model.predict(X_fold_val)
            pred_prob = model.predict_proba(X_fold_val)

            # ------------------------------
            # 評估指標
            # ------------------------------

            accuracy = accuracy_score(
                y_fold_val, pred
            )

            precision = precision_score(
                y_fold_val,
                pred,
                average="macro",
                zero_division=0
            )

            recall = recall_score(
                y_fold_val,
                pred,
                average="macro",
                zero_division=0
            )

            f1 = f1_score(
                y_fold_val,
                pred,
                average="macro",
                zero_division=0
            )

            # Macro OvR ROC-AUC
            auc = roc_auc_score(
                y_fold_val,
                pred_prob,
                labels=classes,
                multi_class="ovr",
                average="macro"
            )

            # Macro AP
            y_fold_binary = label_binarize(
                y_fold_val,
                classes=classes
            )

            ap = average_precision_score(
                y_fold_binary,
                pred_prob,
                average="macro"
            )

            # 儲存當折結果
            fold_results.append({
                "Model": model_name,
                "Fold": fold,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "ROC_AUC": auc,
                "AP": ap
            })

            print(f"完成 Fold {fold}/{N_SPLITS} | Macro F1: {f1:.4f}")

    except Exception as e:
        print(f"{model_name} 執行失敗：{e}")


# ============================================================
# 7. 計算平均值與標準差
# ============================================================

if not fold_results:
    raise RuntimeError("所有模型皆執行失敗，請檢查資料與套件。")

# 每一折的原始結果
fold_df = pd.DataFrame(fold_results)

# 輸出每一折結果
fold_df.to_csv(
    OUTPUT_DIR / f"Model_{N_SPLITS}-fold_Details.csv",
    index=False,
    encoding="utf-8-sig"
)

# 計算各模型各指標的平均值與標準差
summary_df = fold_df.groupby("Model")[metric_columns].agg(
    ["mean", "std"]
)

# 整理欄位名稱
summary_df.columns = [
    f"{metric}_{stat.upper()}"
    for metric, stat in summary_df.columns
]

summary_df = summary_df.reset_index()

# 依照 Macro F1 平均值由高到低排序
summary_df = summary_df.sort_values(
    by="F1_MEAN",
    ascending=False
).reset_index(drop=True)

print("\n" + "=" * 90)
print("5 折交叉驗證模型比較結果（平均）")
print("=" * 90)

# 建立平均值表格（供主控台顯示）
mean_df = summary_df[
    ["Model"] +
    [f"{metric}_MEAN" for metric in metric_columns]
].copy()

mean_df.columns = ["Model"] + metric_columns

print("\n模型平均表現：")
print(mean_df.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))


# 建立平均值 ± 標準差表格（供 CSV 儲存）
display_df = pd.DataFrame()
display_df["Model"] = summary_df["Model"]

for metric in metric_columns:
    display_df[metric] = [
        f"{mean:.4f} ± {std:.4f}"
        for mean, std in zip(
            summary_df[f"{metric}_MEAN"],
            summary_df[f"{metric}_STD"]
        )
    ]

display_df.to_csv(
    OUTPUT_DIR / "Model_Comparison.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 8. Macro F1 長條圖（平均值 ± 標準差）
# ============================================================

plt.figure(figsize=(11, 6))

plt.bar(
    summary_df["Model"],
    summary_df["F1_MEAN"],
    yerr=summary_df["F1_STD"],
    capsize=5
)

plt.title("Model Comparison - Macro F1 (5-Fold CV)")
plt.xlabel("Model")
plt.ylabel("Macro F1")

plt.xticks(rotation=40, ha="right")
plt.ylim(0.7, 1)
plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "F1_Comparison.png",
    dpi=300
)

plt.show()


# ============================================================
# 9. 多指標熱圖（使用平均值）
# ============================================================

mean_columns = [
    f"{metric}_MEAN"
    for metric in metric_columns
]

heatmap_data = summary_df.set_index(
    "Model"
)[mean_columns]

# 顯示名稱移除 _MEAN
heatmap_data.columns = metric_columns

fig, ax = plt.subplots(figsize=(12, 7))

im = ax.imshow(
    heatmap_data.values,
    cmap="YlGnBu",
    aspect="auto",
    vmin=0.7,
    vmax=1
)

ax.set_xticks(range(len(metric_columns)))
ax.set_xticklabels(metric_columns, rotation=35, ha="right")

ax.set_yticks(range(len(heatmap_data.index)))
ax.set_yticklabels(heatmap_data.index)

# 顯示數值
for i in range(len(heatmap_data.index)):
    for j in range(len(metric_columns)):

        value = heatmap_data.iloc[i, j]

        rgba = im.cmap(im.norm(value))

        brightness = (
            0.299 * rgba[0] +
            0.587 * rgba[1] +
            0.114 * rgba[2]
        )

        text_color = "white" if brightness < 0.4 else "black"

        ax.text(
            j,
            i,
            f"{value:.3f}",
            ha="center",
            va="center",
            fontsize=9,
            color=text_color
        )

ax.set_title("Model Evaluation Metrics Heatmap (5-Fold Mean)")

fig.colorbar(
    im,
    ax=ax,
    label="Mean Score"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "Metrics_Heatmap.png",
    dpi=300
)

plt.show()


# ============================================================
# 10. 最佳模型與測試集評估
# ============================================================

best_model_name = summary_df.iloc[0]["Model"]
best_estimator = models[best_model_name]

print("\n" + "=" * 60)
print("5 折交叉驗證 Macro F1 表現最佳的模型")
print("=" * 60)

print("模型：", best_model_name)
print(f"Macro F1： {summary_df.iloc[0]['F1_MEAN']:.4f} ")

# 建立最佳模型 Pipeline
best_pipeline = create_pipeline(best_estimator)

# 使用完整訓練集重新訓練
best_pipeline.fit(X_train, y_train)

# 使用保留的測試集進行最終評估
test_pred = best_pipeline.predict(X_test)
test_prob = best_pipeline.predict_proba(X_test)

test_accuracy = accuracy_score(y_test, test_pred)

test_precision = precision_score(
    y_test, test_pred,
    average="macro",
    zero_division=0
)

test_recall = recall_score(
    y_test, test_pred,
    average="macro",
    zero_division=0
)

test_f1 = f1_score(
    y_test, test_pred,
    average="macro",
    zero_division=0
)

test_auc = roc_auc_score(
    y_test,
    test_prob,
    labels=classes,
    multi_class="ovr",
    average="macro"
)

y_test_binary = label_binarize(
    y_test,
    classes=classes
)

test_ap = average_precision_score(
    y_test_binary,
    test_prob,
    average="macro"
)

print("\n" + "=" * 60)
print("最佳模型：測試集最終評估")
print("=" * 60)

print(f"Accuracy       : {test_accuracy:.4f}")
print(f"Macro Precision: {test_precision:.4f}")
print(f"Macro Recall   : {test_recall:.4f}")
print(f"Macro F1       : {test_f1:.4f}")
print(f"Macro ROC-AUC  : {test_auc:.4f}")
print(f"Macro AP       : {test_ap:.4f}")

# ============================================================
# 10-1. 最佳模型各類別分類報告
# ============================================================

print("\n各類別分類結果：")

# 取得各類別分類指標
report = classification_report(
    y_test,
    test_pred,
    labels=classes,
    target_names=label_encoder.classes_,
    output_dict=True,
    zero_division=0
)

# 整理 Label 1、2、3 的 Precision、Recall、F1
class_results = []

for i, class_name in enumerate(label_encoder.classes_):

    class_results.append({
        "Label": f"Label {i + 1}",
        "Class": class_name,
        "Precision": report[class_name]["precision"],
        "Recall": report[class_name]["recall"],
        "F1": report[class_name]["f1-score"]
    })

class_df = pd.DataFrame(class_results)

print(class_df.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

# 依特徵選取設定命名
fs_status = "Has_Feature_Selection" if USE_FEATURE_SELECTION else "No_Feature_Selection"

class_df.to_csv(
    OUTPUT_DIR / f"label_{best_model_name}_{fs_status}.csv",
    index=False,
    encoding="utf-8-sig"
)

#=====================================================
print("\n結果已儲存至：")
print(OUTPUT_DIR)

print(f"執行時間：{time.time() - start_time:.2f} 秒")