# ============================================================
# LogisticRegression 網格搜尋（可選 SMOTENC + 特徵選取）
# ============================================================
#pip install imbalanced-learn
import time
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from functools import partial

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    LabelEncoder,
    label_binarize
)
from sklearn.feature_selection import SelectKBest, mutual_info_classif

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)

# SMOTENC 與 imbalanced-learn Pipeline
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline


# ============================================================
# 1. 基本設定
# ============================================================

start_time = time.time()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "datasets" / "Social_media_impact_on_life.csv"

TARGET = "Overall_Impact"
DROP_COLUMNS = ["Student_ID"]

RANDOM_STATE = 42
TEST_SIZE = 0.3
N_SPLITS = 5

# 是否使用特徵選取
USE_FEATURE_SELECTION = True
K_FEATURES = 5

# 是否使用 SMOTENC 抽樣策略(用了變差)
USE_SMOTENC = False

# 不同設定使用不同資料夾，避免覆蓋結果
if USE_SMOTENC:
    OUTPUT_DIR = BASE_DIR / "Models" / "LogisticRegression_Results_SMOTENC"
else:
    OUTPUT_DIR = BASE_DIR / "Models" / "LogisticRegression_Results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. 讀取資料與切分資料
# ============================================================

df = pd.read_csv(DATA_PATH)

df = df.drop(columns=DROP_COLUMNS, errors="ignore")

X = df.drop(columns=[TARGET])
y = df[TARGET]

# 目標欄位編碼
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# 自動區分數值與類別欄位
numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

n_numeric = len(numeric_features)
n_categorical = len(categorical_features)

print("數值特徵數量：", n_numeric)
print("類別特徵數量：", n_categorical)

print("\n原始類別分布：")
print(pd.Series(y).value_counts().sort_index())

# 分層切分訓練集與測試集
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)


# ============================================================
# 3. 建立前處理流程
# ============================================================

# 第一階段：
# 數值欄位補值 + 標準化
numeric_transformer = SklearnPipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 類別欄位只補值，暫時不進行 One-Hot Encoding
categorical_transformer = SklearnPipeline([
    ("imputer", SimpleImputer(strategy="most_frequent"))
])

# 先保留類別欄位原始類別資訊，供 SMOTENC 使用
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ],
    remainder="drop",
    sparse_threshold=0
)

# 第二階段：
# SMOTENC 完成後，才對類別欄位進行 One-Hot Encoding
numeric_indices = list(range(n_numeric))

categorical_indices = list(
    range(n_numeric, n_numeric + n_categorical)
)

postprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_indices),
        ("cat", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), categorical_indices)
    ],
    remainder="drop",
    sparse_threshold=0
)


# ============================================================
# 4. 建立 Pipeline
# ============================================================

steps = [
    ("preprocessor", preprocessor)
]

# SMOTENC 開關
if USE_SMOTENC:

    if n_categorical == 0:
        raise ValueError("資料集沒有類別特徵，無法使用 SMOTENC。")

    steps.append((
        "smotenc",
        SMOTENC(
            categorical_features=categorical_indices,
            random_state=RANDOM_STATE,
            k_neighbors=5
        )
    ))

else:
    # 不使用抽樣時，略過 SMOTENC
    steps.append(("smotenc", "passthrough"))

# One-Hot Encoding
steps.append(("postprocessor", postprocessor))

# 特徵選取開關
if USE_FEATURE_SELECTION:

    steps.append((
        "feature_selection",
        SelectKBest(
            score_func=partial(
                mutual_info_classif,
                random_state=RANDOM_STATE
            ),
            k=K_FEATURES
        )
    ))

# Logistic Regression
steps.append((
    "model",
    LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE
    )
))

# 使用 imblearn Pipeline，讓抽樣只發生在訓練資料
pipeline = ImbPipeline(steps)


# ============================================================
# 5. 設定網格搜尋參數與評估指標
# ============================================================

param_grid = {
    "model__C": [0.1, 1, 10, 100, 1000],
    "model__class_weight": [None, "balanced"]
}


# 自訂 Macro ROC-AUC 評估函數
def macro_roc_auc_scorer(estimator, X, y):

    y_prob = estimator.predict_proba(X)

    return roc_auc_score(
        y,
        y_prob,
        multi_class="ovr",
        average="macro"
    )


# 自訂 Macro AP 評估函數
def macro_ap_scorer(estimator, X, y):

    y_prob = estimator.predict_proba(X)

    y_bin = label_binarize(
        y,
        classes=estimator.classes_
    )

    return average_precision_score(
        y_bin,
        y_prob,
        average="macro"
    )


# 多指標評估
scoring = {
    "Accuracy": "accuracy",
    "Macro_Precision": "precision_macro",
    "Macro_Recall": "recall_macro",
    "Macro_F1": "f1_macro",
    "Macro_ROC_AUC": macro_roc_auc_scorer,
    "Macro_AP": macro_ap_scorer
}

# 五折分層交叉驗證
skf = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring=scoring,
    cv=skf,
    n_jobs=-1,
    refit="Macro_F1",
    return_train_score=True
)


# ============================================================
# 6. 執行網格搜尋
# ============================================================

print("\n開始 LogisticRegression 網格搜尋...")
print("特徵選取：", USE_FEATURE_SELECTION)
print("SMOTENC：", USE_SMOTENC)

grid_search.fit(X_train, y_train)

print("\n網格搜尋完成！")

print("\n最佳參數：")
print(grid_search.best_params_)

print("\n最佳五折交叉驗證 Macro F1：")
print(f"{grid_search.best_score_:.4f}")


# ============================================================
# 7. 儲存最佳超參數
# ============================================================

best_params = pd.DataFrame([{
    "Model": "LogisticRegression",
    "Best_C": grid_search.best_params_["model__C"],
    "Best_Class_Weight": grid_search.best_params_["model__class_weight"],
    "Max_Iterations": 2000,
    "Feature_Selection": USE_FEATURE_SELECTION,
    "K_Features": K_FEATURES if USE_FEATURE_SELECTION else "N/A",
    "SMOTENC": USE_SMOTENC
}])

best_params.to_csv(
    OUTPUT_DIR / "Best_Hyperparameters.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n最佳超參數：")
print(best_params.to_string(index=False))


# ============================================================
# 8. 使用最佳模型評估測試集
# ============================================================

best_index = grid_search.best_index_
cv_results = grid_search.cv_results_

best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)


# ------------------------------------------------------------
# 五折交叉驗證分數
# ------------------------------------------------------------

cv_metrics = {}

metric_names = {
    "Accuracy": "Accuracy",
    "Precision": "Macro_Precision",
    "Recall": "Macro_Recall",
    "F1": "Macro_F1",
    "ROC_AUC": "Macro_ROC_AUC",
    "AP": "Macro_AP"
}

for output_name, score_name in metric_names.items():

    mean_score = cv_results[f"mean_test_{score_name}"][best_index]
    std_score = cv_results[f"std_test_{score_name}"][best_index]

    cv_metrics[output_name] = (
        f"{mean_score:.4f} ± {std_score:.4f}"
    )


# ------------------------------------------------------------
# 測試集分數
# ------------------------------------------------------------

test_auc = roc_auc_score(
    y_test,
    y_prob,
    multi_class="ovr",
    average="macro"
)

y_test_bin = label_binarize(
    y_test,
    classes=best_model.classes_
)

test_ap = average_precision_score(
    y_test_bin,
    y_prob,
    average="macro"
)

test_metrics = {
    "Accuracy": accuracy_score(y_test, y_pred),

    "Precision": precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    ),

    "Recall": recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    ),

    "F1": f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    ),

    "ROC_AUC": test_auc,
    "AP": test_ap
}


# ============================================================
# 9. 儲存訓練與測試分數
# ============================================================

scores_df = pd.DataFrame([
    {
        "Model": "LogisticRegression",
        "Dataset": "5-Fold CV",
        **cv_metrics
    },
    {
        "Model": "LogisticRegression",
        "Dataset": "Test",
        **{
            metric: f"{value:.4f}"
            for metric, value in test_metrics.items()
        }
    }
])

scores_df.to_csv(
    OUTPUT_DIR / "Train_Test_Scores.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== 五折交叉驗證結果 ==========")
print(scores_df.iloc[[0]].to_string(index=False))

print("\n========== 測試集評估結果 ==========")
print(scores_df.iloc[[1]].to_string(index=False))


# ============================================================
# 10. Classification Report 與 Confusion Matrix
# ============================================================

print("\nClassification Report：")

report_text = classification_report(
    y_test,
    y_pred,
    target_names=label_encoder.classes_,
    digits=4,
    zero_division=0
)

print(report_text)

# 取得 Classification Report 數據
report = classification_report(
    y_test,
    y_pred,
    target_names=label_encoder.classes_,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

# 四捨五入至小數點後 4 位
report_df = report_df.round(4)

report_df.to_csv(
    OUTPUT_DIR / "Classification_Report.csv",
    encoding="utf-8-sig"
)


# Confusion Matrix
print("\nConfusion Matrix：")

cm = confusion_matrix(y_test, y_pred)
print(cm)

cm_df = pd.DataFrame(
    cm,
    index=[f"Actual_{label}" for label in label_encoder.classes_],
    columns=[f"Predicted_{label}" for label in label_encoder.classes_]
)

cm_df.to_csv(
    OUTPUT_DIR / "Confusion_Matrix.csv",
    encoding="utf-8-sig"
)


# ============================================================
# 11. 儲存最佳模型
# ============================================================

joblib.dump(
    best_model,
    OUTPUT_DIR / "LogisticRegression_BestModel.joblib"
)

print("\n所有結果與最佳模型已儲存。")
print("輸出資料夾：", OUTPUT_DIR)
print(f"執行時間：{time.time() - start_time:.2f} 秒")