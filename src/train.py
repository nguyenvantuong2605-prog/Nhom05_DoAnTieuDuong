"""
Phần 4B: Huấn luyện 8 mô hình ML với chính sách cân bằng trọng số đồng nhất cho toàn bộ
7/8 mô hình hỗ trợ trọng số lớp (riêng KNN là thuật toán khoảng cách không hỗ trợ class_weight),
chia fold nội bộ theo nhóm (StratifiedGroupKFold cv=3) với 0% chồng lặp X,
và chọn mô hình tối ưu bằng 5-fold GroupCV CHỈ TRÊN TẬP TRAIN (không dùng tập Test để chọn mô hình).
Chạy trực tiếp: python -m src.train
"""
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from src.config import MODELS_DIR, RANDOM_STATE, RESULTS_TABLES_DIR
from src.data_loader import (
    build_inner_group_cv_splits,
    load_and_split_cdc_survey,
    load_and_split_early_stage,
)
from src.preprocessing import build_cdc_preprocessor, build_early_stage_preprocessor


def build_balanced_pipelines(preprocessor, scale_pos_weight: float, inner_cv_splits):
    """
    Khởi tạo 8 Pipeline mô hình đồng nhất bật cân bằng trọng số (Cách 2):
    - LR, DT, RF, SVM (LinearSVC), LightGBM, Stacking meta-learner: class_weight='balanced'
    - XGBoost: scale_pos_weight = n_neg / n_pos (tính duy nhất trên y_train)
    - KNN: thuật toán khoảng cách láng giềng (không có tham số class_weight)
    Toàn bộ CV nội bộ của SVM và Stacking dùng inner_cv_splits (StratifiedGroupKFold 3-fold)
    đảm bảo 0% chồng lặp đầu vào X ngay cả giữa các fold huấn luyện nội bộ!
    """
    single_classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "KNN": KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "SVM (Linear)": LinearSVC(
            C=1.0,
            class_weight="balanced",
            max_iter=3000,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
    }

    pipelines = {}
    for name, clf in single_classifiers.items():
        if name == "SVM (Linear)":
            svm_pipeline = Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("classifier", clf),
            ])
            pipelines[name] = CalibratedClassifierCV(
                estimator=svm_pipeline,
                cv=inner_cv_splits,
            )
        else:
            pipelines[name] = Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("classifier", clf),
            ])

    stacking_bases = [
        (
            "lr",
            Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
            ]),
        ),
        (
            "rf",
            Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("classifier", RandomForestClassifier(
                    n_estimators=100, max_depth=8, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
                )),
            ]),
        ),
        (
            "lgbm",
            Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("classifier", LGBMClassifier(
                    n_estimators=100, max_depth=5, learning_rate=0.1,
                    class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
                )),
            ]),
        ),
    ]

    stacking_clf = StackingClassifier(
        estimators=stacking_bases,
        final_estimator=LogisticRegression(class_weight="balanced", random_state=RANDOM_STATE),
        cv=inner_cv_splits,
        n_jobs=1,
    )
    pipelines["Stacking Ensemble"] = Pipeline([("classifier", stacking_clf)])
    return pipelines


def evaluate_train_group_cv(
    X_train,
    y_train,
    train_groups,
    preprocessor,
    n_splits: int = 5,
) -> dict[str, dict[str, float]]:
    """
    Đánh giá 5-fold StratifiedGroupKFold CHỈ TRÊN TẬP TRAIN (0% trùng X giữa các fold)
    để chọn mô hình tối ưu mà tuyệt đối không sử dụng thông tin tập Test.
    """
    cv_splits = build_inner_group_cv_splits(
        X_train, y_train, train_groups, n_splits=n_splits, random_state=RANDOM_STATE
    )
    model_names = [
        "Logistic Regression",
        "Decision Tree",
        "KNN",
        "Random Forest",
        "SVM (Linear)",
        "XGBoost",
        "LightGBM",
        "Stacking Ensemble",
    ]
    auc_scores = {m: [] for m in model_names}
    f1_scores = {m: [] for m in model_names}

    for tr_i, va_i in cv_splits:
        X_f_tr, y_f_tr, g_f_tr = X_train.iloc[tr_i], y_train.iloc[tr_i], train_groups[tr_i]
        X_f_va, y_f_va = X_train.iloc[va_i], y_train.iloc[va_i]
        f_spw = round(int((y_f_tr == 0).sum()) / float(int((y_f_tr == 1).sum())), 4)
        f_inner = build_inner_group_cv_splits(
            X_f_tr, y_f_tr, g_f_tr, n_splits=3, random_state=RANDOM_STATE
        )
        fold_pipes = build_balanced_pipelines(clone(preprocessor), f_spw, f_inner)
        for m_name, pipe in fold_pipes.items():
            pipe.fit(X_f_tr, y_f_tr)
            pos_idx = list(pipe.classes_).index(1)
            prob_va = pipe.predict_proba(X_f_va)[:, pos_idx]
            pred_va = pipe.predict(X_f_va)
            auc_scores[m_name].append(roc_auc_score(y_f_va, prob_va))
            f1_scores[m_name].append(f1_score(y_f_va, pred_va, zero_division=0))

    return {
        m: {
            "cv_auc_mean": round(float(np.mean(auc_scores[m])), 4),
            "cv_auc_std": round(float(np.std(auc_scores[m])), 4),
            "cv_f1_mean": round(float(np.mean(f1_scores[m])), 4),
        }
        for m in model_names
    }


def train_and_save_dataset(
    X_train,
    X_test,
    y_train,
    y_test,
    train_groups,
    preprocessor,
    dataset_slug: str,
    bundle_filename: str,
    best_model_filename: str,
):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    spw = round(n_neg / float(n_pos), 4)

    # Bước 1: Đánh giá 5-fold GroupCV CHỈ TRÊN TẬP TRAIN để chọn mô hình tối ưu không lộ Test
    cv_summary = evaluate_train_group_cv(X_train, y_train, train_groups, preprocessor, n_splits=5)

    # Bước 2: Tạo 3-fold group-stratified CV nội bộ (kèm assertion 0% trùng X) cho SVM & Stacking
    inner_cv_splits = build_inner_group_cv_splits(
        X_train, y_train, train_groups, n_splits=3, random_state=RANDOM_STATE
    )

    print(f"\n[+] Huấn luyện 8 mô hình (Cân bằng 7/8 mô hình hỗ trợ, trừ KNN | spw={spw}) cho: {dataset_slug}")
    print(f"    Train: {len(X_train):,} | Test: {len(X_test):,} | Đặc trưng: {X_train.shape[1]}")

    pipelines = build_balanced_pipelines(preprocessor, spw, inner_cv_splits)
    rows = []
    trained = {}

    for name, pipe in pipelines.items():
        t0 = time.time()
        pipe.fit(X_train, y_train)
        elapsed = time.time() - t0

        y_pred = pipe.predict(X_test)
        pos_idx = list(pipe.classes_).index(1)
        y_prob = pipe.predict_proba(X_test)[:, pos_idx]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)
        mcc = matthews_corrcoef(y_test, y_pred)

        trained[name] = pipe
        rows.append({
            "Mô hình": name,
            "CV5 ROC-AUC (Train)": cv_summary[name]["cv_auc_mean"],
            "CV5 F1 (Train)": cv_summary[name]["cv_f1_mean"],
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall (Độ nhạy)": round(rec, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(auc, 4),
            "MCC": round(mcc, 4),
            "Thời gian train (s)": round(elapsed, 2),
        })
        print(
            f"  -> {name:20s} | CV5-AUC: {cv_summary[name]['cv_auc_mean']:.4f} | "
            f"Test Acc: {acc*100:6.2f}% | Rec: {rec*100:6.2f}% | F1: {f1:.4f} | "
            f"AUC: {auc:.4f} | MCC: {mcc:+.3f} | {elapsed:.2f}s"
        )

    df_res = pd.DataFrame(rows)
    csv_path = RESULTS_TABLES_DIR / f"{dataset_slug}_results.csv"
    df_res.to_csv(csv_path, index=False, encoding="utf-8-sig")

    bundle_path = MODELS_DIR / bundle_filename
    joblib.dump(trained, bundle_path)

    # Chọn mô hình tối ưu CHỈ DỰA TRÊN CV5 ROC-AUC (Train) (tie-break bằng CV5 F1 Train) -> 0% Test Selection Leakage
    best_row = df_res.sort_values(
        by=["CV5 ROC-AUC (Train)", "CV5 F1 (Train)"], ascending=False
    ).iloc[0]
    best_name = best_row["Mô hình"]
    joblib.dump(trained[best_name], MODELS_DIR / best_model_filename)
    print(
        f"[V] Đã lưu CSV ({csv_path.name}), bundle ({bundle_filename}) và mô hình tối ưu theo CV5 Train "
        f"({best_name}, CV5-AUC={best_row['CV5 ROC-AUC (Train)']:.4f} -> {best_model_filename})"
    )
    return df_res, trained, best_name


def run_training():
    print("-" * 76)
    print("PHẦN 4: HUẤN LUYỆN 8 MÔ HÌNH ĐỒNG NHẤT CÂN BẰNG (ZERO-OVERLAP GROUP CV)")
    print("-" * 76)

    X1_tr, X1_te, y1_tr, y1_te, g1_tr, _, _ = load_and_split_early_stage()
    train_and_save_dataset(
        X1_tr, X1_te, y1_tr, y1_te, g1_tr,
        preprocessor=build_early_stage_preprocessor(),
        dataset_slug="Dataset1_EarlyStage",
        bundle_filename="early_stage_all_models.joblib",
        best_model_filename="early_stage_best_model.joblib",
    )

    X2_tr, X2_te, y2_tr, y2_te, g2_tr, _, _ = load_and_split_cdc_survey()
    train_and_save_dataset(
        X2_tr, X2_te, y2_tr, y2_te, g2_tr,
        preprocessor=build_cdc_preprocessor(),
        dataset_slug="Dataset2_CDC",
        bundle_filename="cdc_all_models.joblib",
        best_model_filename="cdc_best_model.joblib",
    )
    print("\n" + "-" * 76)
    print(">>> HOÀN TẤT PHẦN 4: TOÀN BỘ 16 PIPELINE ĐÃ HUẤN LUYỆN & LƯU SẠCH! <<<")
    print("-" * 76)


if __name__ == "__main__":
    run_training()
