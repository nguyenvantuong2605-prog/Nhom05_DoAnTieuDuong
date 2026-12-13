"""
Nhiệm vụ 8: Giải thích mô hình học máy (Exact TreeSHAP + Permutation Importance),
kiểm chứng ánh xạ tên đặc trưng sau preprocessing, phân tích lỗi FN/FP và phân tích theo nhóm phụ (Tuổi, Giới tính).

Nguyên tắc bất biến:
- Sử dụng đúng 2 mô hình chính thức đã khóa từ Nhiệm vụ 6–7:
  + UCI: models/early_stage_final_calibrated.joblib (XGBoost Tuned, tau* = 0.27)
  + CDC: models/cdc_final_calibrated.joblib (XGBoost Tuned, tau* = 0.38)
- KHÔNG dùng kết quả phân tích lỗi trên tập Test để sửa đổi hay tối ưu lại mô hình/ngưỡng đã chốt.
- KHÔNG diễn giải Feature Importance hay SHAP thành quan hệ nhân quả (chỉ là đóng góp dự đoán / tương quan).

Chạy trực tiếp: python -m src.explainability_errors
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from lightgbm import LGBMClassifier
from scipy.special import expit
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    CDC_FEATURES,
    EARLY_STAGE_FEATURES,
    MODELS_DIR,
    RANDOM_STATE,
    RESULTS_CHARTS_DIR,
    RESULTS_TABLES_DIR,
)
from src.data_loader import load_and_split_cdc_survey, load_and_split_early_stage

UCI_VI_LABELS = {
    "Age": "Tuổi (Age)",
    "Gender": "Giới tính (Nam=1, Nữ=0)",
    "Polyuria": "Tiểu nhiều (Polyuria)",
    "Polydipsia": "Khát nước nhiều (Polydipsia)",
    "sudden weight loss": "Sụt cân đột ngột",
    "weakness": "Mệt mỏi, suy nhược",
    "Polyphagia": "Ăn nhiều, mau đói (Polyphagia)",
    "Genital thrush": "Nhiễm nấm sinh dục",
    "visual blurring": "Mờ mắt, giảm thị lực",
    "Itching": "Ngứa da kéo dài",
    "Irritability": "Dễ cáu gắt",
    "delayed healing": "Vết thương lâu lành",
    "partial paresis": "Yếu cơ / liệt nhẹ một phần",
    "muscle stiffness": "Cứng cơ (Muscle stiffness)",
    "Alopecia": "Rụng tóc nhiều (Alopecia)",
    "Obesity": "Béo phì (Obesity)",
}

CDC_VI_LABELS = {
    "BMI": "Chỉ số BMI",
    "GenHlth": "Sức khỏe tổng quát (1: Xuất sắc -> 5: Kém)",
    "MentHlth": "Số ngày tinh thần kém (30 ngày)",
    "PhysHlth": "Số ngày thể chất kém (30 ngày)",
    "Age": "Nhóm tuổi CDC (1: 18-24 -> 13: >=80)",
    "Education": "Trình độ học vấn (1 -> 6)",
    "Income": "Mức thu nhập Mỹ 2015 (1 -> 8)",
    "HighBP": "Tăng huyết áp (HighBP)",
    "HighChol": "Mỡ máu cao (HighChol)",
    "CholCheck": "Đã kiểm tra cholesterol 5 năm qua*",
    "Smoker": "Từng hút >=100 điếu thuốc",
    "Stroke": "Tiền sử đột quỵ",
    "HeartDiseaseorAttack": "Bệnh tim mạch / nhồi máu cơ tim",
    "PhysActivity": "Vận động thể chất ngoài công việc",
    "Fruits": "Ăn trái cây >=1 lần/ngày",
    "Veggies": "Ăn rau xanh >=1 lần/ngày",
    "HvyAlcoholConsump": "Uống rượu bia nặng*",
    "AnyHealthcare": "Có bảo hiểm / chăm sóc y tế*",
    "NoDocbcCost": "Từng bỏ khám vì chi phí*",
    "DiffWalk": "Khó khăn đi bộ / leo cầu thang",
    "Sex": "Giới tính (Nam=1, Nữ=0)",
}


def map_transformed_to_original(pipe, expected_orig_cols: list[str], slug: str) -> pd.DataFrame:
    """
    Kiểm tra tên đặc trưng đầu ra sau ColumnTransformer (get_feature_names_out)
    và ánh xạ chặt chẽ 1-1 về thuộc tính gốc.
    """
    prep = pipe.named_steps["preprocessor"]
    transformed_names = list(prep.get_feature_names_out())
    assert len(transformed_names) == len(expected_orig_cols), (
        f"{slug}: Số cột sau tiền xử lý ({len(transformed_names)}) != số đặc trưng gốc ({len(expected_orig_cols)})!"
    )

    rows = []
    for idx, (t_name, orig_col) in enumerate(zip(transformed_names, expected_orig_cols)):
        prefix, body = t_name.split("__", 1)
        if slug == "Dataset1_EarlyStage":
            if prefix == "num":
                assert body == orig_col
                enc_desc = "StandardScaler(Age) — biến số liên tục"
            else:
                # OneHotEncoder(drop='first'): 'Gender_Male' hoặc '<symptom>_Yes'
                expected_suffix = "_Male" if orig_col == "Gender" else "_Yes"
                assert body == f"{orig_col}{expected_suffix}", f"Lệch ánh xạ UCI: {t_name} vs {orig_col}"
                ref_cat = "Female" if orig_col == "Gender" else "No"
                pos_cat = "Male" if orig_col == "Gender" else "Yes"
                enc_desc = f"OHE(drop='first'): {pos_cat}=1, {ref_cat}=0"
            vi_name = UCI_VI_LABELS[orig_col]
        else:
            assert body == orig_col, f"Lệch ánh xạ CDC: {t_name} vs {orig_col}"
            enc_desc = (
                "StandardScaler (biến số/thứ bậc)"
                if prefix == "num"
                else "Giữ nguyên nhị phân 0/1 (không scale)"
            )
            vi_name = CDC_VI_LABELS[orig_col]

        rows.append({
            "Dataset": slug,
            "Index": idx,
            "Transformed_Feature": t_name,
            "Original_Feature": orig_col,
            "Label_VI": vi_name,
            "Encoding_Rule": enc_desc,
        })
    return pd.DataFrame(rows)


def compute_exact_treeshap(pipe, X_df: pd.DataFrame, slug: str) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Tính giá trị TreeSHAP chính xác (Lundberg & Lee) trực tiếp từ engine C++ của XGBoost/LightGBM
    trong không gian log-odds, kèm kiểm chứng cộng tính: sigmoid(base + sum(shap)) == predict_proba.
    Trả về: (shap_matrix [n, d], base_values [n], max_prob_error).
    """
    prep = pipe.named_steps["preprocessor"]
    clf = pipe.named_steps["classifier"]
    X_t = prep.transform(X_df)
    t_names = list(prep.get_feature_names_out())

    if isinstance(clf, xgb.XGBClassifier):
        dmat = xgb.DMatrix(X_t, feature_names=t_names)
        contribs = clf.get_booster().predict(dmat, pred_contribs=True)
    elif isinstance(clf, LGBMClassifier):
        contribs = clf.predict_proba(X_t, pred_contrib=True)
    else:
        raise TypeError(f"{slug}: compute_exact_treeshap chỉ hỗ trợ XGBoost/LightGBM, nhận được {type(clf).__name__}")

    shap_vals = contribs[:, :-1]
    base_vals = contribs[:, -1]
    prob_from_shap = expit(shap_vals.sum(axis=1) + base_vals)
    prob_direct = pipe.predict_proba(X_df)[:, list(pipe.classes_).index(1)]
    max_err = float(np.max(np.abs(prob_from_shap - prob_direct)))
    assert max_err < 1e-5, f"{slug}: Lỗi cộng tính TreeSHAP vượt ngưỡng ({max_err})!"
    return shap_vals, base_vals, max_err


def compute_global_explainability(
    pipe,
    X_ref: pd.DataFrame,
    y_ref: pd.Series,
    mapping_df: pd.DataFrame,
    slug: str,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, float]:
    """Kết hợp Exact TreeSHAP + Permutation Importance (ROC-AUC) + Native Model Importance."""
    shap_vals, base_vals, max_err = compute_exact_treeshap(pipe, X_ref, slug)

    # Permutation Importance tính trực tiếp trên cột đầu vào gốc (X_ref, y_ref)
    perm = permutation_importance(
        pipe,
        X_ref,
        y_ref,
        scoring="roc_auc",
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    clf = pipe.named_steps["classifier"]
    native_imp = clf.feature_importances_.astype(float)
    native_pct = (native_imp / np.sum(native_imp)) * 100.0

    # Tính dấu định hướng (tương quan giữa giá trị cột đã transform với SHAP của cột đó)
    X_t = pipe.named_steps["preprocessor"].transform(X_ref)
    rows = []
    for i, r in mapping_df.iterrows():
        s_col = shap_vals[:, i]
        x_col = X_t[:, i]
        corr_dir = float(np.corrcoef(x_col, s_col)[0, 1]) if np.std(s_col) > 1e-12 and np.std(x_col) > 1e-12 else 0.0
        direction = "Tăng điểm nguy cơ (+)" if corr_dir > 0.05 else ("Giảm điểm nguy cơ (-)" if corr_dir < -0.05 else "Phi tuyến / hỗn hợp")
        rows.append({
            "Original_Feature": r["Original_Feature"],
            "Transformed_Feature": r["Transformed_Feature"],
            "Label_VI": r["Label_VI"],
            "Mean_Abs_SHAP": round(float(np.mean(np.abs(s_col))), 4),
            "SHAP_Direction_Corr": round(corr_dir, 3),
            "Direction_Note": direction,
            "Perm_AUC_Mean": round(float(perm.importances_mean[i]), 4),
            "Perm_AUC_Std": round(float(perm.importances_std[i]), 4),
            "Native_Importance (%)": round(float(native_pct[i]), 2),
        })

    df_glob = pd.DataFrame(rows).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
    return df_glob, shap_vals, base_vals, max_err


def build_local_case_explanation(
    idx: int,
    case_type: str,
    X_df: pd.DataFrame,
    y_true: pd.Series,
    probs: np.ndarray,
    tau: float,
    shap_vals: np.ndarray,
    base_vals: np.ndarray,
    mapping_df: pd.DataFrame,
) -> dict:
    """Trích xuất giải thích cục bộ cho 1 hồ sơ cụ thể với kiểm chứng cộng tính chính xác."""
    row_raw = X_df.iloc[idx].to_dict()
    s_row = shap_vals[idx]
    b_val = float(base_vals[idx])
    logit = float(b_val + np.sum(s_row))
    prob_val = float(probs[idx])
    pred_cls = int(prob_val >= tau)
    actual_cls = int(y_true.iloc[idx])

    contribs = []
    for i, r in mapping_df.iterrows():
        orig = r["Original_Feature"]
        val = row_raw[orig]
        if isinstance(val, (np.integer,)):
            val = int(val)
        elif isinstance(val, (np.floating,)):
            val = float(val)
        contribs.append({
            "feature": orig,
            "label_vi": r["Label_VI"],
            "value": val,
            "shap_log_odds": round(float(s_row[i]), 4),
        })
    contribs_sorted = sorted(contribs, key=lambda d: abs(d["shap_log_odds"]), reverse=True)
    return {
        "case_type": case_type,
        "test_row_index": int(idx),
        "actual_label": actual_cls,
        "predicted_label": pred_cls,
        "threshold": tau,
        "predicted_prob": round(prob_val, 4),
        "base_value_log_odds": round(b_val, 4),
        "final_log_odds": round(logit, 4),
        "reconstructed_prob": round(float(expit(logit)), 4),
        "top_contributions": contribs_sorted[:8],
    }


# Quy ước cảnh báo cỡ mẫu nội bộ của nhóm (KHÔNG phải tiêu chuẩn lâm sàng)
SUBGROUP_MIN_TOTAL = 40
SUBGROUP_MIN_CLASS = 30


def _evaluate_subgroup_row(slug: str, axis_name: str, grp_val: str, yt: np.ndarray, yp: np.ndarray, pr: np.ndarray) -> dict:
    """Tính thống kê mô tả theo từng nhóm phụ kèm cảnh báo riêng theo mẫu số của Recall (P) và Specificity (N)."""
    n_g = int(len(yt))
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(yt, yp, labels=[0, 1]).ravel())
    n_pos = tp + fn  # mẫu số của Recall
    n_neg = tn + fp  # mẫu số của Specificity

    rec = float(tp) / float(n_pos) if n_pos > 0 else np.nan
    spec = float(tn) / float(n_neg) if n_neg > 0 else np.nan
    prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else np.nan
    f1 = float(2 * tp) / float(2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else np.nan
    auc_v = float(roc_auc_score(yt, pr)) if len(np.unique(yt)) == 2 else np.nan

    total_flag = f"Nhỏ (n<{SUBGROUP_MIN_TOTAL})" if n_g < SUBGROUP_MIN_TOTAL else f"Đủ tổng (n>={SUBGROUP_MIN_TOTAL})"
    if n_pos == 0:
        rec_flag = "Không xác định (N/A, P=0)"
    elif n_pos < SUBGROUP_MIN_CLASS:
        rec_flag = f"Kém tin cậy (P={n_pos}<{SUBGROUP_MIN_CLASS})"
    else:
        rec_flag = f"Ổn định theo quy ước (P>={SUBGROUP_MIN_CLASS})"

    if n_neg == 0:
        spec_flag = "Không xác định (N/A, N=0)"
    elif n_neg < SUBGROUP_MIN_CLASS:
        spec_flag = f"Kém tin cậy (N={n_neg}<{SUBGROUP_MIN_CLASS})"
    else:
        spec_flag = f"Ổn định theo quy ước (N>={SUBGROUP_MIN_CLASS})"

    warn_parts = []
    if n_g < SUBGROUP_MIN_TOTAL:
        warn_parts.append(f"n={n_g}<{SUBGROUP_MIN_TOTAL}")
    if n_pos == 0:
        warn_parts.append("Recall N/A (P=0)")
    elif n_pos < SUBGROUP_MIN_CLASS:
        warn_parts.append(f"Recall kém tin cậy (P={n_pos}<{SUBGROUP_MIN_CLASS})")
    if n_neg == 0:
        warn_parts.append("Spec N/A (N=0)")
    elif n_neg < SUBGROUP_MIN_CLASS:
        warn_parts.append(f"Spec kém tin cậy (N={n_neg}<{SUBGROUP_MIN_CLASS})")

    summary_warn = (
        f"Cẩn trọng: {', '.join(warn_parts)}"
        if warn_parts
        else "Đủ mẫu theo quy ước nhóm"
    )

    return {
        "Dataset": slug,
        "Phân nhóm": axis_name,
        "Nhóm phụ": str(grp_val),
        "n": n_g,
        "Số dương (P)": n_pos,
        "Số âm (N)": n_neg,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Tỷ lệ dương (%)": round(float(n_pos / n_g * 100.0), 1),
        "Recall": round(rec, 4) if not np.isnan(rec) else np.nan,
        "Specificity": round(spec, 4) if not np.isnan(spec) else np.nan,
        "Precision": round(prec, 4) if not np.isnan(prec) else np.nan,
        "F1-Score": round(f1, 4) if not np.isnan(f1) else np.nan,
        "ROC-AUC": round(auc_v, 4) if not np.isnan(auc_v) else np.nan,
        "Cảnh báo cỡ mẫu tổng": total_flag,
        "Cảnh báo Recall": rec_flag,
        "Cảnh báo Specificity": spec_flag,
        "Cảnh báo cỡ mẫu": summary_warn,
    }


def _compute_subgroups_df(slug: str, X_te: pd.DataFrame, y_te: pd.Series, probs: np.ndarray, tau: float) -> pd.DataFrame:
    df = X_te.copy()
    df["_y"] = y_te.to_numpy(dtype=int)
    df["_pred"] = (probs >= tau).astype(int)
    df["_prob"] = probs

    if slug == "Dataset1_EarlyStage":
        df["_gender_grp"] = df["Gender"].map({"Female": "Nữ (Female)", "Male": "Nam (Male)"})
        df["_age_grp"] = pd.cut(df["Age"], bins=[0, 39, 55, 120], labels=["< 40 tuổi", "40–55 tuổi", "> 55 tuổi"])
        group_specs = [("Giới tính", "_gender_grp"), ("Nhóm tuổi", "_age_grp")]
    else:
        df["_gender_grp"] = df["Sex"].map({0: "Nữ (Sex=0)", 1: "Nam (Sex=1)"})
        df["_age_grp"] = pd.cut(
            df["Age"],
            bins=[0, 5, 8, 11, 14],
            labels=["18–44 tuổi (1–5)", "45–59 tuổi (6–8)", "60–74 tuổi (9–11)", "≥ 75 tuổi (12–13)"],
        )
        group_specs = [("Giới tính", "_gender_grp"), ("Nhóm tuổi", "_age_grp")]

    sub_rows = []
    for axis_name, col_grp in group_specs:
        for grp_val, sub in df.groupby(col_grp, observed=False):
            if len(sub) == 0:
                continue
            sub_rows.append(
                _evaluate_subgroup_row(
                    slug, axis_name, str(grp_val),
                    sub["_y"].to_numpy(), sub["_pred"].to_numpy(), sub["_prob"].to_numpy(),
                )
            )
    return pd.DataFrame(sub_rows)


def build_oof_vs_test_specificity_gap(cal_cfg: dict) -> pd.DataFrame:
    """Lập bảng thống kê mô tả chênh lệch Specificity giữa sàn yêu cầu, OOF và Test nội bộ."""
    rows = []
    for slug, label in [
        ("Dataset1_EarlyStage", "Early Stage UCI"),
        ("Dataset2_CDC", "CDC BRFSS 2015"),
    ]:
        c = cal_cfg[slug]
        spec_floor = float(c["oof_strategies"]["spec_floor"])
        oof_s = c["oof_strategies"]["f2_with_spec_floor"]
        te_s = c["final_test_locked_tau_star"]
        spec_oof = float(oof_s["Specificity"])
        spec_te = float(te_s["Specificity"])
        rows.append({
            "Dataset": slug,
            "Tên bộ dữ liệu": label,
            "Mô hình chính thức": c["official_model"],
            "Ngưỡng τ* (OOF)": float(c["chosen_threshold"]),
            "Sàn Specificity (%)": round(spec_floor * 100.0, 2),
            "Specificity OOF (%)": round(spec_oof * 100.0, 2),
            "OOF TN / N": f"{int(oof_s['TN']):,} / {int(oof_s['TN'] + oof_s['FP']):,}",
            "Specificity Test (%)": round(spec_te * 100.0, 2),
            "Test TN / N": f"{int(te_s['TN']):,} / {int(te_s['TN'] + te_s['FP']):,}",
            "OOF - Sàn (đpt)": round((spec_oof - spec_floor) * 100.0, 2),
            "Test - Sàn (đpt)": round((spec_te - spec_floor) * 100.0, 2),
            "Test - OOF (đpt)": round((spec_te - spec_oof) * 100.0, 2),
            "Trạng thái trên OOF": "Đạt sàn" if spec_oof >= spec_floor else "Không đạt sàn",
            "Trạng thái trên Test": "Đạt sàn" if spec_te >= spec_floor else "Không đạt sàn",
        })
    return pd.DataFrame(rows)


def export_descriptive_supplements():
    """
    Chỉ bổ sung thống kê mô tả từ mô hình đã khóa và bảng cấu hình hiện có:
    - results/tables/subgroup_analysis_descriptive_stats.csv (chi tiết P, N, TP, TN, FP, FN & cảnh báo riêng Recall/Spec)
    - results/tables/oof_vs_test_specificity_gap.csv (so sánh sàn Spec, OOF Spec và Test Spec theo đpt)
    TUYỆT ĐỐI không huấn luyện lại mô hình và không ghi đè các file kết quả thực nghiệm gốc.
    """
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_TABLES_DIR / "final_threshold_calibration_config.json", "r", encoding="utf-8") as f:
        cal_cfg = json.load(f)

    _, X1_te, _, y1_te, _, _, _ = load_and_split_early_stage()
    _, X2_te, _, y2_te, _, _, _ = load_and_split_cdc_survey()

    m1 = joblib.load(MODELS_DIR / cal_cfg["Dataset1_EarlyStage"]["final_model_file"])
    m2 = joblib.load(MODELS_DIR / cal_cfg["Dataset2_CDC"]["final_model_file"])
    tau1 = float(cal_cfg["Dataset1_EarlyStage"]["chosen_threshold"])
    tau2 = float(cal_cfg["Dataset2_CDC"]["chosen_threshold"])

    p1_te = m1.predict_proba(X1_te)[:, list(m1.classes_).index(1)]
    p2_te = m2.predict_proba(X2_te)[:, list(m2.classes_).index(1)]

    sub_uci = _compute_subgroups_df("Dataset1_EarlyStage", X1_te, y1_te, p1_te, tau1)
    sub_cdc = _compute_subgroups_df("Dataset2_CDC", X2_te, y2_te, p2_te, tau2)
    sub_desc = pd.concat([sub_uci, sub_cdc], ignore_index=True)
    sub_desc_path = RESULTS_TABLES_DIR / "subgroup_analysis_descriptive_stats.csv"
    sub_desc.to_csv(sub_desc_path, index=False, encoding="utf-8-sig")

    gap_df = build_oof_vs_test_specificity_gap(cal_cfg)
    gap_path = RESULTS_TABLES_DIR / "oof_vs_test_specificity_gap.csv"
    gap_df.to_csv(gap_path, index=False, encoding="utf-8-sig")
    print(f"[OK] Đã xuất thống kê mô tả bổ sung: {sub_desc_path.name} ({len(sub_desc)} dòng) và {gap_path.name} ({len(gap_df)} dòng).")
    return sub_desc, gap_df


def analyze_errors_and_subgroups(
    slug: str,
    X_te: pd.DataFrame,
    y_te: pd.Series,
    probs: np.ndarray,
    tau: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Phân tích chi tiết lỗi FN/FP (thuần chẩn đoán, không sửa mô hình) và hiệu năng theo Tuổi & Giới tính."""
    y_arr = y_te.to_numpy(dtype=int)
    pred = (probs >= tau).astype(int)

    df = X_te.copy()
    df["_y"] = y_arr
    df["_pred"] = pred
    df["_prob"] = probs
    df["_outcome"] = np.where(
        (y_arr == 1) & (pred == 1), "TP",
        np.where((y_arr == 0) & (pred == 0), "TN",
                 np.where((y_arr == 1) & (pred == 0), "FN", "FP"))
    )

    # 1. Tóm tắt hồ sơ lỗi FN/FP vs TP/TN
    err_rows = []
    for grp_lbl in ["TP", "FN", "FP", "TN"]:
        sub = df[df["_outcome"] == grp_lbl]
        rec = {
            "Dataset": slug,
            "Nhóm kết quả": grp_lbl,
            "Số mẫu": int(len(sub)),
            "Prob trung bình": round(float(sub["_prob"].mean()), 4) if len(sub) else np.nan,
            "Prob min–max": f"{sub['_prob'].min():.3f}–{sub['_prob'].max():.3f}" if len(sub) else "-",
            "Gần biên (|p-tau|<=0.15)": int((np.abs(sub["_prob"] - tau) <= 0.15).sum()),
        }
        if slug == "Dataset1_EarlyStage":
            rec["Tuổi TB"] = round(float(sub["Age"].mean()), 1) if len(sub) else np.nan
            rec["Tỷ lệ Nữ (%)"] = round(float((sub["Gender"] == "Female").mean() * 100), 1) if len(sub) else np.nan
            rec["Polyuria=Yes (%)"] = round(float((sub["Polyuria"] == "Yes").mean() * 100), 1) if len(sub) else np.nan
            rec["Polydipsia=Yes (%)"] = round(float((sub["Polydipsia"] == "Yes").mean() * 100), 1) if len(sub) else np.nan
            sym_cols = [c for c in EARLY_STAGE_FEATURES if c not in ("Age", "Gender")]
            rec["Số triệu chứng TB (/14)"] = round(float((sub[sym_cols] == "Yes").sum(axis=1).mean()), 2) if len(sub) else np.nan
        else:
            rec["BMI TB"] = round(float(sub["BMI"].mean()), 1) if len(sub) else np.nan
            rec["GenHlth TB (1-5)"] = round(float(sub["GenHlth"].mean()), 2) if len(sub) else np.nan
            rec["Age_cat TB (1-13)"] = round(float(sub["Age"].mean()), 2) if len(sub) else np.nan
            rec["HighBP=1 (%)"] = round(float(sub["HighBP"].mean() * 100), 1) if len(sub) else np.nan
            rec["HighChol=1 (%)"] = round(float(sub["HighChol"].mean() * 100), 1) if len(sub) else np.nan
            rec["DiffWalk=1 (%)"] = round(float(sub["DiffWalk"].mean() * 100), 1) if len(sub) else np.nan
        err_rows.append(rec)
    df_err_summary = pd.DataFrame(err_rows)

    # Kiểm tra bao nhiêu lỗi FN/FP trên CDC nằm trong nhóm xung đột nhãn (irreducible Bayes error)
    extra_diag = {}
    if slug == "Dataset2_CDC":
        g_nunique = df.groupby(CDC_FEATURES)["_y"].transform("nunique")
        in_conflict = g_nunique > 1
        fn_mask = df["_outcome"] == "FN"
        fp_mask = df["_outcome"] == "FP"
        extra_diag["cdc_test_conflict_rows"] = int(in_conflict.sum())
        extra_diag["cdc_fn_in_conflict_rows"] = int((fn_mask & in_conflict).sum())
        extra_diag["cdc_fp_in_conflict_rows"] = int((fp_mask & in_conflict).sum())
    else:
        # Lưu toàn bộ 2 FN và 14 FP của UCI để phân tích từng hồ sơ
        uci_err_cases = df[df["_outcome"].isin(["FN", "FP"])].copy()
        uci_err_cases.to_csv(RESULTS_TABLES_DIR / "error_analysis_uci_cases.csv", index=True, encoding="utf-8-sig")

    # 2. Phân tích hiệu năng theo nhóm phụ (Giới tính & Độ tuổi) — kiểm tra cỡ mẫu theo cả n, P và N
    df_sub = _compute_subgroups_df(slug, X_te, y_te, probs, tau)
    return df_err_summary, df_sub, extra_diag


def plot_all_explainability_charts(
    glob_uci: pd.DataFrame,
    glob_cdc: pd.DataFrame,
    local_cases: dict,
    err_uci: pd.DataFrame,
    err_cdc: pd.DataFrame,
    sub_all: pd.DataFrame,
    meta: dict,
):
    RESULTS_CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    m_uci = meta["uci_model"]
    m_cdc = meta["cdc_model"]
    n_uci_te = meta["uci_n_test"]
    n_cdc_te = meta["cdc_n_test"]
    tau_uci = meta["uci_tau"]
    tau_cdc = meta["cdc_tau"]

    # Chart 1: Global Explainability (Mean |TreeSHAP| & Permutation Importance ROC-AUC)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5), dpi=300)
    for row_idx, (df_g, title) in enumerate([
        (glob_uci.head(10), f"Kịch bản 1: Early Stage UCI — {m_uci}"),
        (glob_cdc.head(10), f"Kịch bản 2: CDC BRFSS 2015 — {m_cdc}"),
    ]):
        df_p = df_g.iloc[::-1].reset_index(drop=True)
        colors_dir = [
            "#DC2626" if "Tăng" in d else ("#0284C7" if "Giảm" in d else "#64748B")
            for d in df_p["Direction_Note"]
        ]
        # Left: Mean |TreeSHAP|
        ax0 = axes[row_idx, 0]
        bars = ax0.barh(df_p["Label_VI"], df_p["Mean_Abs_SHAP"], color=colors_dir, alpha=0.88, height=0.65)
        for b, v in zip(bars, df_p["Mean_Abs_SHAP"]):
            ax0.text(v + df_p["Mean_Abs_SHAP"].max() * 0.015, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.3, fontweight="bold")
        ax0.set_xlim(0, df_p["Mean_Abs_SHAP"].max() * 1.18)
        ax0.set_xlabel("Mean |TreeSHAP| (mức đóng góp log-odds trung bình)")
        ax0.set_title(f"{title} — Top 10 Exact TreeSHAP\n(Đỏ: tương quan dương | Xanh: tương quan âm — KHÔNG phải nhân quả)", fontsize=9.8, fontweight="bold")
        ax0.grid(axis="x", linestyle=":", alpha=0.7)

        # Right: Permutation Importance (ROC-AUC)
        df_perm = df_g.sort_values("Perm_AUC_Mean", ascending=True).reset_index(drop=True)
        ax1 = axes[row_idx, 1]
        ax1.barh(
            df_perm["Label_VI"],
            df_perm["Perm_AUC_Mean"],
            xerr=df_perm["Perm_AUC_Std"],
            capsize=3,
            color="#0F4C81",
            alpha=0.88,
            height=0.65,
        )
        ax1.set_xlabel("Giảm ROC-AUC khi hoán vị đặc trưng (Mean ± Std, 15 lần lặp)")
        ax1.set_title(f"{title} — Permutation Importance (ROC-AUC)", fontsize=9.8, fontweight="bold")
        ax1.grid(axis="x", linestyle=":", alpha=0.7)

    plt.suptitle("Giải thích toàn cục (Global Explainability): Exact TreeSHAP & Permutation Importance", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_CHARTS_DIR / "explain_global_uci_cdc.png", dpi=300)
    plt.close()

    # Chart 2: Local TreeSHAP Explanations (2x2: TP & TN for UCI and CDC)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), dpi=300)
    panels = [
        (axes[0, 0], local_cases["Dataset1_EarlyStage"]["TP"], "UCI — Hồ sơ Dương tính đúng (TP)"),
        (axes[0, 1], local_cases["Dataset1_EarlyStage"]["TN"], "UCI — Hồ sơ Âm tính đúng (TN)"),
        (axes[1, 0], local_cases["Dataset2_CDC"]["TP"], "CDC — Hồ sơ Dương tính đúng (TP)"),
        (axes[1, 1], local_cases["Dataset2_CDC"]["TN"], "CDC — Hồ sơ Âm tính đúng (TN)"),
    ]
    for ax, case, title in panels:
        top_c = case["top_contributions"][:7][::-1]
        labels = [f"{c['label_vi']} = {c['value']}" for c in top_c]
        vals = [c["shap_log_odds"] for c in top_c]
        cols = ["#DC2626" if v >= 0 else "#0284C7" for v in vals]
        bars = ax.barh(labels, vals, color=cols, alpha=0.88, height=0.62)
        ax.axvline(0.0, color="#334155", linewidth=1.1)
        span = max(abs(min(vals)), abs(max(vals)), 0.1)
        ax.set_xlim(-span * 1.28, span * 1.28)
        for b, v in zip(bars, vals):
            offset = span * 0.04 if v >= 0 else -span * 0.04
            ha = "left" if v >= 0 else "right"
            ax.text(v + offset, b.get_y() + b.get_height() / 2, f"{v:+.3f}", va="center", ha=ha, fontsize=8.2, fontweight="bold")
        ax.set_xlabel("Đóng góp TreeSHAP (log-odds)")
        ax.set_title(
            f"{title} | P={case['predicted_prob']*100:.1f}% (tau*={case['threshold']:.2f})\n"
            f"Base={case['base_value_log_odds']:+.2f} -> Final logit={case['final_log_odds']:+.2f}",
            fontsize=9.6,
            fontweight="bold",
        )
        ax.grid(axis="x", linestyle=":", alpha=0.7)

    plt.suptitle("Giải thích cục bộ (Local TreeSHAP): Tại sao từng hồ sơ được dự đoán Dương tính / Âm tính", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_CHARTS_DIR / "explain_local_cases_uci_cdc.png", dpi=300)
    plt.close()

    # Chart 3: Error Analysis FN vs FP vs TP vs TN
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.4), dpi=300)
    # UCI panel
    u_ord = err_uci.set_index("Nhóm kết quả").loc[["TP", "FN", "FP", "TN"]]
    x = np.arange(4)
    w = 0.26
    axes[0].bar(x - w, u_ord["Polyuria=Yes (%)"], w, color="#DC2626", alpha=0.88, label="Polyuria = Yes (%)")
    axes[0].bar(x, u_ord["Polydipsia=Yes (%)"], w, color="#D97706", alpha=0.88, label="Polydipsia = Yes (%)")
    axes[0].bar(x + w, u_ord["Tỷ lệ Nữ (%)"], w, color="#0F4C81", alpha=0.88, label="Giới tính Nữ (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{k}\n(n={int(u_ord.loc[k, 'Số mẫu'])})" for k in ["TP", "FN", "FP", "TN"]], fontsize=9.2)
    axes[0].set_ylabel("Tỷ lệ trong nhóm (%)")
    axes[0].set_ylim(0, 112)
    axes[0].set_title(f"UCI (Test={n_uci_te:,}, tau*={tau_uci:.2f}): Hồ sơ đặc trưng của TP / FN / FP / TN", fontsize=10.2, fontweight="bold")
    axes[0].grid(axis="y", linestyle=":", alpha=0.7)
    axes[0].legend(loc="upper right", fontsize=8.3)

    # CDC panel
    c_ord = err_cdc.set_index("Nhóm kết quả").loc[["TP", "FN", "FP", "TN"]]
    axes[1].bar(x - w, c_ord["HighBP=1 (%)"], w, color="#DC2626", alpha=0.88, label="HighBP = 1 (%)")
    axes[1].bar(x, c_ord["HighChol=1 (%)"], w, color="#D97706", alpha=0.88, label="HighChol = 1 (%)")
    axes[1].bar(x + w, c_ord["DiffWalk=1 (%)"], w, color="#0F4C81", alpha=0.88, label="DiffWalk = 1 (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{k}\n(n={int(c_ord.loc[k, 'Số mẫu']):,})" for k in ["TP", "FN", "FP", "TN"]], fontsize=9.2)
    axes[1].set_ylabel("Tỷ lệ có yếu tố nguy cơ (%)")
    axes[1].set_ylim(0, 100)
    axes[1].set_title(f"CDC (Test={n_cdc_te:,}, tau*={tau_cdc:.2f}): Hồ sơ đặc trưng của TP / FN / FP / TN", fontsize=10.2, fontweight="bold")
    axes[1].grid(axis="y", linestyle=":", alpha=0.7)
    axes[1].legend(loc="upper right", fontsize=8.3)

    plt.suptitle("Phân tích lỗi dự đoán (False Negative & False Positive) — Thuần chẩn đoán, không sửa mô hình", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_CHARTS_DIR / "error_analysis_fn_fp.png", dpi=300)
    plt.close()

    # Chart 4: Subgroup Performance by Gender & Age (CDC & UCI)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4), dpi=300)
    for ax, (slug, title) in zip(
        axes,
        [
            ("Dataset1_EarlyStage", f"UCI (Test={n_uci_te:,} — lưu ý cỡ mẫu nhỏ từng nhóm)"),
            ("Dataset2_CDC", f"CDC BRFSS 2015 (Test={n_cdc_te:,} — đủ mẫu thống kê)"),
        ],
    ):
        sub = sub_all[sub_all["Dataset"] == slug].reset_index(drop=True)
        x = np.arange(len(sub))
        w = 0.27
        ax.bar(x - w, sub["Recall"], w, color="#DC2626", alpha=0.88, label="Recall (Độ nhạy)")
        ax.bar(x, sub["Specificity"], w, color="#0F4C81", alpha=0.88, label="Specificity (Độ đặc hiệu)")
        ax.bar(x + w, sub["ROC-AUC"], w, color="#059669", alpha=0.88, label="ROC-AUC")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r['Nhóm phụ']}\n(n={r['n']})" for _, r in sub.iterrows()], rotation=18, ha="right", fontsize=8.4)
        ax.set_ylim(0.0, 1.12)
        ax.set_ylabel("Giá trị chỉ số")
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.7)
        ax.legend(loc="lower right", fontsize=8.3)

    plt.suptitle("Phân tích hiệu năng theo Giới tính & Nhóm tuổi (Subgroup Analysis)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_CHARTS_DIR / "subgroup_fairness_age_gender.png", dpi=300)
    plt.close()


def run_explainability_and_error_analysis():
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_TABLES_DIR / "final_threshold_calibration_config.json", "r", encoding="utf-8") as f:
        cal_cfg = json.load(f)

    X1_tr, X1_te, y1_tr, y1_te, _, _, _ = load_and_split_early_stage()
    X2_tr, X2_te, y2_tr, y2_te, _, _, _ = load_and_split_cdc_survey()

    m1 = joblib.load(MODELS_DIR / cal_cfg["Dataset1_EarlyStage"]["final_model_file"])
    m2 = joblib.load(MODELS_DIR / cal_cfg["Dataset2_CDC"]["final_model_file"])
    tau1 = float(cal_cfg["Dataset1_EarlyStage"]["chosen_threshold"])
    tau2 = float(cal_cfg["Dataset2_CDC"]["chosen_threshold"])

    print("-" * 98)
    print("NHIỆM VỤ 8: GIẢI THÍCH MÔ HÌNH (EXACT TREESHAP + PERMUTATION) & PHÂN TÍCH LỖI FN/FP")
    print("-" * 98)

    # 1. Kiểm chứng ánh xạ tên đặc trưng sau preprocessing
    map1 = map_transformed_to_original(m1, EARLY_STAGE_FEATURES, "Dataset1_EarlyStage")
    map2 = map_transformed_to_original(m2, CDC_FEATURES, "Dataset2_CDC")
    pd.concat([map1, map2], ignore_index=True).to_csv(
        RESULTS_TABLES_DIR / "explain_feature_mapping.csv", index=False, encoding="utf-8-sig"
    )
    print(f"[1] Ánh xạ đặc trưng 1-1 sau preprocessing: UCI ({len(map1)} cột) & CDC ({len(map2)} cột) — KHỚP 100%.")

    # 2. Giải thích toàn cục (dùng tập Test độc lập chỉ để giải thích & phân tích lỗi, KHÔNG sửa mô hình)
    glob1, shap1_te, base1_te, err1 = compute_global_explainability(m1, X1_te, y1_te, map1, "Dataset1_EarlyStage")
    glob2, shap2_te, base2_te, err2 = compute_global_explainability(m2, X2_te, y2_te, map2, "Dataset2_CDC")
    glob1.to_csv(RESULTS_TABLES_DIR / "explain_global_uci.csv", index=False, encoding="utf-8-sig")
    glob2.to_csv(RESULTS_TABLES_DIR / "explain_global_cdc.csv", index=False, encoding="utf-8-sig")

    m_uci = cal_cfg["Dataset1_EarlyStage"]["official_model"]
    m_cdc = cal_cfg["Dataset2_CDC"]["official_model"]
    print(f"\n[2] Kiểm chứng cộng tính Exact TreeSHAP: max |sigmoid(base+sum) - prob| = UCI {err1:.2e} | CDC {err2:.2e}")
    print(f"\n  Top 8 đặc trưng UCI ({m_uci}):")
    print(glob1[["Original_Feature", "Mean_Abs_SHAP", "SHAP_Direction_Corr", "Perm_AUC_Mean", "Native_Importance (%)"]].head(8).to_string(index=False))
    print(f"\n  Top 8 đặc trưng CDC ({m_cdc}):")
    print(glob2[["Original_Feature", "Mean_Abs_SHAP", "SHAP_Direction_Corr", "Perm_AUC_Mean", "Native_Importance (%)"]].head(8).to_string(index=False))

    # 3. Giải thích cục bộ cho 4 nhóm đại diện (TP, TN, FN, FP) trên cả 2 dataset
    p1_te = m1.predict_proba(X1_te)[:, list(m1.classes_).index(1)]
    p2_te = m2.predict_proba(X2_te)[:, list(m2.classes_).index(1)]

    local_cases = {}
    for slug, X_te, y_te, probs, tau, shap_m, base_v, map_df in [
        ("Dataset1_EarlyStage", X1_te, y1_te, p1_te, tau1, shap1_te, base1_te, map1),
        ("Dataset2_CDC", X2_te, y2_te, p2_te, tau2, shap2_te, base2_te, map2),
    ]:
        yt = y_te.to_numpy(dtype=int)
        yp = (probs >= tau).astype(int)
        tp_idxs = np.where((yt == 1) & (yp == 1))[0]
        tn_idxs = np.where((yt == 0) & (yp == 0))[0]
        fn_idxs = np.where((yt == 1) & (yp == 0))[0]
        fp_idxs = np.where((yt == 0) & (yp == 1))[0]

        # Chọn ca tiêu biểu (TP xác suất cao, TN xác suất thấp, FN/FP đầu tiên rõ nét)
        pick_tp = int(tp_idxs[np.argmax(probs[tp_idxs])])
        pick_tn = int(tn_idxs[np.argmin(probs[tn_idxs])])
        pick_fn = int(fn_idxs[np.argmin(probs[fn_idxs])]) if len(fn_idxs) else None
        pick_fp = int(fp_idxs[np.argmax(probs[fp_idxs])]) if len(fp_idxs) else None

        cases = {
            "TP": build_local_case_explanation(pick_tp, "TP", X_te, y_te, probs, tau, shap_m, base_v, map_df),
            "TN": build_local_case_explanation(pick_tn, "TN", X_te, y_te, probs, tau, shap_m, base_v, map_df),
        }
        if pick_fn is not None:
            cases["FN"] = build_local_case_explanation(pick_fn, "FN", X_te, y_te, probs, tau, shap_m, base_v, map_df)
        if pick_fp is not None:
            cases["FP"] = build_local_case_explanation(pick_fp, "FP", X_te, y_te, probs, tau, shap_m, base_v, map_df)
        local_cases[slug] = cases

    with open(RESULTS_TABLES_DIR / "explain_local_cases.json", "w", encoding="utf-8") as f:
        json.dump(local_cases, f, ensure_ascii=False, indent=2)

    # 4. Phân tích lỗi FN/FP & Phân tích theo nhóm phụ (Tuổi, Giới tính)
    err_uci, sub_uci, _ = analyze_errors_and_subgroups("Dataset1_EarlyStage", X1_te, y1_te, p1_te, tau1)
    err_cdc, sub_cdc, diag_cdc = analyze_errors_and_subgroups("Dataset2_CDC", X2_te, y2_te, p2_te, tau2)

    pd.concat([err_uci, err_cdc], ignore_index=True).to_csv(
        RESULTS_TABLES_DIR / "error_analysis_summary.csv", index=False, encoding="utf-8-sig"
    )
    sub_all = pd.concat([sub_uci, sub_cdc], ignore_index=True)
    sub_all.to_csv(RESULTS_TABLES_DIR / "subgroup_analysis_age_gender.csv", index=False, encoding="utf-8-sig")

    print(f"\n[3] Tóm tắt phân tích lỗi FN/FP — Early Stage UCI (tau*={tau1:.2f}):")
    print(err_uci.to_string(index=False))
    print(f"\n[4] Tóm tắt phân tích lỗi FN/FP — CDC BRFSS 2015 (tau*={tau2:.2f}):", diag_cdc)
    print(err_cdc.to_string(index=False))
    print("\n[5] Hiệu năng theo Giới tính & Nhóm tuổi (Subgroup Analysis):")
    print(sub_all.to_string(index=False))

    # 5. Xuất 4 biểu đồ 300 DPI phục vụ bảo vệ đồ án
    chart_meta = {
        "uci_model": m_uci,
        "cdc_model": m_cdc,
        "uci_n_test": len(y1_te),
        "cdc_n_test": len(y2_te),
        "uci_tau": tau1,
        "cdc_tau": tau2,
    }
    plot_all_explainability_charts(glob1, glob2, local_cases, err_uci, err_cdc, sub_all, chart_meta)
    print("\n[V] Đã xuất 6 file bảng/JSON giải thích & phân tích lỗi + 4 biểu đồ 300 DPI vào results/charts/!")
    print("-" * 98)


if __name__ == "__main__":
    run_explainability_and_error_analysis()
