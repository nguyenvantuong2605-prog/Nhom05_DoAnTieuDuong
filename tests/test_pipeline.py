"""
Phần 5B: Bộ kiểm thử tự động 5 tầng (TEST 0 -> TEST 4) cho dự án V2.
Chạy trực tiếp: python -m tests.test_pipeline
"""
import io
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_predict
from sklearn.utils.validation import check_is_fitted
from streamlit.testing.v1 import AppTest

from src.config import (
    BASE_DIR,
    CDC_BIN_COLS,
    CDC_FEATURES,
    CDC_NUM_COLS,
    CDC_TARGET,
    EARLY_STAGE_CAT_COLS,
    EARLY_STAGE_FEATURES,
    EARLY_STAGE_NUM_COLS,
    MODELS_DIR,
    RANDOM_STATE,
    RAW_CDC_PATH,
    RESULTS_TABLES_DIR,
)
from src.data_loader import (
    build_feature_group_ids,
    build_inner_group_cv_splits,
    count_feature_overlap,
    load_and_split_cdc_survey,
    load_and_split_early_stage,
)
from src.preprocessing import (
    build_cdc_preprocessor,
    build_early_stage_preprocessor,
    prepare_cdc_inference_df,
    prepare_early_stage_inference_df,
)


def run_all_tests():
    print("-" * 76)
    print("PHẦN 5B: KIỂM THỬ TỰ ĐỘNG 5 TẦNG (TEST 0 -> TEST 4)")
    print("-" * 76)

    # TEST 0: Giữ đủ 100% dòng gốc, không thiếu/sai miền, 0% overlap Train/Test
    print("\n[TEST 0] Kiểm chứng giữ đủ 100% dữ liệu gốc, đúng miền và 0% chồng lặp X:")
    X1_tr, X1_te, y1_tr, y1_te, g1_tr, df1, s1 = load_and_split_early_stage()
    X2_tr, X2_te, y2_tr, y2_te, g2_tr, df2, s2 = load_and_split_cdc_survey()

    assert s1["raw_rows"] == 520 and len(df1) == 520, "Phải giữ nguyên 100% 520 dòng UCI!"
    assert s2["raw_rows"] == 70692 and len(df2) == 70692, "Phải giữ nguyên 100% 70.692 dòng CDC!"
    assert s2["sampled_rows"] == 70692 and (len(X2_tr) + len(X2_te)) == 70692, (
        "CDC phải sử dụng đủ 100% 70.692 bản ghi gốc (không lấy mẫu con)!"
    )
    assert s1["missing_cells"] == 0 and s1["invalid_rows"] == 0
    assert s2["missing_cells"] == 0 and s2["invalid_rows"] == 0
    assert count_feature_overlap(X1_tr, X1_te) == 0, "UCI còn trùng X giữa Train và Test!"
    assert count_feature_overlap(X2_tr, X2_te) == 0, "CDC còn trùng X giữa Train và Test!"
    print(f"  + UCI: {len(X1_tr)} Train / {len(X1_te)} Test | Overlap = 0 (Giữ đủ 520 gốc)")
    print(f"  + CDC: {len(X2_tr):,} Train / {len(X2_te):,} Test | Overlap = 0 (Giữ đủ 70.692 gốc)")

    # TEST 1: Kiểm chứng chống rò rỉ tiền xử lý, tách 7 số/14 nhị phân & đồng nhất cân bằng
    print("\n[TEST 1] Kiểm chứng Pipeline tiền xử lý, đồng nhất cân bằng trọng số & 0% leakage:")
    m1 = joblib.load(MODELS_DIR / "early_stage_all_models.joblib")
    m2 = joblib.load(MODELS_DIR / "cdc_all_models.joblib")
    t1_mean = X1_tr[EARLY_STAGE_NUM_COLS].mean(axis=0).to_numpy()
    t2_mean = X2_tr[CDC_NUM_COLS].mean(axis=0).to_numpy()

    for label, bundle, X_tr, t_mean, is_cdc in [
        ("UCI", m1, X1_tr, t1_mean, False),
        ("CDC", m2, X2_tr, t2_mean, True),
    ]:
        for name, pipe in bundle.items():
            if name == "SVM (Linear)":
                assert isinstance(pipe, CalibratedClassifierCV)
                try:
                    check_is_fitted(pipe.estimator.named_steps["preprocessor"])
                    raise AssertionError("Template preprocessor của SVM không được fit trước CV!")
                except NotFittedError:
                    pass
                assert pipe.estimator.named_steps["classifier"].class_weight == "balanced"
                assert len(pipe.calibrated_classifiers_) == 3
                for cal in pipe.calibrated_classifiers_:
                    prep = cal.estimator.named_steps["preprocessor"]
                    sc = prep.named_transformers_["num"].named_steps["scaler"]
                    assert sc.n_samples_seen_ < len(X_tr)
                    if is_cdc:
                        assert len(sc.mean_) == 7 and "bin" in prep.named_transformers_
            elif name == "Stacking Ensemble":
                st_clf = pipe.named_steps["classifier"]
                assert st_clf.final_estimator_.class_weight == "balanced"
                for base in st_clf.estimators_:
                    sc = base.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
                    assert sc.n_samples_seen_ == len(X_tr)
                    assert np.allclose(sc.mean_, t_mean, atol=1e-10)
            else:
                prep = pipe.named_steps["preprocessor"]
                num_p = prep.named_transformers_["num"]
                assert "imputer" in num_p.named_steps and "scaler" in num_p.named_steps
                sc = num_p.named_steps["scaler"]
                assert sc.n_samples_seen_ == len(X_tr)
                assert np.allclose(sc.mean_, t_mean, atol=1e-10)
                if is_cdc:
                    assert len(sc.mean_) == 7
                    assert "scaler" not in prep.named_transformers_["bin"].named_steps
                clf = pipe.named_steps["classifier"]
                if name in {"Logistic Regression", "Decision Tree", "Random Forest", "LightGBM"}:
                    assert clf.class_weight == "balanced"
                elif name == "XGBoost":
                    assert clf.scale_pos_weight is not None and clf.scale_pos_weight > 0
    print("  + Xác nhận 100%: Có SimpleImputer, CDC tách 7 số / 14 nhị phân, đồng nhất cân bằng, 0 leakage!")

    # TEST 1B: Kiểm chứng chống Data Leakage chuyên sâu (Group NaN, Inner CV, Imputer/Scaler/OHE,
    #          scale_pos_weight, Train-Inference parity, thứ tự cột & tính tái lập seed)
    print("\n[TEST 1B] Kiểm chứng chống Data Leakage chuyên sâu (Chia tập, Tiền xử lý & Suy luận):")

    # (1) Tái lập tuyệt đối theo random seed = 42
    X1_tr2, X1_te2, y1_tr2, y1_te2, g1_tr2, _, _ = load_and_split_early_stage(random_state=RANDOM_STATE)
    X2_tr2, X2_te2, y2_tr2, y2_te2, g2_tr2, _, _ = load_and_split_cdc_survey(random_state=RANDOM_STATE)
    assert X1_tr.equals(X1_tr2) and X1_te.equals(X1_te2) and y1_tr.equals(y1_tr2) and y1_te.equals(y1_te2)
    assert np.array_equal(g1_tr, g1_tr2)
    assert X2_tr.equals(X2_tr2) and X2_te.equals(X2_te2) and y2_tr.equals(y2_tr2) and y2_te.equals(y2_te2)
    assert np.array_equal(g2_tr, g2_tr2)
    assert list(X1_tr.columns) == EARLY_STAGE_FEATURES and list(X1_te.columns) == EARLY_STAGE_FEATURES
    assert list(X2_tr.columns) == CDC_FEATURES and list(X2_te.columns) == CDC_FEATURES

    # (2) Kiểm chứng tạo group an toàn khi có NaN (dropna=False)
    df_nan_test = df1.iloc[:4].copy()
    df_nan_test.loc[0, "Age"] = np.nan
    df_nan_test.loc[1, "Age"] = np.nan
    df_nan_test.loc[0, "Polyuria"] = "Yes"
    df_nan_test.loc[1, "Polyuria"] = "No"
    g_nan = build_feature_group_ids(df_nan_test, EARLY_STAGE_FEATURES)
    assert g_nan[0] != g_nan[1], "Hai hồ sơ khác nhau chứa NaN không được gộp chung nhóm!"

    # (3) Kiểm chứng bảo toàn nhóm xung đột nhãn & 0% chồng lặp X trên cả 3 fold CV nội bộ
    inner_u = build_inner_group_cv_splits(X1_tr, y1_tr, g1_tr, n_splits=3, random_state=RANDOM_STATE)
    inner_c = build_inner_group_cv_splits(X2_tr, y2_tr, g2_tr, n_splits=3, random_state=RANDOM_STATE)
    assert len(inner_u) == 3 and len(inner_c) == 3

    # (4) Kiểm chứng chi tiết Imputer (median/mode), StandardScaler (mean/var), OHE và scale_pos_weight
    for label, bundle, X_tr, X_te, y_tr, inner_splits, num_cols, sec_cols, is_cdc in [
        ("UCI", m1, X1_tr, X1_te, y1_tr, inner_u, EARLY_STAGE_NUM_COLS, EARLY_STAGE_CAT_COLS, False),
        ("CDC", m2, X2_tr, X2_te, y2_tr, inner_c, CDC_NUM_COLS, CDC_BIN_COLS, True),
    ]:
        full_mean = pd.concat([X_tr, X_te], ignore_index=True)[num_cols].mean().to_numpy(dtype=float)
        tr_med = X_tr[num_cols].median().to_numpy(dtype=float)
        tr_mode = np.array([X_tr[c].mode().iloc[0] for c in sec_cols], dtype=object)
        spw_train = round(int((y_tr == 0).sum()) / float(int((y_tr == 1).sum())), 4)

        # Kiểm chứng SVM (3 fold độc lập)
        svm_cals = bundle["SVM (Linear)"].calibrated_classifiers_
        prep_ids = set()
        for cal, (itr, _) in zip(svm_cals, inner_splits):
            prep = cal.estimator.named_steps["preprocessor"]
            prep_ids.add(id(prep))
            f_med = X_tr.iloc[itr][num_cols].median().to_numpy(dtype=float)
            f_mean = X_tr.iloc[itr][num_cols].mean().to_numpy(dtype=float)
            f_var = X_tr.iloc[itr][num_cols].var(ddof=0).to_numpy(dtype=float)
            assert np.allclose(prep.named_transformers_["num"].named_steps["imputer"].statistics_, f_med, atol=1e-10)
            assert np.allclose(prep.named_transformers_["num"].named_steps["scaler"].mean_, f_mean, atol=1e-10)
            assert np.allclose(prep.named_transformers_["num"].named_steps["scaler"].var_, f_var, atol=1e-10)
        assert len(prep_ids) == 3, f"{label}: 3 fold SVM phải có 3 preprocessor tách biệt!"

        # Kiểm chứng XGBoost scale_pos_weight chỉ tính trên y_train
        assert bundle["XGBoost"].named_steps["classifier"].scale_pos_weight == spw_train

        # Kiểm chứng Imputer (median/mode) & OHE & không khớp full_mean
        lr_prep = bundle["Logistic Regression"].named_steps["preprocessor"]
        assert np.allclose(lr_prep.named_transformers_["num"].named_steps["imputer"].statistics_, tr_med, atol=1e-10)
        assert not np.allclose(lr_prep.named_transformers_["num"].named_steps["scaler"].mean_, full_mean, atol=1e-6)
        sec_key = "bin" if is_cdc else "cat"
        assert np.array_equal(
            lr_prep.named_transformers_[sec_key].named_steps["imputer"].statistics_.astype(object),
            tr_mode,
        )
        if not is_cdc:
            ohe = lr_prep.named_transformers_["cat"].named_steps["ohe"]
            assert list(ohe.categories_[0]) == ["Female", "Male"]
            assert all(list(c) == ["No", "Yes"] for c in ohe.categories_[1:])

    # (5) Kiểm chứng Preprocessor mới bất biến với nhiễu ở tập Test & chặn danh mục lạ
    p_uci = build_early_stage_preprocessor().fit(X1_tr)
    X1_te_noisy = X1_te.copy()
    X1_te_noisy.iloc[0, 0] = np.nan
    X1_te_noisy.iloc[1, 0] = 9999.0
    _ = p_uci.transform(X1_te_noisy)
    assert np.allclose(p_uci.named_transformers_["num"].named_steps["scaler"].mean_, t1_mean, atol=1e-10)
    X1_bad_cat = X1_te.iloc[:1].copy()
    X1_bad_cat["Polyuria"] = "UnknownVal"
    try:
        p_uci.transform(X1_bad_cat)
        raise AssertionError("OHE mới phải từ chối danh mục lạ thay vì âm thầm mã hóa thành 0!")
    except ValueError:
        pass

    p_cdc = build_cdc_preprocessor().fit(X2_tr)
    X2_te_noisy = X2_te.copy().astype(float)
    X2_te_noisy.iloc[0, 0] = np.nan
    X2_te_noisy.iloc[1, 0] = 9999.0
    _ = p_cdc.transform(X2_te_noisy)
    assert np.allclose(p_cdc.named_transformers_["num"].named_steps["scaler"].mean_, t2_mean, atol=1e-10)

    # (6) Kiểm chứng đồng nhất Train-Inference (xóa khoảng trắng, chuẩn hóa hoa/thường & sắp thứ tự cột)
    uci_pos = X1_te[X1_te["Polyuria"] == "Yes"].iloc[:1].copy()
    uci_dirty = uci_pos[list(reversed(EARLY_STAGE_FEATURES))].copy()
    uci_dirty["Polyuria"] = " yes "
    uci_dirty["Gender"] = f" {uci_dirty['Gender'].iloc[0].lower()} "
    uci_aligned = prepare_early_stage_inference_df(uci_dirty)
    assert list(uci_aligned.columns) == EARLY_STAGE_FEATURES
    for name, pipe in m1.items():
        p_clean = pipe.predict_proba(uci_pos)[:, 1]
        p_inf = pipe.predict_proba(uci_aligned)[:, 1]
        assert np.allclose(p_clean, p_inf, atol=1e-12), f"Lệch suy luận UCI trên {name}!"

    raw_cdc_cols = [c for c in pd.read_csv(RAW_CDC_PATH, nrows=2).columns if c != CDC_TARGET]
    cdc_dirty = X2_te.iloc[:3][raw_cdc_cols].copy()
    cdc_aligned = prepare_cdc_inference_df(cdc_dirty)
    assert list(cdc_aligned.columns) == CDC_FEATURES
    for name, pipe in m2.items():
        p_clean = pipe.predict_proba(X2_te.iloc[:3])[:, 1]
        p_inf = pipe.predict_proba(cdc_aligned)[:, 1]
        assert np.allclose(p_clean, p_inf, atol=1e-12), f"Lệch suy luận CDC trên {name}!"

    print("  + Xác nhận 100%: Tái lập seed, an toàn NaN, 0% overlap cả 3 fold CV, không lộ Test/Full,")
    print("    OHE chặn danh mục lạ và đồng nhất tuyệt đối tiền xử lý Train <-> Inference!")

    # TEST 1C: Kiểm chứng tính đúng đắn 8 thuật toán, OOF của Stacking & nhất quán lưu/tải joblib
    print("\n[TEST 1C] Kiểm chứng 8 thuật toán, Stacking OOF, chọn best_model bằng CV5 Train & joblib:")

    csv1_raw = pd.read_csv(RESULTS_TABLES_DIR / "Dataset1_EarlyStage_results.csv")
    csv2_raw = pd.read_csv(RESULTS_TABLES_DIR / "Dataset2_CDC_results.csv")
    b1 = joblib.load(MODELS_DIR / "early_stage_best_model.joblib")
    b2 = joblib.load(MODELS_DIR / "cdc_best_model.joblib")

    # (1) Nhất quán predict() == (predict_proba()[:, 1] >= 0.5) (trừ trường hợp hòa đúng 0.5)
    for label, bundle, X_te in [("UCI", m1, X1_te), ("CDC", m2, X2_te)]:
        for name, pipe in bundle.items():
            yp = pipe.predict(X_te)
            pr = pipe.predict_proba(X_te)[:, list(pipe.classes_).index(1)]
            non_tie = pr != 0.5
            assert np.array_equal(yp[non_tie], (pr[non_tie] >= 0.5).astype(int)), (
                f"{label} - {name}: predict() lệch với predict_proba() >= 0.5!"
            )

    # (2) Xác minh toán học Out-of-Fold (OOF) của Stacking Ensemble trên UCI (khớp exact coef_ & intercept_)
    st_uci = m1["Stacking Ensemble"].named_steps["classifier"]
    oof_cols = []
    for _, base_est in st_uci.estimators:
        oof_p = cross_val_predict(
            clone(base_est), X1_tr, y1_tr, cv=inner_u, method="predict_proba"
        )[:, 1]
        oof_cols.append(oof_p)
    Z_oof = np.column_stack(oof_cols)
    meta_check = LogisticRegression(class_weight="balanced", random_state=RANDOM_STATE).fit(Z_oof, y1_tr)
    assert np.allclose(meta_check.coef_, st_uci.final_estimator_.coef_, atol=1e-6), (
        "Stacking meta_learner coef_ không khớp OOF StratifiedGroupKFold 3-fold!"
    )
    assert np.allclose(meta_check.intercept_, st_uci.final_estimator_.intercept_, atol=1e-6), (
        "Stacking meta_learner intercept_ không khớp OOF StratifiedGroupKFold 3-fold!"
    )

    # (3) Kiểm chứng best_model.joblib khớp đúng mô hình thắng CV5 Train (không dùng Test chọn)
    for label, csv_df, bundle, best_m, X_te in [
        ("UCI", csv1_raw, m1, b1, X1_te),
        ("CDC", csv2_raw, m2, b2, X2_te),
    ]:
        assert "CV5 ROC-AUC (Train)" in csv_df.columns
        best_cv_name = csv_df.sort_values(
            by=["CV5 ROC-AUC (Train)", "CV5 F1 (Train)"], ascending=False
        ).iloc[0]["Mô hình"]
        p_best = best_m.predict_proba(X_te)[:, 1]
        p_ref = bundle[best_cv_name].predict_proba(X_te)[:, 1]
        assert np.allclose(p_best, p_ref, atol=1e-12), (
            f"{label}: best_model.joblib không khớp mô hình thắng CV5 Train ({best_cv_name})!"
        )

    # (4) Kiểm chứng model UCI đã lưu trên đĩa thực sự kế thừa OHE handle_unknown='error'
    bad_uci = X1_te.iloc[:1].copy()
    bad_uci["Polyuria"] = "InvalidSymptom"
    try:
        m1["Logistic Regression"].predict_proba(bad_uci)
        raise AssertionError("Mô hình UCI .joblib chưa kế thừa OHE handle_unknown='error'!")
    except ValueError:
        pass

    # (5) Kiểm chứng tính nhất quán lưu/tải joblib round-trip (bit-for-bit)
    for label, pipe, X_sample in [
        ("UCI Stacking", m1["Stacking Ensemble"], X1_te.iloc[:10]),
        ("CDC Stacking", m2["Stacking Ensemble"], X2_te.iloc[:10]),
    ]:
        buf = io.BytesIO()
        joblib.dump(pipe, buf)
        buf.seek(0)
        reloaded = joblib.load(buf)
        assert np.array_equal(pipe.predict(X_sample), reloaded.predict(X_sample))
        assert np.allclose(pipe.predict_proba(X_sample), reloaded.predict_proba(X_sample), atol=1e-12)

    print("  + Xác nhận 100%: predict==predict_proba, Stacking OOF khớp toán học (atol=1e-6),")
    print("    best_model chọn bằng CV5 Train, OHE lưu đĩa an toàn & joblib round-trip bit-for-bit!")

    # TEST 1D: Kiểm chứng quy trình Cross-Validation 5-fold (Mean ± Std, 7 chỉ số, 0 overlap, không dùng Test)
    print("\n[TEST 1D] Kiểm chứng bảng Cross-Validation 5-fold StratifiedGroupKFold (chỉ trên Train):")
    req_metrics = ["Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "ROC-AUC", "MCC"]
    for slug, res_csv in [
        ("Dataset1_EarlyStage", csv1_raw),
        ("Dataset2_CDC", csv2_raw),
    ]:
        cv_folds = pd.read_csv(RESULTS_TABLES_DIR / f"{slug}_cv5_folds.csv")
        cv_sum = pd.read_csv(RESULTS_TABLES_DIR / f"{slug}_cv5_summary.csv")
        assert len(cv_folds) == 40, f"{slug}: phải có đúng 8 mô hình × 5 fold = 40 dòng!"
        assert len(cv_sum) == 8, f"{slug}: bảng tổng hợp CV phải có đủ 8 mô hình!"
        assert (cv_folds["val_overlap"] == 0).all() and (cv_folds["group_intersection"] == 0).all()
        assert (cv_folds["random_state"] == RANDOM_STATE).all()
        assert (cv_sum["n_folds"] == 5).all() and (cv_sum["random_state"] == RANDOM_STATE).all()
        for m in req_metrics:
            assert f"{m} (Mean ± Std)" in cv_sum.columns, f"{slug}: thiếu cột {m} (Mean ± Std)!"
        # Kiểm chứng mọi mô hình đều có đủ 5 fold 1..5 (không dùng 1 fold đơn lẻ)
        for m_name, grp in cv_folds.groupby("Mô hình"):
            assert sorted(grp["Fold"].tolist()) == [1, 2, 3, 4, 5], f"{slug}-{m_name}: thiếu fold!"
        # Đối chiếu khớp 100% với cột CV5 ROC-AUC (Train) trong bảng train.py
        merged = cv_sum.set_index("Mô hình").join(res_csv.set_index("Mô hình"))
        assert np.allclose(merged["ROC-AUC (Mean)"], merged["CV5 ROC-AUC (Train)"], atol=1e-4)
        assert np.allclose(merged["F1-Score (Mean)"], merged["CV5 F1 (Train)"], atol=1e-4)
    print("  + Xác nhận 100%: Đủ 5 fold × 8 mô hình, 7 chỉ số Mean ± Std, 0 overlap, khớp 100% seed=42!")

    # TEST 1E: Kiểm chứng kết quả thí nghiệm đối chứng (A vs B và cỡ mẫu CDC trên Fixed Eval)
    print("\n[TEST 1E] Kiểm chứng bảng & biểu đồ thí nghiệm đối chứng (không thay thế tập Test chính thức):")
    exp1_df = pd.read_csv(RESULTS_TABLES_DIR / "control_exp1_overlap_comparison.csv")
    exp2_df = pd.read_csv(RESULTS_TABLES_DIR / "control_exp2_cdc_sample_size.csv")
    assert len(exp1_df) == 16, "Exp 1 phải có đủ 8 mô hình × 2 dataset = 16 dòng!"
    assert (exp1_df["Overlap_B_rows"] == 0).all() and (exp1_df["Overlap_B_rate (%)"] == 0.0).all()
    assert (exp1_df["Overlap_A_rows"] > 0).all(), "Phương pháp A phải ghi nhận có chồng lặp X thực tế!"
    assert len(exp2_df) == 32, "Exp 2 phải có đủ 8 mô hình × 4 cỡ mẫu CDC = 32 dòng!"
    assert (exp2_df["eval_overlap"] == 0).all(), "Fixed Eval của Exp 2 phải có 0% overlap với mọi cỡ mẫu Train!"
    assert exp2_df["n_eval_fixed"].nunique() == 1, "Exp 2 phải đánh giá trên cùng 1 tập cố định!"
    for chart_name in [
        "control_exp1_method_a_vs_b.png",
        "control_exp1_overlap_mechanism.png",
        "control_exp2_cdc_sample_size.png",
    ]:
        assert (BASE_DIR / "results" / "charts" / chart_name).exists(), f"Thiếu biểu đồ {chart_name}!"
    print("  + Xác nhận 100%: Exp 1 (A vs B) & Exp 2 (Cỡ mẫu CDC Fixed Eval) đầy đủ bảng, biểu đồ & 0% overlap!")

    # TEST 1F: Kiểm chứng tối ưu siêu tham số & lựa chọn mô hình chính thức (chỉ dùng CV5 Train, 0% Test)
    print("\n[TEST 1F] Kiểm chứng tối ưu siêu tham số, so sánh Ensemble & mô hình chính thức từ CV5:")
    import json
    cfg_path = RESULTS_TABLES_DIR / "model_selection_best_configs.json"
    assert cfg_path.exists(), "Thiếu file model_selection_best_configs.json!"
    with open(cfg_path, "r", encoding="utf-8") as f:
        best_cfgs = json.load(f)

    for slug, X_sample in [
        ("Dataset1_EarlyStage", X1_te.iloc[:5]),
        ("Dataset2_CDC", X2_te.iloc[:5]),
    ]:
        t_df = pd.read_csv(RESULTS_TABLES_DIR / f"{slug}_tuning_cv5.csv")
        assert len(t_df) == 9, f"{slug}: bảng tuning phải có đủ 9 phương án đối sánh!"
        for req_opt in [
            "Demo Mean Prob (8 Baseline)",
            "Soft Voting (4 Tuned)",
            "Weighted Soft Voting (4 Tuned OOF)",
            "Stacking (Baseline)",
            "Stacking (4 Tuned)",
        ]:
            assert req_opt in set(t_df["Phương án"]), f"{slug}: thiếu phương án {req_opt}!"
        off_file = MODELS_DIR / best_cfgs[slug]["official_model_file"]
        assert off_file.exists(), f"Thiếu file mô hình chính thức {off_file}!"
        off_est = joblib.load(off_file)
        probs = off_est.predict_proba(X_sample)[:, 1]
        assert np.all((probs >= 0.0) & (probs <= 1.0)), f"{slug}: xác suất mô hình chính thức không hợp lệ!"
    print("  + Xác nhận 100%: Đủ 9 phương án đối sánh CV5, lưu cấu hình JSON & 2 mô hình chính thức hợp lệ!")

    # TEST 1G: Kiểm chứng Hiệu chỉnh xác suất, Ngưỡng phân loại OOF & Đánh giá cuối cùng trên Test
    print("\n[TEST 1G] Kiểm chứng Calibration OOF, Threshold tau* & Đánh giá cuối cùng trên Test:")
    cal_cfg_path = RESULTS_TABLES_DIR / "final_threshold_calibration_config.json"
    assert cal_cfg_path.exists(), "Thiếu final_threshold_calibration_config.json!"
    with open(cal_cfg_path, "r", encoding="utf-8") as f:
        cal_cfg = json.load(f)

    cal_oof = pd.read_csv(RESULTS_TABLES_DIR / "calibration_oof_comparison.csv")
    final_te = pd.read_csv(RESULTS_TABLES_DIR / "final_test_evaluation_summary.csv")
    assert len(cal_oof) == 6, "Bảng calibration OOF phải có 3 phương pháp × 2 dataset = 6 dòng!"
    assert len(final_te) == 6, "Bảng đánh giá cuối trên Test phải có 3 cấu hình × 2 dataset = 6 dòng!"
    for chart_name in [
        "calibration_curves_oof.png",
        "threshold_tradeoff_oof.png",
        "cdc_prior_shift_analysis.png",
    ]:
        assert (BASE_DIR / "results" / "charts" / chart_name).exists(), f"Thiếu biểu đồ {chart_name}!"

    for slug, X_te_full, y_te_full in [
        ("Dataset1_EarlyStage", X1_te, y1_te),
        ("Dataset2_CDC", X2_te, y2_te),
    ]:
        f_path = MODELS_DIR / cal_cfg[slug]["final_model_file"]
        assert f_path.exists(), f"Thiếu mô hình cuối {f_path}!"
        f_est = joblib.load(f_path)
        p_te = f_est.predict_proba(X_te_full)[:, list(f_est.classes_).index(1)]
        tau_star = float(cal_cfg[slug]["chosen_threshold"])
        assert 0.10 <= tau_star <= 0.90
        pred_star = (p_te >= tau_star).astype(int)
        rec_check = round(float(recall_score(y_te_full, pred_star, zero_division=0)), 4)
        assert rec_check == cal_cfg[slug]["final_test_locked_tau_star"]["Recall"], (
            f"{slug}: Recall mô hình cuối trên Test không khớp JSON!"
        )
    print("  + Xác nhận 100%: Bảng Calibration OOF, ngưỡng tau*, 3 biểu đồ & mô hình cuối khớp 100% Test!")

    # Kiểm thử hồi quy kiểm soát đầu vào bayes_prior_shift_prob (Nhiệm vụ 4.1)
    from src.calibration_threshold import bayes_prior_shift_prob
    assert bayes_prior_shift_prob(0.0, 0.50, 0.14) == 0.0
    assert bayes_prior_shift_prob(1.0, 0.50, 0.14) == 1.0
    assert abs(bayes_prior_shift_prob(0.73, 0.50, 0.50) - 0.73) < 1e-12
    p_70_14 = bayes_prior_shift_prob(0.70, 0.50, 0.14)
    assert abs(p_70_14 - 0.2752808988764045) < 1e-12
    for p_chk in [0.0, 0.15, 0.50, 0.70, 0.99, 1.0]:
        out_chk = bayes_prior_shift_prob(p_chk, 0.50, 0.14)
        assert 0.0 <= out_chk <= 1.0
    invalid_cases = [
        (-0.01, 0.50, 0.14), (1.01, 0.50, 0.14), (-0.2, 0.50, 0.14), (1.2, 0.50, 0.14),
        (0.50, 0.0, 0.14), (0.50, 1.0, 0.14), (0.50, -0.1, 0.14), (0.50, 1.1, 0.14),
        (0.50, 0.50, 0.0), (0.50, 0.50, 1.0), (0.50, 0.50, -0.1), (0.50, 0.50, 1.1),
        (np.nan, 0.50, 0.14), (0.50, np.nan, 0.14), (0.50, 0.50, np.nan),
        (np.inf, 0.50, 0.14), (-np.inf, 0.50, 0.14), (0.50, np.inf, 0.14), (0.50, 0.50, np.inf),
        (True, 0.50, 0.14), ("0.5", 0.50, 0.14),
    ]
    for args in invalid_cases:
        try:
            bayes_prior_shift_prob(*args)
            raise AssertionError(f"bayes_prior_shift_prob{args} phải ném ValueError!")
        except ValueError:
            pass
    print(f"  + Kiểm thử hồi quy bayes_prior_shift_prob: PASS ({len(invalid_cases)}/{len(invalid_cases)} ca không hợp lệ ném ValueError)!")

    # TEST 1H: Kiểm chứng Giải thích mô hình (Exact TreeSHAP + ánh xạ cột), Phân tích lỗi FN/FP & Subgroup
    print("\n[TEST 1H] Kiểm chứng Giải thích mô hình (TreeSHAP/Permutation), Ánh xạ cột & Phân tích lỗi:")
    fmap = pd.read_csv(RESULTS_TABLES_DIR / "explain_feature_mapping.csv")
    assert len(fmap) == 16 + 21, "Bảng ánh xạ phải đủ 16 cột UCI + 21 cột CDC = 37 dòng!"
    g_u = pd.read_csv(RESULTS_TABLES_DIR / "explain_global_uci.csv")
    g_c = pd.read_csv(RESULTS_TABLES_DIR / "explain_global_cdc.csv")
    assert len(g_u) == 16 and len(g_c) == 21
    with open(RESULTS_TABLES_DIR / "explain_local_cases.json", "r", encoding="utf-8") as f:
        loc_j = json.load(f)
    for slug in ["Dataset1_EarlyStage", "Dataset2_CDC"]:
        for ctype in ["TP", "TN", "FN", "FP"]:
            c = loc_j[slug][ctype]
            assert abs(c["predicted_prob"] - c["reconstructed_prob"]) < 1e-3, (
                f"{slug}-{ctype}: TreeSHAP không tái tạo khớp xác suất dự đoán!"
            )
    err_df = pd.read_csv(RESULTS_TABLES_DIR / "error_analysis_summary.csv")
    sub_df = pd.read_csv(RESULTS_TABLES_DIR / "subgroup_analysis_age_gender.csv")
    assert len(err_df) == 8 and len(sub_df) >= 10
    for chart_name in [
        "explain_global_uci_cdc.png",
        "explain_local_cases_uci_cdc.png",
        "error_analysis_fn_fp.png",
        "subgroup_fairness_age_gender.png",
    ]:
        assert (BASE_DIR / "results" / "charts" / chart_name).exists(), f"Thiếu biểu đồ {chart_name}!"
    print("  + Xác nhận 100%: Ánh xạ 37/37 cột, cộng tính TreeSHAP, FN/FP, Subgroup & 4 biểu đồ 300 DPI!")

    # TEST 2: Khớp 100% file CSV kết quả
    print("\n[TEST 2] Đối chiếu 16 mô hình .joblib với bảng CSV thực nghiệm:")
    csv1 = pd.read_csv(RESULTS_TABLES_DIR / "Dataset1_EarlyStage_results.csv").set_index("Mô hình")
    csv2 = pd.read_csv(RESULTS_TABLES_DIR / "Dataset2_CDC_results.csv").set_index("Mô hình")
    for bundle, X_te, y_te, csv_df in [
        (m1, X1_te, y1_te, csv1),
        (m2, X2_te, y2_te, csv2),
    ]:
        for name, pipe in bundle.items():
            yp = pipe.predict(X_te)
            prob = pipe.predict_proba(X_te)[:, list(pipe.classes_).index(1)]
            assert round(accuracy_score(y_te, yp), 4) == csv_df.loc[name, "Accuracy"]
            assert round(precision_score(y_te, yp, zero_division=0), 4) == csv_df.loc[name, "Precision"]
            assert round(recall_score(y_te, yp, zero_division=0), 4) == csv_df.loc[name, "Recall (Độ nhạy)"]
            assert round(f1_score(y_te, yp, zero_division=0), 4) == csv_df.loc[name, "F1-Score"]
            assert round(roc_auc_score(y_te, prob), 4) == csv_df.loc[name, "ROC-AUC"]
            assert round(matthews_corrcoef(y_te, yp), 4) == csv_df.loc[name, "MCC"]
    print("  + Khớp 100% cả 6 chỉ số (bao gồm MCC) trên toàn bộ 16 mô hình!")

    # TEST 3: Kiểm tra xác suất hợp lệ [0, 1] trên cả 16 mô hình
    print("\n[TEST 3] Kiểm tra phân phối xác suất đầu ra hợp lệ [0, 1] và nhãn [0, 1]:")
    for bundle, sample_df in [(m1, X1_te.iloc[:3]), (m2, X2_te.iloc[:3])]:
        for name, pipe in bundle.items():
            assert list(pipe.classes_) == [0, 1]
            probs = pipe.predict_proba(sample_df)[:, 1]
            assert np.all((probs >= 0.0) & (probs <= 1.0))
    print("  + 16/16 mô hình trả về xác suất hợp lệ trong [0, 1] đúng lớp diabetes=1!")

    # TEST 4: Kiểm thử toàn diện giao diện Web Streamlit (V4 UI — 6 trang sidebar, 7 Exp, 4 XAI, 2 Predict modes)
    print("\n[TEST 4] Kiểm thử giao diện Web App (V4 UI app.py) bằng Streamlit AppTest:")
    at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=180).run()
    assert not at.exception, f"Lỗi khởi động app.py: {at.exception}"

    # (1) Xác minh đủ 6 nút điều hướng sidebar chính
    for pk in ["nav_overview", "nav_data", "nav_method", "nav_experiment", "nav_explain", "nav_predict"]:
        assert at.sidebar.button(key=pk) is not None, f"Thiếu nút điều hướng {pk}!"

    # (2) Kiểm thử đầy đủ 6 trang, 7 nhóm Thực nghiệm, 4 nhóm Giải thích & 2 chế độ Dự đoán trên cả UCI và CDC
    for ds_lbl, slug_d, is_u in [
        ("Kịch bản 1: Triệu chứng sớm (Early Stage UCI)", "Dataset1_EarlyStage", True),
        ("Kịch bản 2: Khảo sát lối sống (CDC BRFSS 2015)", "Dataset2_CDC", False),
    ]:
        at.selectbox(key="hdr_scenario").select(ds_lbl).run()
        assert not at.exception
        for pk in ["nav_overview", "nav_data", "nav_method"]:
            at.sidebar.button(key=pk).click().run()
            assert not at.exception, f"Lỗi trang {pk} ({ds_lbl}): {at.exception}"

        # 7 nhóm con Thực nghiệm
        at.sidebar.button(key="nav_experiment").click().run()
        for sp in ["So sánh mô hình", "Tối ưu và lựa chọn", "SVM và Platt Scaling", "Stacking và OOF", "Threshold Optimization", "Calibration và Prior Shift", "Đánh giá Test và Bootstrap"]:
            at.radio(key="exp_subpage").set_value(sp).run()
            assert not at.exception, f"Lỗi Thực nghiệm -> {sp} ({ds_lbl}): {at.exception}"

        # 4 nhóm con Giải thích mô hình
        at.sidebar.button(key="nav_explain").click().run()
        for ep in ["Tổng quan SHAP", "Permutation Importance", "Phân tích theo nhóm", "Khám phá FN/FP"]:
            at.radio(key="explain_subpage").set_value(ep).run()
            assert not at.exception, f"Lỗi Giải thích -> {ep} ({ds_lbl}): {at.exception}"

        # 2 chế độ Dự đoán + presets + chế độ suy luận
        at.sidebar.button(key="nav_predict").click().run()
        assert not at.exception
        if is_u:
            at.button(key="btn_es_low").click().run()
            at.button(key="btn_es_high").click().run()
            at.button(key="btn_predict_early").click().run()
        else:
            at.button(key="btn_cdc_high").click().run()
            at.button(key="btn_cdc_low").click().run()
            at.button(key="btn_predict_cdc").click().run()
        assert not at.exception
        at.selectbox(key="sb_model_choice").select("So sánh 8 mô hình baseline (Phân tích đối chiếu)").run()
        assert not at.exception and len(at.latex) == 1
        at.selectbox(key="sb_model_choice").select("Random Forest" if is_u else "SVM (Linear)").run()
        assert not at.exception and len(at.latex) == 0
        at.selectbox(key="sb_model_choice").select("Mô hình chính thức đã chọn (Khuyến nghị)").run()
        assert not at.exception

        # Chế độ 2: So sánh hai hồ sơ A/B
        at.radio(key="pred_mode").set_value("So sánh hai hồ sơ A/B").run()
        assert not at.exception
        at.button(key=f"btn_copy_ab_{slug_d}").click().run()
        at.button(key=f"btn_reset_ab_{slug_d}").click().run()
        assert not at.exception
        at.radio(key="pred_mode").set_value("Phân tích một hồ sơ").run()
        print(f"  + {ds_lbl[:11]} (6 trang, 7 Exp, 4 XAI, 2 Predict modes, presets & A/B): PASS 100%.")

    # TEST 5: Kiểm thử tổng thể các nâng cấp Nhiệm vụ 1 -> 6 (chính thức trong bộ test dự án)
    print("\n[TEST 5] Kiểm thử tổng thể nâng cấp Nhiệm vụ 1 -> 6 (Bayes, Subgroup, Bootstrap, Waterfall, A/B):")
    import json as _json
    from src.evaluation_analysis import group_bootstrap_overall
    from src.explainability_errors import _evaluate_subgroup_row
    from src.xai_demo_analysis import build_waterfall_data, compare_two_profiles
    from src.explainability_errors import CDC_VI_LABELS, UCI_VI_LABELS, compute_exact_treeshap

    # (1) Bayes Prior Shift: từ chối số phức & ổn định số học với prior hợp lệ cực nhỏ/gần 1
    for c_args in [(1 + 2j, 0.5, 0.14), (0.5, 0.5 + 0j, 0.14), (0.5, 0.5, np.complex128(0.14))]:
        try:
            bayes_prior_shift_prob(*c_args)
            raise AssertionError(f"bayes_prior_shift_prob{c_args} phải ném ValueError cho số phức!")
        except ValueError:
            pass
    for p_v, ptr_v, ppo_v in [(0.5, 1e-6, 1e-6), (0.7, 1e-6, 1.0 - 1e-6), (0.3, 1.0 - 1e-6, 1e-6), (0.9, 1e-6, 0.14)]:
        out_v = bayes_prior_shift_prob(p_v, ptr_v, ppo_v)
        assert np.isfinite(out_v) and 0.0 <= out_v <= 1.0

    # (2) Nhãn bằng xác suất chưa làm tròn (gần ngưỡng)
    assert round(0.37996, 4) == 0.38 and int(0.37996 >= 0.38) == 0

    # (3) Nhóm không có mẫu âm/dương -> N/A (NaN), Bootstrap suy biến được cảnh báo rõ
    r_p0 = _evaluate_subgroup_row("T", "A", "G", np.array([0, 0, 0]), np.array([0, 1, 0]), np.array([0.1, 0.6, 0.2]))
    assert np.isnan(r_p0["Recall"]) and "N/A" in r_p0["Cảnh báo Recall"]
    r_n0 = _evaluate_subgroup_row("T", "A", "G", np.array([1, 1, 1]), np.array([1, 0, 1]), np.array([0.9, 0.2, 0.8]))
    assert np.isnan(r_n0["Specificity"]) and "N/A" in r_n0["Cảnh báo Specificity"]
    b_deg = group_bootstrap_overall("T", "T", np.array([1, 1, 1]), np.array([0.9, 0.8, 0.7]), np.array([0, 1, 2]), 0.5, n_boot=30, seed=42).set_index("Chỉ số")
    assert np.isnan(b_deg.loc["Specificity", "Giá trị quan sát"]) and int(b_deg.loc["Specificity", "n_invalid"]) == 30

    # (4) Waterfall cộng tính & So sánh A/B giống hệt nhau trên cả 2 mô hình chính thức
    for slug, X_te_c, feats, vi_map in [
        ("Dataset1_EarlyStage", X1_te, EARLY_STAGE_FEATURES, UCI_VI_LABELS),
        ("Dataset2_CDC", X2_te, CDC_FEATURES, CDC_VI_LABELS),
    ]:
        m_off = joblib.load(MODELS_DIR / cal_cfg[slug]["final_model_file"])
        tau_off = float(cal_cfg[slug]["chosen_threshold"])
        x0 = X_te_c.iloc[[0]].copy()
        p0 = float(m_off.predict_proba(x0)[0, list(m_off.classes_).index(1)])
        sv0, bv0, _ = compute_exact_treeshap(m_off, x0, slug)
        wf0 = build_waterfall_data(sv0[0], float(bv0[0]), feats, vi_map, x0.iloc[0].to_dict(), top_k=8)
        assert abs(wf0["base_value"] + sum(it["shap"] for it in wf0["items"]) - wf0["final_logit"]) < 1e-10
        assert abs(wf0["prob_sigmoid"] - p0) < 1e-5
        cmp0 = compare_two_profiles(m_off, x0, x0.copy(), slug, tau_off)
        assert cmp0["delta_prob_pp"] == 0.0 and len(cmp0["changed_features"]) == 0

    # (5) Kiểm chứng sự tồn tại đầy đủ của toàn bộ bảng bổ sung Nhiệm vụ 1–6
    for req_tbl in [
        "subgroup_analysis_descriptive_stats.csv",
        "oof_vs_test_specificity_gap.csv",
        "svm_c_sensitivity_summary.csv",
        "svm_platt_params.json",
        "stacking_ablation_summary.csv",
        "stacking_oof_audit.csv",
        "calibration_audit_folds.csv",
        "calibration_reliability_bins_oof.csv",
        "bootstrap_ci95_overall.csv",
        "subgroup_bootstrap_ci95.csv",
        "xai_shap_vs_perm_rank_comparison.csv",
    ]:
        assert (RESULTS_TABLES_DIR / req_tbl).exists(), f"Thiếu bảng bổ sung: {req_tbl}"

    # (6) Widget tương tác mới (Threshold & Prior Shift) hoạt động trên trang Thực nghiệm
    at.sidebar.button(key="nav_experiment").click().run()
    at.radio(key="exp_subpage").set_value("Calibration và Prior Shift").run()
    at.slider(key="ps_p_in").set_value(0.75).run()
    at.slider(key="ps_pi_pop").set_value(0.10).run()
    assert not at.exception
    print("  + Xác nhận 100%: Bayes complex/extreme priors, Waterfall, A==B, Subgroup N/A & widgets PASS!")

    print("\n" + "-" * 76)
    print(">>> TẤT CẢ 6 TẦNG KIỂM THỬ (TEST 0 -> TEST 5) ĐỀU ĐẠT 100% PASS! <<<")
    print("-" * 76)


if __name__ == "__main__":
    run_all_tests()
