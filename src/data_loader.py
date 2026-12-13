"""
Phần 2: Kiểm toán chất lượng dữ liệu & chia tập Train/Test 0% overlap (KHÔNG xóa dòng trùng).
Giữ nguyên 100% bản ghi gốc vì không có ID bệnh nhân, dùng StratifiedGroupKFold theo vector X
để mọi hồ sơ giống nhau đi chung 1 phía -> 0% chồng lặp đầu vào giữa Train và Test.
Chạy trực tiếp: python -m src.data_loader
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from src.config import (
    CDC_BIN_COLS,
    CDC_FEATURES,
    CDC_NUM_COLS,
    CDC_TARGET,
    CDC_TARGET_SAMPLE_SIZE,
    CLEAN_CDC_PATH,
    CLEAN_EARLY_STAGE_PATH,
    DATA_CLEAN_DIR,
    EARLY_STAGE_CAT_COLS,
    EARLY_STAGE_FEATURES,
    EARLY_STAGE_TARGET,
    MISSING_MARKERS,
    RANDOM_STATE,
    RAW_CDC_PATH,
    RAW_EARLY_STAGE_PATH,
    RESULTS_TABLES_DIR,
)


def count_feature_overlap(X_train: pd.DataFrame, X_test: pd.DataFrame) -> int:
    """Đếm số dòng trong X_test có vector đặc trưng X trùng hệt với X_train."""
    train_set = set(X_train.itertuples(index=False, name=None))
    return sum(1 for row in X_test.itertuples(index=False, name=None) if row in train_set)


def build_feature_group_ids(df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """
    Gán mã nhóm số nguyên không NaN theo toàn bộ vector đặc trưng X.
    Dùng dropna=False để các bản ghi có giá trị thiếu không bị chuyển thành NaN/-1
    và không bị gộp nhầm các hồ sơ khác nhau vào cùng một nhóm.
    """
    group_ids = (
        df.groupby(feature_cols, sort=False, dropna=False)
        .ngroup()
        .to_numpy(dtype=np.int64)
    )
    assert not pd.isna(group_ids).any(), "Lỗi tạo nhóm: group_ids chứa NaN!"
    assert int(group_ids.min()) >= 0, "Lỗi tạo nhóm: group_ids chứa giá trị âm!"
    return group_ids


def build_inner_group_cv_splits(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_groups: np.ndarray,
    n_splits: int = 3,
    random_state: int = RANDOM_STATE,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Tạo danh sách fold StratifiedGroupKFold nội bộ trên tập Train
    kèm kiểm chứng tuyệt đối 0% chồng lặp nhóm và 0% chồng lặp X giữa fold train/val.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(sgkf.split(X_train, y_train, groups=train_groups))
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        shared_groups = set(train_groups[tr_idx]) & set(train_groups[va_idx])
        assert len(shared_groups) == 0, f"Fold {fold_idx} bị chia tách nhóm X!"
        ov = count_feature_overlap(X_train.iloc[tr_idx], X_train.iloc[va_idx])
        assert ov == 0, f"Fold {fold_idx} có {ov} dòng chồng lặp X!"
    return splits


def validate_early_stage_domain(df: pd.DataFrame) -> dict:
    """Kiểm tra giá trị thiếu, khoảng trắng thừa, tính nguyên và miền giá trị của tập Early Stage UCI."""
    missing_cells = int(df.isna().sum().sum())
    cat_target_cols = EARLY_STAGE_CAT_COLS + [EARLY_STAGE_TARGET]
    whitespace_cells = sum(
        int((df[c].dropna().astype(str) != df[c].dropna().astype(str).str.strip()).sum())
        for c in cat_target_cols
    )
    age_num = pd.to_numeric(df["Age"], errors="coerce")
    non_integer_age = int((age_num.dropna() % 1 != 0).sum())

    invalid_mask = age_num.isna() | ~age_num.between(16, 90) | (age_num % 1 != 0)
    invalid_mask |= ~df["Gender"].isin(["Male", "Female"])
    for col in EARLY_STAGE_CAT_COLS[1:]:
        invalid_mask |= ~df[col].isin(["Yes", "No"])
    invalid_mask |= ~df[EARLY_STAGE_TARGET].isin(["Positive", "Negative"])
    return {
        "missing_cells": missing_cells,
        "whitespace_cells": whitespace_cells,
        "non_integer_cells": non_integer_age,
        "invalid_rows": int(invalid_mask.sum()),
    }


def validate_cdc_domain(df: pd.DataFrame) -> dict:
    """Kiểm tra giá trị thiếu, kiểu lưu trữ, tính nguyên, miền giá trị và ngoại lai BMI của CDC BRFSS 2015."""
    missing_cells = int(df.isna().sum().sum())
    all_cols = CDC_FEATURES + [CDC_TARGET]
    float_stored_int_cols = sum(
        1 for c in all_cols if pd.api.types.is_float_dtype(df[c])
    )
    non_integer_cells = sum(
        int((pd.to_numeric(df[c], errors="coerce").dropna() % 1 != 0).sum())
        for c in all_cols
    )

    invalid_mask = ~df["BMI"].between(12, 98) | (df["BMI"] % 1 != 0)
    invalid_mask |= ~df["GenHlth"].between(1, 5) | (df["GenHlth"] % 1 != 0)
    invalid_mask |= ~df["MentHlth"].between(0, 30) | (df["MentHlth"] % 1 != 0)
    invalid_mask |= ~df["PhysHlth"].between(0, 30) | (df["PhysHlth"] % 1 != 0)
    invalid_mask |= ~df["Age"].between(1, 13) | (df["Age"] % 1 != 0)
    invalid_mask |= ~df["Education"].between(1, 6) | (df["Education"] % 1 != 0)
    invalid_mask |= ~df["Income"].between(1, 8) | (df["Income"] % 1 != 0)
    for col in CDC_BIN_COLS:
        invalid_mask |= ~df[col].isin([0, 1])
    invalid_mask |= ~df[CDC_TARGET].isin([0, 1])
    return {
        "missing_cells": missing_cells,
        "float_stored_int_cols": int(float_stored_int_cols),
        "non_integer_cells": int(non_integer_cells),
        "invalid_rows": int(invalid_mask.sum()),
        "bmi_lt_15_rows": int((df["BMI"] < 15).sum()),
        "bmi_gt_60_rows": int((df["BMI"] > 60).sum()),
        "bmi_gt_80_rows": int((df["BMI"] > 80).sum()),
    }


def compute_sampling_representativeness(
    df_full: pd.DataFrame, df_sub: pd.DataFrame, features: list[str]
) -> dict:
    """Đánh giá tính đại diện thống kê (SMD & KS-test) giữa dữ liệu đầy đủ và tập sau lấy mẫu."""
    smds = []
    ks_pvals = []
    for col in features:
        a = df_full[col].to_numpy(dtype=float)
        b = df_sub[col].to_numpy(dtype=float)
        pooled_sd = float(np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0))
        smd = abs(float(np.mean(a)) - float(np.mean(b))) / pooled_sd if pooled_sd > 0 else 0.0
        _, pval = ks_2samp(a, b)
        smds.append(smd)
        ks_pvals.append(float(pval))
    return {
        "sampling_max_smd": round(max(smds), 5),
        "sampling_min_ks_pvalue": round(min(ks_pvals), 4),
    }


def load_and_split_early_stage(
    path: Path = RAW_EARLY_STAGE_PATH,
    save_clean: bool = False,
    random_state: int = RANDOM_STATE,
):
    """
    GIỮ NGUYÊN 100% 520 bản ghi gốc (không xóa dòng trùng vì không có ID bệnh nhân).
    Chuẩn hóa khoảng trắng trên các cột chuỗi, xác thực miền dữ liệu, gom nhóm theo vector X
    và chia 80/20 bằng StratifiedGroupKFold(n_splits=5) -> 0% chồng lặp X giữa Train và Test.
    """
    df = pd.read_csv(path, na_values=MISSING_MARKERS, keep_default_na=True)
    for col in EARLY_STAGE_CAT_COLS + [EARLY_STAGE_TARGET]:
        df[col] = df[col].astype("string").str.strip()
    domain_report = validate_early_stage_domain(df)

    raw_rows = len(df)
    exact_dups = int(df.duplicated().sum())
    feature_dups = int(df.duplicated(subset=EARLY_STAGE_FEATURES).sum())
    group_ids = build_feature_group_ids(df, EARLY_STAGE_FEATURES)
    grp_summary = df.groupby(group_ids)[EARLY_STAGE_TARGET].agg(["count", "nunique"])
    unique_x_groups = int(len(grp_summary))
    conflict_mask = grp_summary["nunique"] > 1
    conflict_groups = int(conflict_mask.sum())
    conflict_rows = int(grp_summary.loc[conflict_mask, "count"].sum())

    if save_clean:
        DATA_CLEAN_DIR.mkdir(parents=True, exist_ok=True)
        df_out = df.copy()
        df_out["feature_group_id"] = group_ids
        df_out.to_csv(CLEAN_EARLY_STAGE_PATH, index=False)

    X = df[EARLY_STAGE_FEATURES].copy()
    y = df[EARLY_STAGE_TARGET].map({"Positive": 1, "Negative": 0}).astype(int)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(sgkf.split(X, y, groups=group_ids))

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    train_groups = group_ids[train_idx]
    test_groups = group_ids[test_idx]

    overlap = count_feature_overlap(X_train, X_test)
    assert overlap == 0, f"Lỗi rò rỉ trùng lặp Early Stage: {overlap} dòng!"
    assert len(set(train_groups) & set(test_groups)) == 0, "Lỗi chia tách group_id Early Stage!"
    assert list(X_train.columns) == EARLY_STAGE_FEATURES and list(X_test.columns) == EARLY_STAGE_FEATURES

    stats = {
        "dataset": "Early Stage UCI (Giữ 100% dữ liệu gốc + Group Split)",
        "raw_rows": raw_rows,
        "exact_duplicates_detected": exact_dups,
        "feature_duplicates_detected": feature_dups,
        "unique_x_groups": unique_x_groups,
        "conflict_feature_groups": conflict_groups,
        "conflict_rows": conflict_rows,
        "raw_pos_rate": round(float(y.mean()), 6),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_pos": int((y_train == 1).sum()),
        "train_neg": int((y_train == 0).sum()),
        "test_pos": int((y_test == 1).sum()),
        "test_neg": int((y_test == 0).sum()),
        "train_pos_rate": round(float(y_train.mean()), 6),
        "test_pos_rate": round(float(y_test.mean()), 6),
        "train_test_overlap": overlap,
        **domain_report,
    }
    return X_train, X_test, y_train, y_test, train_groups, df, stats


def load_and_split_cdc_survey(
    path: Path = RAW_CDC_PATH,
    target_size: int | None = CDC_TARGET_SAMPLE_SIZE,
    save_clean: bool = False,
    random_state: int = RANDOM_STATE,
):
    """
    GIỮ NGUYÊN 100% 70.692 bản ghi gốc (không xóa dòng trùng vì không có ID người khảo sát).
    Chuẩn hóa kiểu số nguyên int64 cho 22 cột nguyên bị lưu dạng float64, gom nhóm theo vector X,
    sử dụng toàn bộ 70.692 bản ghi khi target_size=None (hoặc lấy mẫu phân tầng theo nhóm nếu có giới hạn),
    và chia 80/20 bằng StratifiedGroupKFold(n_splits=5) -> 0% chồng lặp X giữa Train và Test.
    """
    df = pd.read_csv(path, na_values=MISSING_MARKERS, keep_default_na=True)
    domain_report = validate_cdc_domain(df)

    # Chuẩn hóa kiểu int64 cho toàn bộ 22 cột số nguyên (sau khi xác nhận 0 ô thiếu & 0 phần thập phân)
    if domain_report["missing_cells"] == 0 and domain_report["non_integer_cells"] == 0:
        for col in CDC_FEATURES + [CDC_TARGET]:
            df[col] = df[col].astype("int64")
    else:
        df[CDC_TARGET] = df[CDC_TARGET].astype(int)

    raw_rows = len(df)
    exact_dups = int(df.duplicated().sum())
    feature_dups = int(df.duplicated(subset=CDC_FEATURES).sum())

    group_ids = build_feature_group_ids(df, CDC_FEATURES)
    grp_df = pd.DataFrame({"gid": group_ids, "y": df[CDC_TARGET].to_numpy()})
    g_stats = grp_df.groupby("gid")["y"].agg(["count", "min", "max"])
    conflict_mask = g_stats["min"].to_numpy() != g_stats["max"].to_numpy()
    unique_x_groups = int(len(g_stats))
    conflict_groups = int(conflict_mask.sum())
    conflict_rows = int(g_stats.loc[conflict_mask, "count"].sum())

    if target_size is not None and len(df) > target_size:
        grp_strata = np.where(
            conflict_mask, "conflict", g_stats["min"].to_numpy().astype(str)
        )
        frac = target_size / float(len(df))
        selected_gids, _ = train_test_split(
            g_stats.index.to_numpy(),
            train_size=frac,
            stratify=grp_strata,
            random_state=random_state,
        )
        df_sub = df.loc[np.isin(group_ids, selected_gids)].reset_index(drop=True)
        sub_groups = build_feature_group_ids(df_sub, CDC_FEATURES)
    else:
        df_sub = df.copy()
        sub_groups = group_ids

    sub_exact_dups = int(df_sub.duplicated().sum())
    sub_feature_dups = int(df_sub.duplicated(subset=CDC_FEATURES).sum())
    sub_grp_stats = (
        pd.DataFrame({"gid": sub_groups, "y": df_sub[CDC_TARGET].to_numpy()})
        .groupby("gid")["y"]
        .agg(["count", "min", "max"])
    )
    sub_conflict_mask = sub_grp_stats["min"].to_numpy() != sub_grp_stats["max"].to_numpy()
    if len(df_sub) == len(df):
        rep_metrics = {
            "sampling_max_smd": 0.0,
            "sampling_min_ks_pvalue": 1.0,
        }
    else:
        rep_metrics = compute_sampling_representativeness(df, df_sub, CDC_FEATURES)

    if save_clean:
        DATA_CLEAN_DIR.mkdir(parents=True, exist_ok=True)
        df_out = df_sub.copy()
        df_out["feature_group_id"] = sub_groups
        df_out.to_csv(CLEAN_CDC_PATH, index=False)

    X_sub = df_sub[CDC_FEATURES].copy()
    y_sub = df_sub[CDC_TARGET].astype(int).copy()

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(sgkf.split(X_sub, y_sub, groups=sub_groups))

    X_train = X_sub.iloc[train_idx].reset_index(drop=True)
    X_test = X_sub.iloc[test_idx].reset_index(drop=True)
    y_train = y_sub.iloc[train_idx].reset_index(drop=True)
    y_test = y_sub.iloc[test_idx].reset_index(drop=True)
    train_groups = sub_groups[train_idx]
    test_groups = sub_groups[test_idx]

    overlap = count_feature_overlap(X_train, X_test)
    assert overlap == 0, f"Lỗi rò rỉ trùng lặp CDC: {overlap} dòng!"
    assert len(set(train_groups) & set(test_groups)) == 0, "Lỗi chia tách group_id CDC!"
    assert list(X_train.columns) == CDC_FEATURES and list(X_test.columns) == CDC_FEATURES

    # Kiểm chứng bảo toàn nhóm xung đột nhãn (không nhóm xung đột nào bị xẻ đôi)
    tr_conflict_g = int(
        (pd.DataFrame({"gid": train_groups, "y": y_train.to_numpy()}).groupby("gid")["y"].nunique() > 1).sum()
    )
    te_conflict_g = int(
        (pd.DataFrame({"gid": test_groups, "y": y_test.to_numpy()}).groupby("gid")["y"].nunique() > 1).sum()
    )
    assert tr_conflict_g + te_conflict_g == int(sub_conflict_mask.sum()), (
        "Lỗi bảo toàn nhóm xung đột nhãn CDC giữa Train và Test!"
    )

    stats = {
        "dataset": "CDC BRFSS 2015 (Giữ 100% dữ liệu gốc + Group Split)",
        "raw_rows": raw_rows,
        "exact_duplicates_detected": exact_dups,
        "feature_duplicates_detected": feature_dups,
        "unique_x_groups": unique_x_groups,
        "conflict_feature_groups": conflict_groups,
        "conflict_rows": conflict_rows,
        "raw_pos_rate": round(float(df[CDC_TARGET].mean()), 6),
        "sampled_rows": len(df_sub),
        "sampled_unique_x_groups": int(len(sub_grp_stats)),
        "sampled_exact_duplicates": sub_exact_dups,
        "sampled_feature_duplicates": sub_feature_dups,
        "sampled_conflict_groups": int(sub_conflict_mask.sum()),
        "sampled_conflict_rows": int(sub_grp_stats.loc[sub_conflict_mask, "count"].sum()),
        "sampled_pos_rate": round(float(df_sub[CDC_TARGET].mean()), 6),
        "clean_float_stored_int_cols": sum(
            1 for c in CDC_FEATURES + [CDC_TARGET] if pd.api.types.is_float_dtype(df_sub[c])
        ),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_pos": int((y_train == 1).sum()),
        "train_neg": int((y_train == 0).sum()),
        "test_pos": int((y_test == 1).sum()),
        "test_neg": int((y_test == 0).sum()),
        "train_pos_rate": round(float(y_train.mean()), 6),
        "test_pos_rate": round(float(y_test.mean()), 6),
        "train_test_overlap": overlap,
        **domain_report,
        **rep_metrics,
    }
    return X_train, X_test, y_train, y_test, train_groups, df, stats


def export_data_audit_report(s1: dict, s2: dict) -> Path:
    """Xuất bảng kiểm toán dữ liệu trước và sau xử lý ra results/tables/data_audit_before_after.csv."""
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "Dataset": "Early Stage UCI",
            "Giai đoạn": "Trước xử lý (Raw CSV)",
            "Tổng số bản ghi": s1["raw_rows"],
            "Số đặc trưng": len(EARLY_STAGE_FEATURES),
            "Ô thiếu": s1["missing_cells"],
            "Dòng sai miền": s1["invalid_rows"],
            "Cột nguyên bị lưu float64": 0,
            "Trùng toàn bộ (X+y)": s1["exact_duplicates_detected"],
            "Trùng đặc trưng (X)": s1["feature_duplicates_detected"],
            "Nhóm X duy nhất": s1["unique_x_groups"],
            "Nhóm xung đột nhãn (số dòng)": f"{s1['conflict_feature_groups']} ({s1['conflict_rows']})",
            "Ngoại lai BMI>60": 0,
            "Tỷ lệ nhãn 1 (%)": round(s1["raw_pos_rate"] * 100, 2),
            "Chồng lặp X Train/Test": "Chưa chia",
        },
        {
            "Dataset": "Early Stage UCI",
            "Giai đoạn": "Sau xử lý (Clean + Group Split 80/20)",
            "Tổng số bản ghi": s1["train_rows"] + s1["test_rows"],
            "Số đặc trưng": len(EARLY_STAGE_FEATURES),
            "Ô thiếu": s1["missing_cells"],
            "Dòng sai miền": s1["invalid_rows"],
            "Cột nguyên bị lưu float64": 0,
            "Trùng toàn bộ (X+y)": s1["exact_duplicates_detected"],
            "Trùng đặc trưng (X)": s1["feature_duplicates_detected"],
            "Nhóm X duy nhất": s1["unique_x_groups"],
            "Nhóm xung đột nhãn (số dòng)": f"{s1['conflict_feature_groups']} ({s1['conflict_rows']})",
            "Ngoại lai BMI>60": 0,
            "Tỷ lệ nhãn 1 (%)": round(s1["test_pos_rate"] * 100, 2),
            "Chồng lặp X Train/Test": f"{s1['train_test_overlap']} (0,00%)",
        },
        {
            "Dataset": "CDC BRFSS 2015",
            "Giai đoạn": "Trước xử lý (Raw CSV)",
            "Tổng số bản ghi": s2["raw_rows"],
            "Số đặc trưng": len(CDC_FEATURES),
            "Ô thiếu": s2["missing_cells"],
            "Dòng sai miền": s2["invalid_rows"],
            "Cột nguyên bị lưu float64": s2["float_stored_int_cols"],
            "Trùng toàn bộ (X+y)": s2["exact_duplicates_detected"],
            "Trùng đặc trưng (X)": s2["feature_duplicates_detected"],
            "Nhóm X duy nhất": s2["unique_x_groups"],
            "Nhóm xung đột nhãn (số dòng)": f"{s2['conflict_feature_groups']} ({s2['conflict_rows']})",
            "Ngoại lai BMI>60": s2["bmi_gt_60_rows"],
            "Tỷ lệ nhãn 1 (%)": round(s2["raw_pos_rate"] * 100, 2),
            "Chồng lặp X Train/Test": "Chưa chia",
        },
        {
            "Dataset": "CDC BRFSS 2015",
            "Giai đoạn": (
                f"Sau xử lý (Int64 + Toàn bộ {s2['raw_rows']:,} mẫu + Group Split 80/20)"
                if s2["sampled_rows"] == s2["raw_rows"]
                else "Sau xử lý (Int64 + Group Sample + Group Split 80/20)"
            ),
            "Tổng số bản ghi": s2["sampled_rows"],
            "Số đặc trưng": len(CDC_FEATURES),
            "Ô thiếu": s2["missing_cells"],
            "Dòng sai miền": s2["invalid_rows"],
            "Cột nguyên bị lưu float64": s2["clean_float_stored_int_cols"],
            "Trùng toàn bộ (X+y)": s2["sampled_exact_duplicates"],
            "Trùng đặc trưng (X)": s2["sampled_feature_duplicates"],
            "Nhóm X duy nhất": s2["sampled_unique_x_groups"],
            "Nhóm xung đột nhãn (số dòng)": f"{s2['sampled_conflict_groups']} ({s2['sampled_conflict_rows']})",
            "Ngoại lai BMI>60": f"Giữ trung thực (gốc {s2['bmi_gt_60_rows']})",
            "Tỷ lệ nhãn 1 (%)": round(s2["sampled_pos_rate"] * 100, 2),
            "Chồng lặp X Train/Test": (
                f"{s2['train_test_overlap']} (0,00% | Dùng 100% {s2['raw_rows']:,} bản ghi gốc)"
                if s2["sampled_rows"] == s2["raw_rows"]
                else f"{s2['train_test_overlap']} (0,00% | Max SMD={s2['sampling_max_smd']:.5f}, Min KS p={s2['sampling_min_ks_pvalue']:.4f})"
            ),
        },
    ]
    out_path = RESULTS_TABLES_DIR / "data_audit_before_after.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path


if __name__ == "__main__":
    print("-" * 78)
    print("PHẦN 2: KIỂM TOÁN DỮ LIỆU & CHIA NHÓM 0% OVERLAP (KHÔNG XÓA DÒNG TRÙNG GỐC)")
    print("-" * 78)

    _, _, _, _, _, _, s1 = load_and_split_early_stage(save_clean=True)
    print("\n[1] Dataset 1 — Early Stage UCI (Giữ nguyên 100% 520 dòng gốc):")
    print(f"    - Số dòng gốc (giữ đủ) : {s1['raw_rows']:,} | Thiếu: {s1['missing_cells']} | Sai miền: {s1['invalid_rows']} | Khoảng trắng thừa: {s1['whitespace_cells']}")
    print(f"    - Trùng toàn bộ (X+y)  : {s1['exact_duplicates_detected']:,} | Trùng đặc trưng (X): {s1['feature_duplicates_detected']:,} | Nhóm X duy nhất: {s1['unique_x_groups']:,} | Nhóm xung đột nhãn: {s1['conflict_feature_groups']} ({s1['conflict_rows']} dòng)")
    print(f"    - Train / Test (80/20) : {s1['train_rows']:,} ({s1['train_neg']} Âm, {s1['train_pos']} Dương) / {s1['test_rows']:,} ({s1['test_neg']} Âm, {s1['test_pos']} Dương)")
    print(f"    - Trùng X Train vs Test: {s1['train_test_overlap']} (0,00% OVERLAP)")

    _, _, _, _, _, _, s2 = load_and_split_cdc_survey(save_clean=True)
    print("\n[2] Dataset 2 — CDC BRFSS 2015 (Giữ nguyên 100% 70.692 dòng gốc):")
    print(f"    - Số dòng gốc (giữ đủ) : {s2['raw_rows']:,} | Thiếu: {s2['missing_cells']} | Sai miền: {s2['invalid_rows']} | Cột float64->int64: {s2['float_stored_int_cols']} -> {s2['clean_float_stored_int_cols']}")
    print(f"    - Ngoại lai sinh lý BMI: BMI<15: {s2['bmi_lt_15_rows']} | BMI>60: {s2['bmi_gt_60_rows']} | BMI>80: {s2['bmi_gt_80_rows']} (giữ nguyên trung thực)")
    print(f"    - Trùng toàn bộ (X+y)  : {s2['exact_duplicates_detected']:,} | Trùng đặc trưng (X): {s2['feature_duplicates_detected']:,} | Nhóm X duy nhất: {s2['unique_x_groups']:,} | Nhóm xung đột nhãn: {s2['conflict_feature_groups']:,} ({s2['conflict_rows']:,} dòng)")
    if s2["sampled_rows"] == s2["raw_rows"]:
        print(f"    - Dữ liệu sử dụng     : Toàn bộ 100% ({s2['sampled_rows']:,} dòng | {s2['sampled_unique_x_groups']:,} nhóm X)")
    else:
        print(f"    - Lấy mẫu theo nhóm X  : {s2['sampled_rows']:,} ({s2['sampled_unique_x_groups']:,} nhóm X | Max SMD={s2['sampling_max_smd']:.5f} | Min KS p={s2['sampling_min_ks_pvalue']:.4f})")
    print(f"    - Train / Test (80/20) : {s2['train_rows']:,} ({s2['train_neg']:,} Không bệnh, {s2['train_pos']:,} Tiền TĐ/TĐ) / {s2['test_rows']:,} ({s2['test_neg']:,} Không bệnh, {s2['test_pos']:,} Tiền TĐ/TĐ)")
    print(f"    - Trùng X Train vs Test: {s2['train_test_overlap']} (0,00% OVERLAP)")

    audit_csv = export_data_audit_report(s1, s2)
    print(f"\n[V] Đã xuất bảng kiểm toán trước/sau xử lý: {audit_csv}")
    print("-" * 78)
