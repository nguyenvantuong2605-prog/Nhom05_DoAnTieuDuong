"""
Nhiệm vụ 5: Thí nghiệm đối chứng khoa học (KHÔNG thay thế tập Test chính thức).

Thí nghiệm 1 (Đối chứng trùng lặp X — Phương pháp A vs Phương pháp B):
- Chạy trên CÙNG tập Train (giữ nguyên tập Test chính thức độc lập), CÙNG 8 mô hình,
  CÙNG tiền xử lý, CÙNG siêu tham số và CÙNG tỷ lệ chia 5-fold (80/20 mỗi fold, seed=42):
  + Phương pháp A: StratifiedKFold 5-fold thông thường (cho phép trùng X giữa train/val).
  + Phương pháp B: StratifiedGroupKFold 5-fold theo nhóm X (0% trùng X giữa train/val).
- Đo số lượng & tỷ lệ bản ghi trùng X, so sánh Accuracy, Recall, F1-Score, ROC-AUC (Mean ± Std),
  và bóc tách hiệu năng của Phương pháp A trên 2 tập con Validation:
  (i) dòng có X trùng Train vs (ii) dòng có X KHÔNG trùng Train để tách biệt tác động leakage
  khỏi sai khác phân bố chia fold.

Thí nghiệm 2 (Ảnh hưởng số lượng mẫu CDC trên CÙNG tập đánh giá cố định bên trong X_train):
- Hoàn toàn bên trong X_train của CDC (0% tiếp xúc tập Test chính thức 14.140 mẫu),
  tách cố định 1 tập đánh giá nội bộ (~20% theo nhóm X, 0% overlap với mọi cỡ mẫu huấn luyện).
- Huấn luyện cả 8 mô hình với các cỡ mẫu Train tăng dần: ~10.000, ~24.000,
  ~35.000, và Toàn bộ pool Train nội bộ (~45.2k / 56.552 Train) rồi đánh giá trên CÙNG tập đánh giá cố định.

Chạy trực tiếp: python -m src.control_experiments
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from src.config import (
    CDC_FEATURES,
    CDC_TARGET,
    MISSING_MARKERS,
    RANDOM_STATE,
    RAW_CDC_PATH,
    RESULTS_CHARTS_DIR,
    RESULTS_TABLES_DIR,
)
from src.data_loader import (
    build_feature_group_ids,
    build_inner_group_cv_splits,
    count_feature_overlap,
    load_and_split_cdc_survey,
    load_and_split_early_stage,
)
from src.preprocessing import build_cdc_preprocessor, build_early_stage_preprocessor
from src.train import build_balanced_pipelines


def _overlap_mask(X_train_fold: pd.DataFrame, X_val_fold: pd.DataFrame) -> np.ndarray:
    """Trả về mảng boolean đánh dấu từng dòng trong X_val_fold có trùng vector X với X_train_fold."""
    train_set = set(X_train_fold.itertuples(index=False, name=None))
    return np.array(
        [row in train_set for row in X_val_fold.itertuples(index=False, name=None)],
        dtype=bool,
    )


def run_exp1_dataset(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_groups: np.ndarray,
    preprocessor,
    dataset_label: str,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict]:
    """Chạy đối chứng 5-fold Phương pháp A (StratifiedKFold) vs Phương pháp B (StratifiedGroupKFold)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits_a = list(skf.split(X_train, y_train))
    splits_b = build_inner_group_cv_splits(
        X_train, y_train, train_groups, n_splits=n_splits, random_state=random_state
    )

    # Thống kê mức độ chồng lặp X của Phương pháp A và B trên cả 5 fold
    ov_stats = {}
    for m_key, splits in [("A_StratifiedKFold", splits_a), ("B_StratifiedGroupKFold", splits_b)]:
        counts, rates, total_vals = [], [], []
        for tr_i, va_i in splits:
            ov = count_feature_overlap(X_train.iloc[tr_i], X_train.iloc[va_i])
            counts.append(ov)
            total_vals.append(len(va_i))
            rates.append(ov / float(len(va_i)))
        ov_stats[m_key] = {
            "total_overlap_rows": int(sum(counts)),
            "total_val_rows": int(sum(total_vals)),
            "mean_overlap_count": float(np.mean(counts)),
            "mean_overlap_rate": float(np.mean(rates)),
            "std_overlap_rate": float(np.std(rates, ddof=1)),
        }
    assert ov_stats["B_StratifiedGroupKFold"]["total_overlap_rows"] == 0

    # Đánh giá cả 8 mô hình dưới cả 2 phương pháp chia fold
    records = {m: {"A": [], "B": []} for m in [
        "Logistic Regression", "Decision Tree", "KNN", "Random Forest",
        "SVM (Linear)", "XGBoost", "LightGBM", "Stacking Ensemble",
    ]}
    # Lưu độ chính xác của Phương pháp A tách riêng trên dòng trùng X vs dòng KHÔNG trùng X
    a_subset_acc = {m: {"ov_correct": 0, "ov_total": 0, "non_ov_correct": 0, "non_ov_total": 0} for m in records}

    for method_code, splits in [("A", splits_a), ("B", splits_b)]:
        for tr_i, va_i in splits:
            X_f_tr, y_f_tr, g_f_tr = X_train.iloc[tr_i], y_train.iloc[tr_i], train_groups[tr_i]
            X_f_va, y_f_va = X_train.iloc[va_i], y_train.iloc[va_i]
            f_spw = round(int((y_f_tr == 0).sum()) / float(int((y_f_tr == 1).sum())), 4)

            if method_code == "A":
                inner_cv = list(
                    StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state).split(X_f_tr, y_f_tr)
                )
                ov_mask = _overlap_mask(X_f_tr, X_f_va)
            else:
                inner_cv = build_inner_group_cv_splits(
                    X_f_tr, y_f_tr, g_f_tr, n_splits=3, random_state=random_state
                )
                ov_mask = None

            pipes = build_balanced_pipelines(clone(preprocessor), f_spw, inner_cv)
            for m_name, pipe in pipes.items():
                pipe.fit(X_f_tr, y_f_tr)
                pos_idx = list(pipe.classes_).index(1)
                yp = pipe.predict(X_f_va)
                pr = pipe.predict_proba(X_f_va)[:, pos_idx]
                records[m_name][method_code].append({
                    "Accuracy": float(accuracy_score(y_f_va, yp)),
                    "Recall": float(recall_score(y_f_va, yp, zero_division=0)),
                    "F1-Score": float(f1_score(y_f_va, yp, zero_division=0)),
                    "ROC-AUC": float(roc_auc_score(y_f_va, pr)),
                })
                if method_code == "A" and ov_mask is not None:
                    y_arr = y_f_va.to_numpy()
                    if ov_mask.any():
                        a_subset_acc[m_name]["ov_correct"] += int((yp[ov_mask] == y_arr[ov_mask]).sum())
                        a_subset_acc[m_name]["ov_total"] += int(ov_mask.sum())
                    non_mask = ~ov_mask
                    if non_mask.any():
                        a_subset_acc[m_name]["non_ov_correct"] += int((yp[non_mask] == y_arr[non_mask]).sum())
                        a_subset_acc[m_name]["non_ov_total"] += int(non_mask.sum())

    rows = []
    ov_a = ov_stats["A_StratifiedKFold"]
    for m_name, d in records.items():
        df_a = pd.DataFrame(d["A"])
        df_b = pd.DataFrame(d["B"])
        sub_info = a_subset_acc[m_name]
        acc_ov = sub_info["ov_correct"] / sub_info["ov_total"] if sub_info["ov_total"] > 0 else np.nan
        acc_non = sub_info["non_ov_correct"] / sub_info["non_ov_total"] if sub_info["non_ov_total"] > 0 else np.nan

        row = {
            "Dataset": dataset_label,
            "Mô hình": m_name,
            "Overlap_A_rows": ov_a["total_overlap_rows"],
            "Val_total_rows": ov_a["total_val_rows"],
            "Overlap_A_rate (%)": round(ov_a["mean_overlap_rate"] * 100.0, 2),
            "Overlap_B_rows": 0,
            "Overlap_B_rate (%)": 0.0,
        }
        for k in ["Accuracy", "Recall", "F1-Score", "ROC-AUC"]:
            ma, sa = float(df_a[k].mean()), float(df_a[k].std(ddof=1))
            mb, sb = float(df_b[k].mean()), float(df_b[k].std(ddof=1))
            row[f"A_{k}_Mean"] = round(ma, 4)
            row[f"A_{k}_Std"] = round(sa, 4)
            row[f"B_{k}_Mean"] = round(mb, 4)
            row[f"B_{k}_Std"] = round(sb, 4)
            row[f"Delta_{k} (A-B)"] = round(ma - mb, 4)
        row["A_Acc_on_Overlapping_X"] = round(float(acc_ov), 4)
        row["A_Acc_on_NonOverlapping_X"] = round(float(acc_non), 4)
        row["A_Acc_Gap (Ov - NonOv)"] = round(float(acc_ov - acc_non), 4)
        rows.append(row)

    return pd.DataFrame(rows), ov_stats


def run_exp2_cdc_sample_size(
    X_train_cdc: pd.DataFrame,
    y_train_cdc: pd.Series,
    g_train_cdc: np.ndarray,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Thí nghiệm 2: Đánh giá ảnh hưởng cỡ mẫu CDC trên CÙNG 1 tập đánh giá cố định
    (tách 20% theo nhóm X HOÀN TOÀN BÊN TRONG X_train -> 0% overlap và 0% tiếp xúc Test chính thức).
    """
    df_full = X_train_cdc.copy()
    df_full[CDC_TARGET] = y_train_cdc.to_numpy(dtype="int64")
    g_full = g_train_cdc
    X_full = df_full[CDC_FEATURES].copy()
    y_full = df_full[CDC_TARGET].astype(int).copy()

    # Cố định 1 tập Holdout đánh giá nội bộ (~20% theo nhóm X bên trong X_train)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    pool_idx, eval_idx = next(sgkf.split(X_full, y_full, groups=g_full))

    df_pool = df_full.iloc[pool_idx].reset_index(drop=True)
    g_pool = build_feature_group_ids(df_pool, CDC_FEATURES)
    X_eval = X_full.iloc[eval_idx].reset_index(drop=True)
    y_eval = y_full.iloc[eval_idx].reset_index(drop=True)

    assert count_feature_overlap(df_pool[CDC_FEATURES], X_eval) == 0, "Pool và Fixed Eval không được chồng lặp X!"

    # Thống kê nhóm trong pool để lấy mẫu phân tầng theo nhóm X
    pool_gstats = (
        pd.DataFrame({"gid": g_pool, "y": df_pool[CDC_TARGET].to_numpy()})
        .groupby("gid")["y"]
        .agg(["min", "max"])
    )
    pool_conflict = pool_gstats["min"].to_numpy() != pool_gstats["max"].to_numpy()
    pool_strata = np.where(pool_conflict, "conflict", pool_gstats["min"].to_numpy().astype(str))

    target_sizes = [10000, 24000, 35000, len(df_pool)]
    rows = []

    for tgt in target_sizes:
        if tgt < len(df_pool):
            frac = tgt / float(len(df_pool))
            sel_gids, _ = train_test_split(
                pool_gstats.index.to_numpy(),
                train_size=frac,
                stratify=pool_strata,
                random_state=random_state,
            )
            df_tr = df_pool.loc[np.isin(g_pool, sel_gids)].reset_index(drop=True)
            size_label = f"~{tgt // 1000}k"
        else:
            df_tr = df_pool.copy()
            size_label = f"Full Pool (~{len(df_pool)/1000:.1f}k)"

        X_tr = df_tr[CDC_FEATURES].copy()
        y_tr = df_tr[CDC_TARGET].astype(int).copy()
        g_tr = build_feature_group_ids(df_tr, CDC_FEATURES)

        ov_eval = count_feature_overlap(X_tr, X_eval)
        assert ov_eval == 0, f"Cỡ mẫu {size_label} bị chồng lặp X với Fixed Eval!"

        spw = round(int((y_tr == 0).sum()) / float(int((y_tr == 1).sum())), 4)
        inner_cv = build_inner_group_cv_splits(X_tr, y_tr, g_tr, n_splits=3, random_state=random_state)
        pipes = build_balanced_pipelines(build_cdc_preprocessor(), spw, inner_cv)

        for m_name, pipe in pipes.items():
            t0 = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            elapsed = time.perf_counter() - t0

            pos_idx = list(pipe.classes_).index(1)
            yp = pipe.predict(X_eval)
            pr = pipe.predict_proba(X_eval)[:, pos_idx]
            rows.append({
                "Cỡ mẫu Train": size_label,
                "n_train": len(X_tr),
                "n_eval_fixed": len(X_eval),
                "eval_overlap": ov_eval,
                "Mô hình": m_name,
                "Accuracy": round(float(accuracy_score(y_eval, yp)), 4),
                "Recall": round(float(recall_score(y_eval, yp, zero_division=0)), 4),
                "F1-Score": round(float(f1_score(y_eval, yp, zero_division=0)), 4),
                "ROC-AUC": round(float(roc_auc_score(y_eval, pr)), 4),
                "Train_time_s": round(elapsed, 3),
                "random_state": random_state,
            })

    return pd.DataFrame(rows)


def plot_control_charts(df_exp1: pd.DataFrame, df_exp2: pd.DataFrame):
    RESULTS_CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"

    # Chart 1: Method A vs Method B (ROC-AUC & Accuracy) on UCI and CDC
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=300)
    for row_idx, ds in enumerate(["Early Stage UCI", "CDC BRFSS 2015"]):
        sub = df_exp1[df_exp1["Dataset"] == ds].reset_index(drop=True)
        x = np.arange(len(sub))
        w = 0.36
        ov_rate = sub["Overlap_A_rate (%)"].iloc[0]

        for col_idx, metric in enumerate(["Accuracy", "ROC-AUC"]):
            ax = axes[row_idx, col_idx]
            vals_a = sub[f"A_{metric}_Mean"].to_numpy()
            std_a = sub[f"A_{metric}_Std"].to_numpy()
            vals_b = sub[f"B_{metric}_Mean"].to_numpy()
            std_b = sub[f"B_{metric}_Std"].to_numpy()

            ax.bar(x - w / 2, vals_a, w, yerr=std_a, capsize=3, color="#EF4444", alpha=0.85, label=f"A: StratifiedKFold (Overlap={ov_rate:.1f}%)")
            ax.bar(x + w / 2, vals_b, w, yerr=std_b, capsize=3, color="#0F4C81", alpha=0.90, label="B: StratifiedGroupKFold (Overlap=0,0%)")
            ax.set_xticks(x)
            ax.set_xticklabels(sub["Mô hình"], rotation=26, ha="right", fontsize=8.8)
            ax.set_ylabel(metric, fontsize=10)
            ax.set_title(f"{ds} — {metric} (5-fold Mean ± Std)", fontsize=11, fontweight="bold")
            ymin = 0.78 if ds == "Early Stage UCI" else 0.68
            ax.set_ylim(ymin, 1.03 if ds == "Early Stage UCI" else 0.86)
            ax.grid(axis="y", linestyle=":", alpha=0.7)
            if row_idx == 0 and col_idx == 1:
                ax.legend(loc="lower right", fontsize=8.5)
            elif row_idx == 1 and col_idx == 1:
                ax.legend(loc="lower right", fontsize=8.5)

    plt.suptitle(
        "Thí nghiệm đối chứng 1: StratifiedKFold (A - có trùng X) vs StratifiedGroupKFold (B - 0% trùng X)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(RESULTS_CHARTS_DIR / "control_exp1_method_a_vs_b.png", dpi=300)
    plt.close()

    # Chart 2: Causal breakdown on Method A Validation (Overlapping X vs Non-Overlapping X)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=300)
    for idx, ds in enumerate(["Early Stage UCI", "CDC BRFSS 2015"]):
        sub = df_exp1[df_exp1["Dataset"] == ds].reset_index(drop=True)
        x = np.arange(len(sub))
        w = 0.36
        ax = axes[idx]
        ax.bar(x - w / 2, sub["A_Acc_on_Overlapping_X"], w, color="#DC2626", alpha=0.88, label="Dòng Val TRÙNG X với Train")
        ax.bar(x + w / 2, sub["A_Acc_on_NonOverlapping_X"], w, color="#0284C7", alpha=0.88, label="Dòng Val KHÔNG trùng X với Train")
        for i, (vo, vn) in enumerate(zip(sub["A_Acc_on_Overlapping_X"], sub["A_Acc_on_NonOverlapping_X"])):
            ax.text(i - w / 2, vo + 0.008, f"{vo*100:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#991B1B")
            ax.text(i + w / 2, vn + 0.008, f"{vn*100:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#075985")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["Mô hình"], rotation=26, ha="right", fontsize=8.8)
        ax.set_ylabel("Accuracy trong tập Validation của Phương pháp A", fontsize=9.5)
        ax.set_ylim(0.55 if ds == "CDC BRFSS 2015" else 0.70, 1.07)
        ov_n = int(sub["Overlap_A_rows"].iloc[0])
        tot_n = int(sub["Val_total_rows"].iloc[0])
        ax.set_title(f"{ds} (Trùng X trong A: {ov_n:,}/{tot_n:,} dòng = {ov_n/tot_n*100:.2f}%)", fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.7)
        ax.legend(loc="lower right", fontsize=8.5)
    plt.suptitle(
        "Cơ chế thổi phồng trong Phương pháp A: Accuracy trên dòng Val trùng X vs dòng Val mới hoàn toàn",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(RESULTS_CHARTS_DIR / "control_exp1_overlap_mechanism.png", dpi=300)
    plt.close()

    # Chart 3: CDC Sample Size Learning Curve (ROC-AUC & Train Time on Fixed Eval Set)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=300)
    focus_models = ["Stacking Ensemble", "LightGBM", "XGBoost", "Random Forest", "Logistic Regression", "KNN"]
    colors = ["#0F4C81", "#059669", "#D97706", "#7C3AED", "#475569", "#DC2626"]
    for m_name, col in zip(focus_models, colors):
        sub = df_exp2[df_exp2["Mô hình"] == m_name].sort_values("n_train")
        axes[0].plot(sub["n_train"], sub["ROC-AUC"], marker="o", linewidth=2.1, color=col, label=m_name)
        axes[1].plot(sub["n_train"], sub["Train_time_s"], marker="s", linewidth=2.1, color=col, label=m_name)

    max_n = int(df_exp2["n_train"].max())
    axes[0].axvline(max_n, color="#0284C7", linestyle="--", alpha=0.7, label=f"Toàn bộ Train Pool ({max_n:,})")
    axes[0].set_title(f"CDC ROC-AUC trên cùng tập Fixed Val nội bộ (n={int(df_exp2['n_eval_fixed'].iloc[0]):,}, 0% overlap)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Số bản ghi huấn luyện (n_train)")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].grid(True, linestyle=":", alpha=0.7)
    axes[0].legend(loc="lower right", fontsize=8.2)

    axes[1].axvline(max_n, color="#0284C7", linestyle="--", alpha=0.7, label=f"Toàn bộ Train Pool ({max_n:,})")
    axes[1].set_title("Thời gian huấn luyện (giây) theo cỡ mẫu CDC", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Số bản ghi huấn luyện (n_train)")
    axes[1].set_ylabel("Thời gian huấn luyện (s)")
    axes[1].grid(True, linestyle=":", alpha=0.7)
    axes[1].legend(loc="upper left", fontsize=8.2)

    plt.suptitle(
        "Thí nghiệm đối chứng 2: Ảnh hưởng cỡ mẫu huấn luyện CDC (bên trong X_train, 0% chạm Test)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(RESULTS_CHARTS_DIR / "control_exp2_cdc_sample_size.png", dpi=300)
    plt.close()


def run_all_control_experiments():
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    print("-" * 96)
    print("NHIỆM VỤ 5: THÍ NGHIỆM ĐỐI CHỨNG TRÙNG LẶP X (A vs B) & CỠ MẪU CDC (FIXED EVAL)")
    print("-" * 96)

    X1_tr, _, y1_tr, _, g1_tr, _, _ = load_and_split_early_stage()
    X2_tr, _, y2_tr, _, g2_tr, _, _ = load_and_split_cdc_survey()

    df_uci, ov_uci = run_exp1_dataset(
        X1_tr, y1_tr, g1_tr, build_early_stage_preprocessor(), "Early Stage UCI"
    )
    df_cdc, ov_cdc = run_exp1_dataset(
        X2_tr, y2_tr, g2_tr, build_cdc_preprocessor(), "CDC BRFSS 2015"
    )
    df_exp1 = pd.concat([df_uci, df_cdc], ignore_index=True)
    exp1_path = RESULTS_TABLES_DIR / "control_exp1_overlap_comparison.csv"
    df_exp1.to_csv(exp1_path, index=False, encoding="utf-8-sig")

    print("\n[THÍ NGHIỆM 1A] Early Stage UCI — Overlap Phương pháp A:", ov_uci["A_StratifiedKFold"])
    for _, r in df_uci.iterrows():
        print(
            f"  {r['Mô hình']:20s} | Acc A={r['A_Accuracy_Mean']:.4f} vs B={r['B_Accuracy_Mean']:.4f} ({r['Delta_Accuracy (A-B)']:+.4f}) "
            f"| AUC A={r['A_ROC-AUC_Mean']:.4f} vs B={r['B_ROC-AUC_Mean']:.4f} ({r['Delta_ROC-AUC (A-B)']:+.4f}) "
            f"| A_Acc(Ov={r['A_Acc_on_Overlapping_X']:.4f} vs NonOv={r['A_Acc_on_NonOverlapping_X']:.4f})"
        )

    print("\n[THÍ NGHIỆM 1B] CDC BRFSS 2015 — Overlap Phương pháp A:", ov_cdc["A_StratifiedKFold"])
    for _, r in df_cdc.iterrows():
        print(
            f"  {r['Mô hình']:20s} | Acc A={r['A_Accuracy_Mean']:.4f} vs B={r['B_Accuracy_Mean']:.4f} ({r['Delta_Accuracy (A-B)']:+.4f}) "
            f"| AUC A={r['A_ROC-AUC_Mean']:.4f} vs B={r['B_ROC-AUC_Mean']:.4f} ({r['Delta_ROC-AUC (A-B)']:+.4f}) "
            f"| A_Acc(Ov={r['A_Acc_on_Overlapping_X']:.4f} vs NonOv={r['A_Acc_on_NonOverlapping_X']:.4f})"
        )

    print("\n[THÍ NGHIỆM 2] Ảnh hưởng cỡ mẫu CDC trên cùng tập Fixed Val nội bộ (0% overlap & 0% Test):")
    df_exp2 = run_exp2_cdc_sample_size(X2_tr, y2_tr, g2_tr)
    exp2_path = RESULTS_TABLES_DIR / "control_exp2_cdc_sample_size.csv"
    df_exp2.to_csv(exp2_path, index=False, encoding="utf-8-sig")
    piv = df_exp2.pivot(index="Mô hình", columns="Cỡ mẫu Train", values="ROC-AUC")
    print(piv.to_string())

    plot_control_charts(df_exp1, df_exp2)
    print(f"\n[V] Đã xuất 2 bảng CSV ({exp1_path.name}, {exp2_path.name}) & 3 biểu đồ 300 DPI vào results/charts/!")
    print("-" * 96)


if __name__ == "__main__":
    run_all_control_experiments()
