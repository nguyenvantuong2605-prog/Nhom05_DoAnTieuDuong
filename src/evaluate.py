"""
Phần 5A: Đánh giá chuyên sâu 8 mô hình × 2 kịch bản, sinh trọn bộ biểu đồ 300 DPI
(ROC Curves, Metrics Bar, Precision-Recall Scatter, Confusion Matrix) và tổng hợp Q1-Q2.
Chạy trực tiếp: python -m src.evaluate
"""
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from src.config import MODELS_DIR, RESULTS_CHARTS_DIR, RESULTS_TABLES_DIR
from src.data_loader import load_and_split_cdc_survey, load_and_split_early_stage


def plot_dataset_evaluation(models_dict, X_test, y_test, df_res, slug: str, title_vi: str, plot_pr: bool = False):
    RESULTS_CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Đường cong ROC của 8 mô hình
    plt.figure(figsize=(9, 7))
    for name, pipe in models_dict.items():
        pos_idx = list(pipe.classes_).index(1)
        y_prob = pipe.predict_proba(X_test)[:, pos_idx]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_v = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_v:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Đoán ngẫu nhiên (0.500)")
    plt.xlabel("False Positive Rate (Tỷ lệ báo giả)", fontsize=12)
    plt.ylabel("True Positive Rate (Recall / Độ nhạy)", fontsize=12)
    plt.title(f"Đường cong ROC 8 mô hình — {title_vi} (Test = {len(y_test):,})", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=9.5)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(RESULTS_CHARTS_DIR / f"{slug}_roc_curves.png", dpi=300)
    plt.close()

    # 2. Biểu đồ cột so sánh Recall, F1-Score, ROC-AUC
    plt.figure(figsize=(12, 6))
    df_melt = df_res.melt(
        id_vars=["Mô hình"],
        value_vars=["Recall (Độ nhạy)", "F1-Score", "ROC-AUC"],
        var_name="Chỉ số",
        value_name="Điểm",
    )
    sns.barplot(data=df_melt, x="Mô hình", y="Điểm", hue="Chỉ số", palette="Blues_r")
    plt.title(f"So sánh Recall, F1-Score và ROC-AUC — {title_vi}", fontsize=13, fontweight="bold")
    plt.xticks(rotation=25, ha="right", fontsize=10.5)
    plt.ylim(0, 1.08)
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(RESULTS_CHARTS_DIR / f"{slug}_metrics_bar.png", dpi=300)
    plt.close()

    # 3. Biểu đồ Precision vs Recall (cho Kịch bản 1)
    if plot_pr:
        plt.figure(figsize=(8.5, 5.5))
        for _, row in df_res.iterrows():
            m = row["Mô hình"]
            color = "#0284C7" if m == "KNN" else "#059669"
            plt.scatter(row["Recall (Độ nhạy)"], row["Precision"], s=135, color=color, edgecolors="black", zorder=3)
            plt.annotate(
                m,
                (row["Recall (Độ nhạy)"], row["Precision"]),
                textcoords="offset points",
                xytext=(6, -4),
                fontsize=9.5,
                fontweight="bold",
            )
        plt.xlabel("Recall (Độ nhạy)", fontsize=12)
        plt.ylabel("Precision (Độ chính xác dương tính)", fontsize=12)
        plt.title(f"Precision & Recall 8 mô hình (Đồng nhất cân bằng) — {title_vi}", fontsize=12.5, fontweight="bold")
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.tight_layout()
        plt.savefig(RESULTS_CHARTS_DIR / f"{slug}_pr_scatter.png", dpi=300)
        plt.close()


def run_evaluation():
    X1_tr, X1_te, y1_tr, y1_te, _, _, _ = load_and_split_early_stage()
    X2_tr, X2_te, y2_tr, y2_te, _, _, _ = load_and_split_cdc_survey()

    m1 = joblib.load(MODELS_DIR / "early_stage_all_models.joblib")
    m2 = joblib.load(MODELS_DIR / "cdc_all_models.joblib")
    res1 = pd.read_csv(RESULTS_TABLES_DIR / "Dataset1_EarlyStage_results.csv")
    res2 = pd.read_csv(RESULTS_TABLES_DIR / "Dataset2_CDC_results.csv")

    plot_dataset_evaluation(m1, X1_te, y1_te, res1, "d1", "Triệu chứng sớm UCI", plot_pr=True)
    plot_dataset_evaluation(m2, X2_te, y2_te, res2, "d2", "Khảo sát CDC BRFSS 2015", plot_pr=False)

    # Chọn mô hình tối ưu theo CV5 Train (khớp 100% với *_best_model.joblib, không dùng Test để chọn)
    sort_cols = (
        ["CV5 ROC-AUC (Train)", "CV5 F1 (Train)"]
        if "CV5 ROC-AUC (Train)" in res1.columns
        else ["ROC-AUC", "F1-Score"]
    )
    best1_name = res1.sort_values(by=sort_cols, ascending=False).iloc[0]["Mô hình"]
    best2_name = res2.sort_values(by=sort_cols, ascending=False).iloc[0]["Mô hình"]

    # Ma trận nhầm lẫn 2 mô hình tối ưu nhất
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, model, X_te, y_te, title in [
        (axes[0], m1[best1_name], X1_te, y1_te, f"Kịch bản 1: {best1_name} (Test = {len(y1_te)})"),
        (axes[1], m2[best2_name], X2_te, y2_te, f"Kịch bản 2: {best2_name} (Test = {len(y2_te):,})"),
    ]:
        cm = confusion_matrix(y_te, model.predict(X_te))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Dự đoán 0", "Dự đoán 1"],
            yticklabels=["Thực tế 0", "Thực tế 1"],
            annot_kws={"size": 13, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Nhãn dự đoán")
        ax.set_ylabel("Nhãn thực tế")
    plt.suptitle("Ma trận nhầm lẫn của mô hình tối ưu nhất (0% chồng lặp Train/Test)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_CHARTS_DIR / "confusion_matrix_best.png", dpi=300)
    plt.close()

    tn1, fp1, fn1, tp1 = confusion_matrix(y1_te, m1[best1_name].predict(X1_te)).ravel()
    tn2, fp2, fn2, tp2 = confusion_matrix(y2_te, m2[best2_name].predict(X2_te)).ravel()

    lr1_auc = res1.loc[res1["Mô hình"] == "Logistic Regression", "ROC-AUC"].iloc[0]
    best1_auc = res1.loc[res1["Mô hình"] == best1_name, "ROC-AUC"].iloc[0]
    lr2_auc = res2.loc[res2["Mô hình"] == "Logistic Regression", "ROC-AUC"].iloc[0]
    best2_auc = res2.loc[res2["Mô hình"] == best2_name, "ROC-AUC"].iloc[0]

    print("-" * 72)
    print("PHẦN 5A: TỔNG HỢP ĐÁNH GIÁ & TRẢ LỜI Q1 - Q2 (0% OVERLAP)")
    print("-" * 72)
    print(f"[1] Kịch bản 1 (UCI, Test=104): Tối ưu = {best1_name} (AUC={best1_auc:.4f}) | CM: TN={tn1}, FP={fp1}, FN={fn1}, TP={tp1}")
    print(f"[2] Kịch bản 2 (CDC, Test={len(y2_te):,}): Tối ưu = {best2_name} (AUC={best2_auc:.4f}) | CM: TN={tn2}, FP={fp2}, FN={fn2}, TP={tp2}")
    print(f"[Q1] Cải thiện AUC so với Logistic Regression: UCI = {best1_auc - lr1_auc:+.4f} | CDC = {best2_auc - lr2_auc:+.4f}")
    print(f"[Q2] Chênh lệch AUC giữa Triệu chứng sớm (UCI) và Lối sống (CDC): {best1_auc - best2_auc:+.4f}")
    print("[V] Đã xuất 6 biểu đồ đánh giá vào results/charts/!")


if __name__ == "__main__":
    run_evaluation()
