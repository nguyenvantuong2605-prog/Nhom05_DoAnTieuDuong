"""
Phần 3: Khám phá & trực quan hóa dữ liệu (EDA) trên 100% dữ liệu gốc đã xác thực.
Chạy trực tiếp: python -m src.eda
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import RESULTS_CHARTS_DIR
from src.data_loader import load_and_split_cdc_survey, load_and_split_early_stage


def run_eda():
    RESULTS_CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Dataset 1: Early Stage UCI (đủ 520 mẫu gốc)
    _, _, _, _, _, df1, s1 = load_and_split_early_stage()
    df1_enc = df1.copy()
    df1_enc["diabetes"] = df1_enc["class"].map({"Positive": 1, "Negative": 0})
    for col in df1_enc.columns:
        if col not in ["Age", "class", "diabetes"]:
            df1_enc[col] = df1_enc[col].map(
                {"Male": 1, "Female": 0} if col == "Gender" else {"Yes": 1, "No": 0}
            )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    counts1 = df1_enc["diabetes"].value_counts().sort_index()
    axes[0].pie(
        counts1,
        labels=["Âm tính (Negative - 0)", "Dương tính (Positive - 1)"],
        autopct="%1.1f%%",
        colors=["#60A5FA", "#F87171"],
        explode=(0, 0.08),
        startangle=140,
    )
    axes[0].set_title(
        f"Phân phối nhãn - Dataset 1 (Early Stage UCI, n = {s1['raw_rows']})",
        fontsize=12,
        fontweight="bold",
    )

    sns.countplot(ax=axes[1], data=df1, x="Polyuria", hue="class", palette=["#60A5FA", "#F87171"])
    axes[1].set_title("Triệu chứng Tiểu nhiều (Polyuria) vs Nguy cơ tiểu đường", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Tiểu nhiều (Polyuria)", fontsize=11)
    axes[1].set_ylabel("Số lượng hồ sơ", fontsize=11)
    axes[1].legend(title="Nhãn")
    plt.tight_layout()
    plt.savefig(RESULTS_CHARTS_DIR / "eda_d1_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(12, 10))
    corr1 = df1_enc.drop(columns=["class"]).corr()
    sns.heatmap(corr1, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, annot_kws={"size": 8})
    plt.title(
        f"Ma trận tương quan Pearson (16 đặc trưng) - Dataset 1 (n = {s1['raw_rows']})",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(RESULTS_CHARTS_DIR / "eda_d1_correlation.png", dpi=300)
    plt.close()

    # 2. Dataset 2: CDC BRFSS 2015 (đủ 70.692 mẫu gốc)
    _, _, _, _, _, df2, s2 = load_and_split_cdc_survey()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.countplot(ax=axes[0], data=df2, x="HighBP", hue="Diabetes_binary", palette=["#34D399", "#F87171"])
    axes[0].set_title(
        f"Huyết áp cao vs Tiền tiểu đường/Tiểu đường (CDC BRFSS 50/50, n = {s2['raw_rows']:,})",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("Huyết áp cao (0: Không, 1: Có)")
    axes[0].set_ylabel("Số lượng mẫu")
    axes[0].legend(["Không bệnh (0)", "Tiền tiểu đường / Tiểu đường (1)"])

    sns.countplot(ax=axes[1], data=df2, x="GenHlth", hue="Diabetes_binary", palette=["#34D399", "#F87171"])
    axes[1].set_title("Sức khỏe tổng quát (1: Xuất sắc -> 5: Kém) vs Tiền tiểu đường/Tiểu đường", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Đánh giá sức khỏe tổng quát (1: Xuất sắc, 2: Rất tốt, 3: Tốt, 4: Khá, 5: Kém)")
    axes[1].set_ylabel("Số lượng mẫu")
    axes[1].legend(["Không bệnh (0)", "Tiền tiểu đường / Tiểu đường (1)"])
    plt.tight_layout()
    plt.savefig(RESULTS_CHARTS_DIR / "eda_d2_lifestyle.png", dpi=300)
    plt.close()

    top_corr = corr1["diabetes"].drop("diabetes").sort_values(ascending=False)
    print("[V] Đã xuất 3 biểu đồ EDA 300 DPI vào results/charts/!")
    print("    Top 5 tương quan Dataset 1:", top_corr.head(5).round(2).to_dict())


if __name__ == "__main__":
    run_eda()
