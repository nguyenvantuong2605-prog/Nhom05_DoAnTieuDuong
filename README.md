# MediLife ML — Hệ Thống Hỗ Trợ Sàng Lọc Nguy Cơ Mắc Tiểu Đường Hiện Tại

> **Cảnh báo khoa học & phạm vi y tế:** MediLife ML là hệ thống **hỗ trợ sàng lọc cắt ngang (*cross-sectional risk screening*) phục vụ học thuật** (không sử dụng xét nghiệm máu chẩn đoán `HbA1c` / `Glucose`), **chưa được kiểm định lâm sàng** và **KHÔNG thay thế chẩn đoán y khoa hay tư vấn bác sĩ**. Do cả hai bộ dữ liệu đều là dữ liệu cắt ngang, hệ thống chỉ hỗ trợ sàng lọc **tình trạng tại thời điểm đánh giá** — **không dự báo nguy cơ phát bệnh trong tương lai**. Điểm đầu ra là *điểm sàng lọc tương đối trên phân phối huấn luyện*, không đồng nhất với xác suất mắc bệnh thực tế ngoài cộng đồng.

---

## 1. Giới thiệu đề tài
- **Tên đề tài:** MediLife ML — Hệ thống hỗ trợ sàng lọc nguy cơ mắc tiểu đường hiện tại dựa trên dữ liệu triệu chứng sớm và khảo sát lối sống.
- **Mục tiêu:** So sánh hiệu năng 8 thuật toán Học máy trên 2 kịch bản không xâm lấn; kiểm soát nghiêm ngặt Data Leakage (`0%` chồng lặp đặc trưng `X` qua `StratifiedGroupKFold`); tối ưu siêu tham số và ngưỡng quyết định $\tau^*$ hoàn toàn trên `X_train` (không dùng Test); minh bạch hóa bằng Exact TreeSHAP, Permutation Importance, phân tích lỗi FN/FP và phân tích công bằng theo Giới tính/Độ tuổi.

## 2. Thành viên nhóm & Giảng viên hướng dẫn
- **Đơn vị:** Nhóm 05 — Khoa Công nghệ Thông tin (ngành Hệ thống Thông tin), Trường Đại học Công Thương TP.HCM (HUIT).
- **Thành viên:** Nguyễn Gia Thịnh • Nguyễn Văn Tưởng • Lương Bác Tùng.
- **Giảng viên hướng dẫn:** Phan Viết Thế.

## 3. Nguồn dataset, điều kiện phân phối lại & Tài liệu tham khảo
| Dataset | Tên tệp dữ liệu gốc | Nguồn gốc & Định nghĩa nhãn đích | Giấy phép / Điều kiện phân phối lại |
| :--- | :--- | :--- | :--- |
| **Kịch bản 1: Early Stage UCI** | `data/raw/diabetes_data_upload.csv` | Khảo sát trực tiếp có bác sĩ phê duyệt tại Bệnh viện Tiểu đường Sylhet, Bangladesh (Islam et al., 2020 — UCI ML Repository ID 529). Nhãn `class`: `Positive/Negative` tại thời điểm thu thập (`520` dòng, `16` đặc trưng). | **CC BY 4.0** — Được phép chia sẻ, tái sử dụng và phân phối lại kèm trích dẫn đúng nguồn tác giả. |
| **Kịch bản 2: CDC BRFSS 2015** | `data/raw/diabetes_binary_5050split_health_indicators_BRFSS2015.csv` | Khảo sát điện thoại CDC BRFSS 2015 tại Mỹ (bản 50/50 undersampling trên Kaggle bởi Alex Teboul). Nhãn `Diabetes_binary`: `0` (không mắc / chỉ thai kỳ), `1` (tự khai **tiền tiểu đường hoặc tiểu đường** từ biến `DIABETE3`; `70.692` dòng, `21` đặc trưng). | **CC0 1.0 Public Domain** (dữ liệu chính phủ liên bang Mỹ & bản chia sẻ Kaggle Public Domain) — Được phép sử dụng và phân phối lại tự do cho mục đích học thuật. |

**Tài liệu tham khảo chính:**
1. Islam, M. M. F., Ferdousi, R., Rahman, S., & Bushra, H. Y. (2020). *Likelihood Prediction of Diabetes at Early Stage Using Data Mining Techniques*. Springer (UCI ID 529).
2. Centers for Disease Control and Prevention (CDC). *Behavioral Risk Factor Surveillance System (BRFSS) 2015 Survey Data* / Kaggle *Diabetes Health Indicators Dataset* (Alex Teboul).
3. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions (SHAP / TreeSHAP)*. NeurIPS.
4. Saerens, M., Latinne, P., & Decaestecker, C. (2002). *Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure (Prior Probability Shift)*. Neural Computation.

---

## 4. Cấu trúc thư mục

```text
MediLife_ML_Nhom05_HUIT_Final/
├── data/
│   ├── raw/                         # 2 tệp CSV gốc công khai (UCI 520 dòng & CDC 70.692 dòng)
│   └── clean/                       # Bản sạch chuẩn hóa kiểu (int64 cho CDC) kèm feature_group_id
├── src/
│   ├── __init__.py
│   ├── config.py                    # Đường dẫn tương đối, danh sách đặc trưng, RANDOM_STATE=42
│   ├── data_loader.py               # Kiểm toán miền/trùng lặp, tạo group an toàn NaN, StratifiedGroupKFold 0% overlap
│   ├── preprocessing.py             # ColumnTransformer (SimpleImputer, tách 7 số/14 nhị phân CDC, OHE chuẩn) & Inference parity
│   ├── eda.py                       # Xuất 3 biểu đồ EDA 300 DPI
│   ├── train.py                     # Huấn luyện 8 mô hình baseline (cân bằng trọng số 7/8 mô hình, trừ KNN), chọn bằng CV5 Train
│   ├── evaluate.py                  # Xuất 6 biểu đồ đánh giá 8 mô hình baseline (ROC, Bar, PR, CM)
│   ├── cross_validation.py          # Quy trình CV 5-fold công bằng (7 chỉ số Mean ± Std, Train vs Val Gap, thời gian)
│   ├── control_experiments.py       # Thí nghiệm đối chứng A (StratifiedKFold) vs B (StratifiedGroupKFold) & đường cong cỡ mẫu CDC
│   ├── model_optimization.py        # GridSearchCV/RandomizedSearchCV group-aware & đối sánh 9 phương án (Single/Voting/Stacking)
│   ├── calibration_threshold.py     # Calibration Curve/Brier/ECE, chọn ngưỡng tau* trên OOF, Prior Shift & đánh giá Test cuối
│   └── explainability_errors.py     # Exact TreeSHAP, Permutation Importance, ánh xạ 37/37 cột, phân tích lỗi FN/FP & Subgroup
├── tests/
│   └── test_pipeline.py             # Bộ kiểm thử tự động 12 tầng (TEST 0 -> TEST 4 gồm 1B..1H & Streamlit AppTest)
├── models/                          # 8 tệp .joblib (baseline bundles, baseline best, official selected & final calibrated)
├── results/
│   ├── tables/                      # 41 tệp CSV/JSON thực nghiệm & phân tích bổ sung đồng bộ
│   └── charts/                      # 27 biểu đồ PNG 300 DPI chuẩn bảo vệ đồ án
├── ui/                              # Lớp giao diện Healthcare SaaS Dashboard (V4 UI)
│   ├── __init__.py
│   ├── theme.py                     # Design tokens (#00A995, #E8F7F5, #F6F8FA), CSS responsive & icon SVG
│   ├── components.py                # Application Shell: Sidebar 6 trang, Header chọn dataset, KPI card, Notice strip
│   ├── charts.py                    # Biểu đồ Plotly tương tác cho Tổng quan, Dữ liệu & Phương pháp
│   ├── charts_phase3.py             # Biểu đồ Plotly tương tác cho 7 nhóm Thực nghiệm
│   ├── charts_phase4.py             # Biểu đồ Plotly tương tác cho XAI, Waterfall, Gauge & A/B ΔSHAP
│   ├── pages_phase2.py              # Trang Tổng quan, Dữ liệu & Phương pháp
│   ├── pages_phase3.py              # Trang Thực nghiệm (7 nhóm điều hướng phụ)
│   └── pages_phase4.py              # Trang Giải thích mô hình (4 nhóm) & Sàng lọc và dự đoán (2 chế độ)
├── app.py                           # Application Shell Streamlit V4 UI (~25 KB, điều phối 6 trang sidebar)
├── Diabetes_Benchmark.ipynb         # Notebook tổng hợp 22 phần (22 markdown + 22 code cells, đã thực thi sạch 22/22)
├── BO3_TONG_HOP_DONG_GOP.md         # Tổng hợp đóng góp chuyên môn & bản đồ kiến thức Bộ 3 (Lương Bác Tùng)
├── requirements.txt                 # 11 thư viện lõi cố định phiên bản (V3 Final + plotly==7.2.0 cho V4 UI)
├── run_demo.bat                     # Tập lệnh khởi chạy nhanh trên Windows
└── README.md
```

> **Phân biệt phiên bản:** **MediLife ML V4 UI** chỉ nâng cấp lớp giao diện (`app.py`, `ui/`, bổ sung `plotly==7.2.0` và cập nhật `tests/test_pipeline.py` theo điều hướng sidebar). Toàn bộ **kết quả nghiên cứu, dữ liệu, 8 thuật toán baseline, 2 mô hình `XGBoost (Tuned)`, ngưỡng `UCI = 0.27` / `CDC = 0.38` và 53 file bất biến** được kế thừa nguyên vẹn từ bản **V3 Final đã đóng băng** (xác minh bằng SHA-256).

---

## 5. Hướng dẫn cài đặt môi trường
Yêu cầu: **Python 3.11+** (khuyến nghị tạo môi trường ảo `.venv` ngay bên trong thư mục dự án đã giải nén).

```powershell
# 1. Di chuyển vào thư mục dự án (đường dẫn tương đối sau khi giải nén)
cd MediLife_ML_Nhom05_HUIT_Final

# 2. Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\activate
# (Linux/macOS: source .venv/bin/activate)

# 3. Cài đặt 11 thư viện lõi cố định phiên bản (gồm plotly==7.2.0 cho V4 UI)
pip install -r requirements.txt
```

## 6. Hướng dẫn chạy Jupyter Notebook
`Diabetes_Benchmark.ipynb` trình bày đầy đủ 17 phần của quy trình nghiên cứu và tái sử dụng các module `src/`, bảng CSV/JSON, biểu đồ 300 DPI và mô hình `.joblib` đã lưu sẵn (để giữ gọn môi trường chạy web/pipeline, `jupyter` không nằm trong 10 thư viện lõi của `requirements.txt`).

```powershell
# Cài thêm Jupyter nếu chạy trực tiếp trên trình duyệt (hoặc mở trực tiếp trong VS Code / JupyterLab)
pip install notebook ipykernel
python -m jupyter notebook Diabetes_Benchmark.ipynb
```

## 7. Hướng dẫn chạy lại toàn bộ các module thực nghiệm (`seed = 42`)
```powershell
python -m src.data_loader              # Kiểm toán dữ liệu, chuẩn hóa int64 CDC & chia tập 0% overlap
python -m src.eda                      # Xuất 3 biểu đồ EDA 300 DPI
python -m src.train                    # Huấn luyện 8 mô hình baseline (cân bằng 7/8 trừ KNN) & chọn theo CV5 Train
python -m src.evaluate                 # Xuất 6 biểu đồ đánh giá 8 mô hình baseline
python -m src.cross_validation         # Đánh giá 5-Fold StratifiedGroupKFold (7 chỉ số Mean ± Std, 0% Test)
python -m src.control_experiments      # Thí nghiệm đối chứng A vs B & đường cong cỡ mẫu CDC Fixed Eval
python -m src.model_optimization       # Tìm siêu tham số group-aware & đối sánh 9 phương án (0% Test)
python -m src.calibration_threshold    # Calibration OOF, chọn ngưỡng tau* & đánh giá cuối trên Test nội bộ (tách theo nhóm X)
python -m src.explainability_errors    # Exact TreeSHAP, Permutation Importance, phân tích lỗi FN/FP & Subgroup
python -m src.svm_analysis             # Thí nghiệm bổ sung độ nhạy C của LinearSVC & Platt Scaling 3-fold (0% Test)
python -m src.stacking_analysis        # Ablation Study (A/B/C/D), Meta Learner & Kiểm toán OOF (0% Test)
python -m src.calibration_threshold_audit  # Kiểm toán Calibration OOF & thống kê uniform 10 bins (0% Test)
python -m src.evaluation_analysis      # Group Bootstrap 95% CI (2.000 lần, seed=42) & phân tích nhóm phụ
python -m src.xai_demo_analysis        # So sánh thứ hạng SHAP vs Permutation (±1 Std) & SHAP Waterfall
```

## 8. Hướng dẫn chạy ứng dụng Web Streamlit (MediLife ML V4 UI)
```powershell
python -m streamlit run app.py --server.port 8502
```
Mở trình duyệt tại `http://localhost:8502` (hoặc nhấp đúp `run_demo.bat` trên Windows).

### Hướng dẫn demo nhanh 6 trang Sidebar
- **Nhóm NGHIÊN CỨU:**
  1. **Tổng quan:** 4 KPI chính, biểu đồ 8 mô hình baseline (CV5 ROC-AUC), Donut phân bố nhãn, bảng kết quả chính thức UCI/CDC.
  2. **Dữ liệu:** KPI bản ghi/nhóm `X`, EDA, kiểm toán dữ liệu thiếu/trùng/xung đột nhãn.
  3. **Phương pháp:** Sơ đồ Pipeline, chia Train/Test & CV lồng nhau, thực nghiệm đối chứng A/B, độ nhạy cỡ mẫu CDC.
  4. **Thực nghiệm (7 nhóm phụ):** So sánh mô hình · Tối ưu & chọn mô hình · SVM & Platt Scaling · Stacking & OOF · Threshold Explorer · Calibration & Bayes Prior Shift · Đánh giá Test & Group Bootstrap.
  5. **Giải thích mô hình (4 nhóm phụ):** Tổng quan SHAP · Permutation Importance (`±1 Std`) · Phân tích theo nhóm · Khám phá hồ sơ FN/FP (kèm SHAP Waterfall).
- **Nhóm ỨNG DỤNG:**
  6. **Sàng lọc và dự đoán (2 chế độ):** *Phân tích một hồ sơ* (bố cục 2 cột, gauge, Waterfall, so sánh 8 mô hình) & *So sánh hai hồ sơ A/B* (sao chép/khôi phục, 2 Waterfall đồng bộ thang đo, biểu đồ `Δ SHAP`).

## 9. Hướng dẫn chạy bộ kiểm thử tự động (TEST 0 -> TEST 5)
```powershell
python -m tests.test_pipeline
```
Kiểm chứng toàn bộ `TEST 0` $\rightarrow$ `TEST 5` (`1B`..`1H`): giữ đủ bản ghi gốc, `0%` chồng lặp `X`, tái lập `seed=42`, an toàn `NaN`, Stacking OOF khớp `atol=1e-6`, `TEST 2` khớp 16/16 `.joblib` với CSV, kiểm thử hồi quy `bayes_prior_shift_prob` (gồm số phức & prior cực biên), Waterfall cộng tính, `A == B`, `Subgroup N/A`, các bảng bổ sung Nhiệm vụ 1–6 và giao diện Streamlit 6 tab bằng `AppTest`.

---

## 10. Bảng kết quả mô hình chính thức

* **Công thức lựa chọn mô hình từ CV5 Train (`0%` dùng Test):**  
  `Screening_Score = 0.35·AUC + 0.25·F1 + 0.25·Recall + 0.15·Specificity − 0.10·max(0, Gap_AUC) − 0.10·AUC_Std`.

| Kịch bản | Mô hình chính thức (chốt từ CV5 Train) | Calibration & Ngưỡng (`τ*` OOF) | CV5 Recall / Spec (Train) | CV5 F1 / ROC-AUC (Train) | Test Recall / Spec (`@ τ*`) | Test F1 / F2 / AUC / ECE (`@ τ*`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Kịch bản 1: Early Stage UCI** (`416/104`) | **`XGBoost (Tuned)`** | `Raw` • `τ* = 0.27` (`Spec ≥ 0.85`) | `0.9336` / `0.9313` | `0.9450 ± 0.0355` / `0.9750 ± 0.0456` | `96,88%` / `65,00%` (`FN=2, FP=14`) | `0.8857` / `0.9337` / `0.9426` / `0.0726` |
| **Kịch bản 2: CDC BRFSS 2015** (`56.552/14.140` từ đủ `70.692` bản ghi gốc) | **`XGBoost (Tuned)`** | `Raw` • `τ* = 0.38` (`Spec ≥ 0.60`) | `0.7976` / `0.7111` | `0.7645 ± 0.0054` / `0.8312 ± 0.0064` | `88,85%` / `59,90%` (`FN=788, FP=2835`) | `0.7762` / `0.8399` / `0.8318` / `0.0087` |

* **Cấu hình siêu tham số tối ưu thực tế trên CDC (đã bật `subsample_freq = 1` cho LightGBM):**
  * Mô hình thắng `CV5 Screening_Score` trên đủ `56.552` mẫu Train CDC là **`XGBoost (Tuned)`** (`Score = 0.78660`; `n_estimators = 240`, `max_depth = 5`, `learning_rate = 0.03`, `subsample = 0.85`, `colsample_bytree = 0.7`, `min_child_weight = 1`, `reg_lambda = 10.0`, `Gap AUC = +0.0087`).
  * Nhánh `LightGBM (Tuned)` khi tìm kiếm đã bật `subsample_freq = 1` để kích hoạt row bagging thực tế (`subsample = 0.7`, `num_leaves = 24`, `max_depth = 7`, `learning_rate = 0.03`, `n_estimators = 240`, `min_child_samples = 10`, `colsample_bytree = 0.7`, `reg_lambda = 1.0`, `Score = 0.78594`).
* **Lưu ý thống kê:** `ECE` và `Brier Score` chỉ phụ thuộc xác suất đầu ra `p` nên **không thay đổi khi đổi ngưỡng `τ`** (`ECE@0.50 == ECE@τ*`). Calibration tốt trên tập CDC cân bằng `50/50` (`OOF ECE = 0.0056`) **không phản ánh khả năng hiệu chỉnh trên dân số thực tế**.

### Đối chiếu ràng buộc sàn `Specificity`: OOF (Train) vs Tập Test nội bộ (tách theo nhóm `X`)

| Bộ dữ liệu | Mô hình chính thức | `τ*` (OOF) | Sàn `Spec` (%) | `Spec` OOF (`TN / N`) | `Spec` Test (`TN / N`) | `OOF − Sàn` (đpt) | `Test − Sàn` (đpt) | `Test − OOF` (đpt) | Trạng thái (OOF / Test) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Early Stage UCI** | `XGBoost (Tuned)` | `0.27` | `85.00%` | `86.88%` (`139 / 160`) | `65.00%` (`26 / 40`) | `+1.88` | **`−20.00`** | **`−21.88`** | Đạt / **Không đạt** |
| **CDC BRFSS 2015** | `XGBoost (Tuned)` | `0.38` | `60.00%` | `60.32%` (`17,056 / 28,276`) | `59.90%` (`4,235 / 7,070`) | `+0.32` | **`−0.10`** | **`−0.42`** | Đạt / **Không đạt** |

> *Giải thích:* Việc ràng buộc sàn `Specificity` được đáp ứng trên OOF (`X_train`) **không bảo đảm** sẽ được đáp ứng trên tập Test nội bộ hay dữ liệu mới (đặc biệt khi mẫu số âm tính nhỏ như UCI `N = 40`). Nhóm **không sử dụng tập Test để chọn lại ngưỡng `τ*`**. Dữ liệu chi tiết lưu tại `results/tables/oof_vs_test_specificity_gap.csv`.

### Phân tích bổ sung SVM (`LinearSVC`) & Platt Scaling (chỉ trên `X_train`, `0%` Test)

- **Cấu hình baseline thực tế (không thay thế `.joblib` gốc):** `LinearSVC(C=1.0, class_weight='balanced', max_iter=3000, loss='squared_hinge', penalty='l2')` bọc trong `CalibratedClassifierCV(method='sigmoid', cv=StratifiedGroupKFold(3))` tạo **3 bộ hiệu chuẩn `_SigmoidCalibration` độc lập**; xác suất đầu ra là trung bình cộng của 3 đường sigmoid: `P(y=1|x) = (1/3) Σ 1/(1 + exp(a_k · s_k + b_k))`.
- **Độ nhạy `C ∈ {0.01, 0.1, 1, 10, 100}` (5-fold `StratifiedGroupKFold`, `0` cảnh báo hội tụ):**
  - *Early Stage UCI (`416` mẫu Train):* **`C = 1.0` không phải tối ưu** (`AUC = 0.9594`, `F1 = 0.9098`, `Gap = +0.0308`); `C = 0.01` đạt `AUC` cao nhất (`0.9704 ± 0.0519`, `Gap = +0.0079`) và `C = 0.10` đạt `F1` cao nhất (`0.9275 ± 0.0767`, `F2 = 0.9309 ± 0.0700`).
  - *CDC BRFSS 2015 (`56.552` mẫu Train):* Rất ổn định trên cả dải `C` (`AUC = 0.8240–0.8241`, `F1 = 0.7521–0.7522`, `Gap = +0.0004`).
- **Kết quả Platt Scaling OOF (`C=1.0`):** UCI (`Brier = 0.0812`, `ECE = 0.0535`, `AUC = 0.9541`); CDC (`Brier = 0.1702`, `ECE = 0.0236`, `AUC = 0.8241`). `Decision Score` thô không bị chặn trong `[0, 1]` nên không được xem là xác suất.
- **Sản phẩm bổ sung:** `src/svm_analysis.py`, `results/tables/svm_c_sensitivity_summary.csv`, `results/tables/svm_c_sensitivity_folds.csv`, `results/tables/svm_platt_params.json`, `results/tables/svm_platt_oof_calibration.csv`, `results/charts/svm_c_sensitivity_log.png`, `results/charts/svm_platt_scaling_analysis.png`.

### Phân tích bổ sung Stacking Ensemble & Kiểm toán OOF (chỉ trên `X_train`, `0%` Test)

- **Kiến trúc baseline (không thay thế `.joblib` gốc):** `estimators = ['lr', 'rf', 'lgbm']`, `passthrough = False`, `Meta Learner = LogisticRegression(class_weight='balanced', C=1.0)`, tạo ma trận `Z_oof` bằng **inner 3-fold `StratifiedGroupKFold`** và đánh giá bằng **outer 5-fold `StratifiedGroupKFold`** (`0%` chồng lặp `X`, `0%` dùng dữ liệu in-sample).
- **Ablation Study 4 cấu hình (`A: LR+RF+LGBM`, `B: RF+LGBM`, `C: LR+LGBM`, `D: LR+RF`):**
  - *Early Stage UCI (`416` mẫu Train):* `A` có `AUC` cao nhất (`0.9782`), nhưng **`D (LR+RF)`** đạt `F1` (`0.9350`), `F2` (`0.9291`) và `Recall` (`0.9261`) cao nhất; `C` nhanh nhất (`1.63s`).
  - *CDC BRFSS 2015 (`56.552` mẫu Train):* **`C (LR+LGBM)`** đạt `AUC = 0.8304` ngang `A` (`Δ = 0.0000`) và nhanh hơn `2.5×` (`5.27s` vs `13.23s`); **`B (RF+LGBM)`** đạt `F1/F2/Recall` cao nhất; bỏ `LGBM` (`D`) làm `AUC` giảm mạnh nhất (`−0.0029`).
- **Meta Learner & Đa cộng tuyến:** Tương quan dự đoán `Base Learner` rất cao (UCI `corr(rf, lgbm) = 0.9948`; CDC `corr = 0.9607–0.9742`) → **không diễn giải `coef_` thành phần trăm đóng góp**.
- **Kiểm toán OOF:** `10/10` outer folds & `30/30` inner folds đạt `group_overlap = 0`, `x_overlap = 0`, mỗi mẫu `outer-train` nhận đúng `1` dự đoán OOF hợp lệ (`missing = 0`, `invalid = 0`).
- **Sản phẩm bổ sung:** `src/stacking_analysis.py`, `results/tables/stacking_ablation_*.csv`, `results/tables/stacking_oof_audit.csv`, `results/tables/stacking_meta_learner_analysis.json`, `results/charts/stacking_ablation_comparison.png`, `results/charts/stacking_architecture_diagram.png`.

### Kiểm toán bổ sung Threshold, Probability Calibration & Bayes Prior Shift (`0%` Test)

- **Threshold Optimization (`src/calibration_threshold.py`):** Quét `τ ∈ [0.10, 0.90]` bước `0.01` trên OOF `X_train`; lọc `Specificity >= spec_floor` (`0.85` UCI / `0.60` CDC; ném `AssertionError` nếu tập khả thi rỗng); khi hòa `F2`, ưu tiên `F1-Score` rồi `Specificity`. Ngưỡng chính thức giữ nguyên (`UCI = 0.27`, `CDC = 0.38`).
- **Probability Calibration & Phát hiện kiểm toán:**
  - Cả 3 phương pháp (`Raw`, `Platt Scaling`, `Isotonic Regression`) được đánh giá **ngoài mẫu nghiêm ngặt** (inner 3-fold `StratifiedGroupKFold` fit calibrator, outer 5-fold đánh giá; `0` chồng lặp nhóm `X`).
  - **Không khẳng định `Raw` tốt nhất trên mọi chỉ số:** trên CDC, `Isotonic` đạt `ECE = 0.0027` thấp hơn `Raw (0.0056)`, nhưng `Raw` được giữ theo đúng quy tắc chọn đặt trước (`Brier gain >= 0.0010` và `AUC drop <= 0.0020`).
  - Biểu đồ gốc `calibration_curves_oof.png` dùng `strategy='quantile'` (`8` bin UCI / `10` bin CDC), khác `strategy='uniform'` (`10` bin) của `ECE` → đã bổ sung biểu đồ và bảng `uniform 10 bins` khớp 1-1 với `ECE`.
- **Mô phỏng Bayes Prior Shift (CDC `50/50`):** Tích hợp trực tiếp trong Tab 4 → Mục 7C (giả định *Label Shift* $P(X\mid Y)$ không đổi; `π_pop` chỉ là giả định mô phỏng, không thay thế phân loại chính thức).
- **Sản phẩm bổ sung:** `src/calibration_threshold_audit.py`, `results/tables/calibration_reliability_bins_oof.csv`, `results/tables/calibration_audit_folds.csv`, `results/charts/calibration_reliability_and_bins_oof.png`.

### Đánh giá bổ sung: Group Bootstrap 95% CI & Phân tích sai sót FN/FP

- **Group Bootstrap (`2.000` lần, `seed = 42`, lấy mẫu có hoàn lại theo nhóm vector `X` — KHÔNG phải ID bệnh nhân):**
  - *Early Stage UCI (`49` nhóm `X`, `τ* = 0.27`):* `Acc = 0.8462 [0.7070, 0.9500]`, `Recall = 0.9688 [0.9123, 1.0000]`, **`Specificity = 0.6500 [0.2000, 0.9048]`** (`width = 0.7048`!), `AUC = 0.9426 [0.8229, 0.9913]`.
  - *CDC BRFSS 2015 (`13.739` nhóm `X`, `τ* = 0.38`):* `Acc = 0.7438 [0.7366, 0.7507]`, `Recall = 0.8885 [0.8815, 0.8959]`, `Specificity = 0.5990 [0.5870, 0.6109]`, `AUC = 0.8318 [0.8253, 0.8384]`.
- **Phân tích theo nhóm phụ (`subgroup_bootstrap_ci95.csv`):** Bổ sung CI 95% cho Recall/Specificity, đánh dấu CI rộng (`> 0.20`) và suy biến (nhóm nữ UCI `N = 4`, `0/4` âm đúng → `[0.0000, 0.0000]`, `65/2.000` lần không hợp lệ).
- **Trình khám phá hồ sơ FN/FP (`app.py` Tab 5 → Mục 3):** Chọn từng hồ sơ sai (sắp xếp theo `|p − τ*|`), xem đặc trưng và đóng góp Exact TreeSHAP kèm kiểm chứng cộng tính (`|Δ| < 1e-5`); KHÔNG dùng để chọn lại ngưỡng hay tinh chỉnh mô hình.
- **Sản phẩm bổ sung:** `src/evaluation_analysis.py`, `results/tables/bootstrap_ci95_overall.csv`, `results/tables/subgroup_bootstrap_ci95.csv`, `results/tables/subgroup_gap_summary.csv`, `results/charts/bootstrap_forest_plot_overall.png`, `results/charts/subgroup_bootstrap_ci95.png`.

### Nâng cấp Explainable AI & Demo ứng dụng (SHAP Waterfall, Permutation ±1 Std & So sánh A/B)

- **SHAP Waterfall Plot (`src/xai_demo_analysis.py`):** Tái sử dụng `compute_exact_treeshap()` (không cài thêm thư viện `shap`), hiển thị `Base Value`, Top 8 + nhóm **"Các đặc trưng còn lại"** (bảo toàn tổng cộng tính `|Δ| < 1e-5`), `Final log-odds` và `sigmoid`. Tích hợp ở cả **Tab 6 (`Dự đoán`)** và trình khám phá FN/FP (**Tab 5 → Mục 3**).
- **Permutation Importance (±1 Std, 15 lần xáo trộn — KHÔNG phải 95% CI):** Bảng so sánh thứ hạng `Mean |SHAP|` vs `Perm_AUC_Mean` (`xai_shap_vs_perm_rank_comparison.csv`, xác minh ánh xạ `1-1` `16/16` UCI, `21/21` CDC) và biểu đồ thanh sai số (`xai_perm_vs_shap_errorbars.png`). Giải thích trung thực các giá trị âm trên UCI (`Age −0.0051`, `Obesity −0.0018`, `partial paresis −0.0004`), `Std = 0` trên CDC và hiện tượng san sẻ tín hiệu giữa các đặc trưng tương quan (`HighBP` #2 SHAP → #4 Perm).
- **So sánh hai hồ sơ A vs B (`Tab 6`):** Cho phép sao chép/khôi phục A ↔ B, sửa đặc trưng hợp lệ theo schema, hiển thị `Δp` (đpt), nhãn bằng xác suất gốc **chưa làm tròn**, 2 biểu đồ Waterfall và bảng `ΔSHAP (B−A)`. Chỉ là mô phỏng độ nhạy đầu ra, không chứng minh nhân quả hay hiệu quả điều trị.

---

## 11. Hạn chế khoa học của dự án
1. **Test Set Reuse Disclosure (Tập Test nội bộ):** Đây là **tập Test nội bộ tách theo nhóm `X` (20%)**, không phải kiểm định ngoài (*External Validation*) hay kiểm định lâm sàng. Dù mọi bước chọn mô hình chính thức, siêu tham số, calibration và ngưỡng `τ*` đều khóa `100%` trên `X_train`, tập Test này từng được xem kết quả 8 mô hình baseline ở giai đoạn đầu nên không còn là tập Test mù tuyệt đối.
2. **Early Stage UCI & Quy ước cảnh báo cỡ mẫu:** Cỡ mẫu nhỏ (`520` dòng / `251` nhóm `X`; Test `104` dòng / `49` nhóm nên phương sai lớn), thu thập đơn trung tâm tại bệnh viện chuyên khoa Bangladesh với thiên lệch nữ giới (`90,1%` nữ dương tính $\rightarrow$ **`Specificity` nữ giới trên tập Test nội bộ là `0,0000` (`TN=0, FP=4`, mẫu số `N=4 < 30`)**). Trong bảng bổ sung `results/tables/subgroup_analysis_descriptive_stats.csv`, nhóm cảnh báo cỡ mẫu theo **quy ước phân tích nội bộ** (`n < 40`, `P < 30`, `N < 30` — không phải tiêu chuẩn lâm sàng) và hiển thị `N/A` nếu mẫu số bằng `0`.
3. **CDC BRFSS 2015:** Sử dụng đủ 100% `70.692` bản ghi khảo sát tự khai Mỹ năm 2015 (`408` nhóm xung đột nhãn, `260` giá trị `BMI > 60`), nhãn `1` gộp tiền tiểu đường + tiểu đường, cân bằng `50/50` gây Prior Shift (mốc `14%` trong biểu đồ Bayes Prior Shift chỉ là giả định minh họa dưới giả định *Label Shift* thuần túy $P_{\text{pop}}(x|y)=P_{\text{train}}(x|y)$), chứa các biến hành vi/kinh tế Mỹ (`CholCheck`, `Income`, `HvyAlcoholConsump`), và tại `τ* = 0.38` có chênh lệch theo tuổi (`18–44 tuổi`: `Recall 61,10%`; `≥ 75 tuổi`: `Specificity 30,94%`).
4. **Hậu quả `False Positive` & Chưa kiểm định lâm sàng:** `False Positive` không phải cảnh báo vô hại (gây lo âu, chi phí xét nghiệm và tải y tế); hệ thống **chưa được kiểm định lâm sàng** và cần *Nested Repeated GroupCV* (UCI) cùng *External / Prospective Validation Cohort* tại Việt Nam (có chuẩn vàng `HbA1c/FPG`) trước khi xem xét triển khai thực tế.
