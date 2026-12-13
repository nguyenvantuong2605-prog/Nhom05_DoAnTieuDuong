# BỘ 3 — TỔNG HỢP ĐÓNG GÓP CHUYÊN MÔN CỦA LƯƠNG BÁC TÙNG (MSSV: 2001240541)

> **Lưu ý:** Tài liệu này là **bản đồ kiến thức kỹ thuật bám sát source code thực tế** của dự án `DoAn_DuDoanTieuDuong_V2` (Nhóm 05 – HUIT), không phải kịch bản học thuộc. Toàn bộ các nâng cấp bổ sung tuân thủ nguyên tắc: **không thay đổi 2 dataset, không huấn luyện lại 8 mô hình gốc, không đổi 2 mô hình `XGBoost (Tuned)` chính thức, không đổi ngưỡng `UCI = 0.27` / `CDC = 0.38`, và không dùng tập Test để chọn mô hình/ngưỡng.**

---

## 1. Phạm vi phân công chính thức (Bộ 3)
SVM Linear • Stacking Ensemble • Out-of-Fold (OOF) • Threshold Optimization • Probability Calibration • Kết quả đánh giá cuối cùng • SHAP • Permutation Importance • Phân tích sai sót và thiên lệch • Demo ứng dụng • Hạn chế và hướng phát triển • Kết luận.

---

## 2. Tổng hợp các chức năng trước và sau khi nâng cấp (Nhiệm vụ 1 → 6)

| Nhiệm vụ | Trước nâng cấp | Nội dung nâng cấp | File / Hàm chính | Kết quả thực tế nổi bật |
| :--- | :--- | :--- | :--- | :--- |
| **NV 1** | Cảnh báo cỡ mẫu chỉ xét `n < 40`; thuật ngữ `"Test độc lập"`; vùng màu hiển thị thiếu giải thích; chưa có bảng `OOF vs Test Spec`. | Tách cảnh báo theo `n < 40`, `P < 30`, `N < 30` (trả `N/A` khi mẫu số = 0); chuẩn hóa `"Test nội bộ tách theo nhóm X"`; làm rõ `low_upper = max(10%, τ − 12%)` chỉ để minh họa; xuất bảng chênh lệch `Specificity OOF vs Test`. | `src/explainability_errors.py` (`_evaluate_subgroup_row`, `export_descriptive_supplements`), `app.py` (Tab 4/5/6) | UCI `Nữ` (`n=43, N=4`) & `Nam` (`n=61, P=25`) được cảnh báo đúng. Spec `OOF → Test`: UCI `86.88% → 65.00%` (`−21.88 đpt`), CDC `60.32% → 59.90%` (`−0.42 đpt`). |
| **NV 2** | `LinearSVC(C=1.0)` cố định, chưa có phân tích độ nhạy `C` và chưa trích xuất tham số Platt Scaling thực tế. | Quét `C ∈ {0.01, 0.1, 1, 10, 100}` trên 5-fold GroupCV (`X_train`, `0%` Test); trích xuất `(a_, b_, n_iter_)` từ 3 `_SigmoidCalibration` theo fold; vẽ OOF Calibration Curve & minh họa 1 hồ sơ Train thực tế. | `src/svm_analysis.py` (`run_c_sensitivity_for_dataset`, `extract_platt_details`) | `0` cảnh báo hội tụ. UCI: `C=1.0` không tối ưu (`AUC=0.9594`); `C=0.01` cao nhất (`0.9704`, `Gap=+0.0079`), `C=0.10` cao `F1` nhất (`0.9275`). CDC ổn định (`AUC=0.8240–0.8241`, `Gap=+0.0004`). |
| **NV 3** | Chỉ có 1 cấu hình Stacking `A (LR+RF+LGBM)`, chưa phân tích Meta Learner hay kiểm toán chi tiết inner/outer OOF. | Ablation Study 4 cấu hình (`A, B, C, D`) trên cùng 5-fold outer / 3-fold inner (`0%` Test); trích `coef_`, `intercept_`, tương quan dự đoán Base Learner; kiểm toán toàn bộ 40 fold (10 outer + 30 inner). | `src/stacking_analysis.py` (`run_ablation_and_oof_audit`, `analyze_saved_meta_learner`) | UCI: `D (LR+RF)` cao nhất `F1` (`0.9350`)/`F2` (`0.9291`)/`Recall` (`0.9261`). CDC: `C (LR+LGBM)` ngang `AUC` với `A` (`0.8304`) nhưng nhanh hơn `2.5×`. Đa cộng tuyến rất mạnh (`UCI corr(rf,lgbm)=0.9948`). Tính tay Meta Learner khớp `|Δ| = 1.11e-16`. |
| **NV 4 & 4.1** | Có ngưỡng chốt và bảng Calibration nhưng thiếu UI tương tác, thiếu biểu đồ `uniform 10 bins` khớp ECE, hàm Bayes chưa chặn đầu vào ngoài miền. | Tab 4 → Mục 7A (slider `τ ∈ [0.10, 0.90]` trên OOF + reset), 7B (kiểm toán Calibration + `uniform 10 bins` Reliability Diagram & phân bố mẫu), 7C (mô phỏng `Bayes Prior Shift` CDC); bổ sung kiểm soát đầu vào chặt (`ValueError`) cho `bayes_prior_shift_prob()`. | `src/calibration_threshold.py` (`bayes_prior_shift_prob`), `src/calibration_threshold_audit.py` | Phát hiện trung thực: CDC `Isotonic ECE = 0.0027 < Raw 0.0056` nhưng `Raw` giữ theo quy tắc `Brier gain ≥ 0.0010`; `calibration_curves_oof.png` gốc dùng `quantile` khác `uniform` của ECE. Bayes chặn 100% ca sai (`complex`, `NaN`, `±inf`, `0/1` prior, ngoài `[0,1]`). |
| **NV 5** | Chỉ có giá trị điểm trên tập Test nội bộ; chưa có CI 95%, chưa có công cụ xem từng hồ sơ FN/FP. | Group Bootstrap `2.000` lần (`seed=42`) theo nhóm vector `X` cho tổng thể & từng nhóm tuổi/giới tính; trình khám phá hồ sơ FN/FP gần ngưỡng kèm Exact TreeSHAP (`Tab 5 → Mục 3`). | `src/evaluation_analysis.py` (`group_bootstrap_overall`, `group_bootstrap_subgroups`) | Khớp 100% Confusion Matrix gốc. UCI `Specificity` CI 95% **`[0.2000, 0.9048]`** (`width = 0.7048`); CDC **`[0.5870, 0.6109]`** (`width = 0.0239`). Nhóm nữ UCI (`N=4`) suy biến `[0.0, 0.0]`, `65/2.000` lần không hợp lệ. |
| **NV 6** | Chỉ có thanh bar Top 6 đơn giản; chưa có Waterfall bảo toàn tổng, chưa có biểu đồ `±1 Std` Permutation vs SHAP rank, chưa có so sánh A/B. | SHAP Waterfall Plot (Top 8 + gộp các cột còn lại bảo toàn tổng log-odds) ở Tab 5 & Tab 6; biểu đồ `Perm ±1 Std` & bảng so sánh thứ hạng; mô phỏng so sánh hai hồ sơ A vs B (sao chép, khôi phục, `Δp`, `ΔSHAP`). | `src/xai_demo_analysis.py` (`build_waterfall_data`, `plot_shap_waterfall`, `compare_two_profiles`) | Sai số tái tạo `sigmoid` `≤ 1.50e-07`. Gắn nhãn đúng `3` giá trị Perm âm (UCI) và `5` cột `Std = 0` (CDC). Đảm bảo nhãn dùng xác suất chưa làm tròn. |

---

## 3. Bản đồ kiến thức cốt lõi khi giảng viên vấn đáp

1. **Tại sao `Calibration` và `Threshold` là 2 bước tách biệt?**
   - *Calibration* (đo bằng `Brier Score`, `LogLoss`, `ECE`) chỉnh độ chuẩn của con số xác suất `p`, **không phụ thuộc ngưỡng `τ`**.
   - *Threshold Optimization* chọn điểm cắt `τ*` để đổi giữa bỏ sót (`FN`) và báo giả (`FP`) dựa trên `F2-Score` có ràng buộc sàn `Specificity` trên OOF `X_train`.
2. **Tại sao `C = 1.0` không thắng trên UCI nhưng CDC lại phẳng?**
   - `C` càng nhỏ → phạt L2 càng mạnh → biên rộng, giảm overfitting. Trên UCI (`416` mẫu Train), `C = 0.01–0.10` tổng quát hóa tốt hơn `C = 1.0`; trên CDC (`56.552` mẫu / `21` cột), tỷ lệ `n/d` rất lớn nên bài toán tuyến tính ổn định trên toàn dải `C`.
3. **Tại sao `CalibratedClassifierCV` của SVM không chỉ có 1 đường sigmoid?**
   - Với `cv = inner_cv_splits` (3 fold) và `ensemble='auto'`, scikit-learn fit **3 bộ `(preprocessor + LinearSVC + _SigmoidCalibration)` độc lập** và trả về **trung bình cộng của 3 xác suất sigmoid**.
4. **Tại sao không được diễn giải `coef_` của Meta Learner Stacking thành % đóng góp?**
   - Vì xác suất của 3 Base Learner có **đa cộng tuyến rất cao** (`UCI corr(rf, lgbm) = 0.9948`, `CDC corr = 0.9607–0.9742`) và hàm `sigmoid` là phi tuyến.
5. **Tại sao dùng Group Bootstrap theo nhóm vector `X` thay vì Bootstrap từng dòng?**
   - Để giữ nguyên cấu trúc các bản ghi trùng vector đặc trưng `X` trong tập dữ liệu (tránh đánh giá quá lạc quan độ hẹp của khoảng tin cậy). Lưu ý nhóm `X` **không phải mã định danh bệnh nhân**.
6. **Tại sao không được kết luận SHAP chứng minh nhân quả?**
   - Exact TreeSHAP phân rã **đầu ra log-odds của mô hình** theo tương quan thống kê trên dữ liệu quan sát cắt ngang; nó không chứng minh cơ chế sinh bệnh hay hiệu quả can thiệp.

---

## 4. Hạn chế còn tồn tại
- Tập dữ liệu **Early Stage UCI** nhỏ (`520` dòng; Test `49` nhóm `X`, nhóm nữ Test chỉ có `N = 4` mẫu âm) nên khoảng tin cậy rất rộng và Bootstrap có thể suy biến.
- Cả hai dataset đều là dữ liệu cắt ngang (*cross-sectional*) và tập đánh giá là **Test nội bộ tách theo nhóm `X`** (có lịch sử *Test Set Reuse*), **chưa có kiểm định ngoài (*External Validation*) hay kiểm định lâm sàng**.
- Giả định *Label Shift* của `Bayes Prior Shift` chưa được kiểm chứng trên quần thể Việt Nam thực tế.
