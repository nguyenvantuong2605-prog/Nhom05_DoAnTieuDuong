"""
Phần 4A: Thiết kế Pipeline tiền xử lý chuẩn (SimpleImputer + tách rõ biến số/nhị phân/phân loại)
và chuẩn hóa đầu vào suy luận (Train-Inference Parity).
Đảm bảo toàn bộ bước fit chỉ diễn ra trên X_train (kể cả bên trong từng fold CV).
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CDC_BIN_COLS,
    CDC_FEATURES,
    CDC_NUM_COLS,
    EARLY_STAGE_CAT_COLS,
    EARLY_STAGE_FEATURES,
    EARLY_STAGE_NUM_COLS,
)

# Khóa cố định thứ tự danh mục OHE (khớp 100% tập huấn luyện UCI) để tránh lệch mã hóa giữa các fold
# và từ chối danh mục lạ thay vì âm thầm ép về 0 (nhầm thành Female/No).
EARLY_STAGE_OHE_CATEGORIES = [["Female", "Male"]] + [["No", "Yes"]] * (len(EARLY_STAGE_CAT_COLS) - 1)


def prepare_early_stage_inference_df(data: dict | pd.DataFrame) -> pd.DataFrame:
    """
    Chuẩn hóa dữ liệu đầu vào lúc suy luận cho Kịch bản 1 (Early Stage UCI)
    giống hệt quy trình làm sạch lúc huấn luyện:
    - Kiểm tra đủ 16 cột đặc trưng bắt buộc.
    - Xóa khoảng trắng thừa và chuẩn hóa hoa/thường ('male' -> 'Male', ' yes ' -> 'Yes').
    - Sắp xếp đúng thứ tự cột chuẩn EARLY_STAGE_FEATURES.
    """
    df = pd.DataFrame([data]) if isinstance(data, dict) else data.copy()
    missing_cols = [c for c in EARLY_STAGE_FEATURES if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Thiếu cột đầu vào Early Stage UCI: {missing_cols}")

    df = df[EARLY_STAGE_FEATURES].copy()
    df["Age"] = pd.to_numeric(df["Age"], errors="raise")
    for col in EARLY_STAGE_CAT_COLS:
        cleaned = df[col].astype("string").str.strip()
        if col == "Gender":
            cleaned = cleaned.str.title()
            valid = {"Male", "Female"}
        else:
            cleaned = cleaned.str.title()
            valid = {"Yes", "No"}
        bad_vals = set(cleaned.dropna().unique()) - valid
        if bad_vals:
            raise ValueError(f"Giá trị không hợp lệ ở cột '{col}': {sorted(bad_vals)}")
        df[col] = cleaned
    return df


def prepare_cdc_inference_df(data: dict | pd.DataFrame) -> pd.DataFrame:
    """
    Chuẩn hóa dữ liệu đầu vào lúc suy luận cho Kịch bản 2 (CDC BRFSS 2015)
    giống hệt quy trình huấn luyện:
    - Kiểm tra đủ 21 cột đặc trưng bắt buộc.
    - Ép kiểu số chuẩn (giữ nguyên giá trị hợp lệ, không âm thầm đảo cột).
    - Sắp xếp đúng thứ tự cột chuẩn CDC_FEATURES (7 cột số/thứ bậc + 14 cột nhị phân 0/1).
    """
    df = pd.DataFrame([data]) if isinstance(data, dict) else data.copy()
    missing_cols = [c for c in CDC_FEATURES if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Thiếu cột đầu vào CDC BRFSS 2015: {missing_cols}")

    df = df[CDC_FEATURES].copy()
    for col in CDC_NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="raise")
    for col in CDC_BIN_COLS:
        vals = pd.to_numeric(df[col], errors="raise")
        bad_vals = set(vals.dropna().unique()) - {0, 1}
        if bad_vals:
            raise ValueError(f"Giá trị nhị phân không hợp lệ ở cột '{col}': {sorted(bad_vals)}")
        df[col] = vals.astype("int64") if not vals.isna().any() else vals
    return df


def build_early_stage_preprocessor() -> ColumnTransformer:
    """
    Tiền xử lý Dataset 1 (Early Stage UCI - 16 đặc trưng):
    - 1 biến số (Age): SimpleImputer(median) + StandardScaler
    - 15 biến phân loại nhị phân (Gender + 14 triệu chứng):
      SimpleImputer(most_frequent) + OneHotEncoder(categories cố định, drop='first', handle_unknown='error')
    """
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                EARLY_STAGE_NUM_COLS,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "ohe",
                        OneHotEncoder(
                            categories=EARLY_STAGE_OHE_CATEGORIES,
                            drop="first",
                            sparse_output=False,
                            handle_unknown="error",
                        ),
                    ),
                ]),
                EARLY_STAGE_CAT_COLS,
            ),
        ]
    )


def build_cdc_preprocessor() -> ColumnTransformer:
    """
    Tiền xử lý Dataset 2 (CDC BRFSS 2015 - 21 đặc trưng tách rõ 2 nhánh):
    - 7 biến số/thứ bậc (BMI, GenHlth, MentHlth, PhysHlth, Age, Education, Income):
      SimpleImputer(median) + StandardScaler
    - 14 biến nhị phân 0/1 (HighBP, HighChol, ..., Sex):
      SimpleImputer(most_frequent), GIỮ NGUYÊN 0/1 (không ép StandardScaler)
    """
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                CDC_NUM_COLS,
            ),
            (
                "bin",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                ]),
                CDC_BIN_COLS,
            ),
        ]
    )
