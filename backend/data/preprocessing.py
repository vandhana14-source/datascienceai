from pathlib import Path
import hashlib
import json
import logging
import re

import numpy as np
import pandas as pd
from core.config import settings

from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    MinMaxScaler
)

logger = logging.getLogger(__name__)

DATASET_DIR = settings.STORAGE_DIR / "datasets"
PROCESSED_DIR = DATASET_DIR / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


class DataPreprocessor:

    def __init__(self):
        self.report = {}
        self.ml_pipeline = None
        self.feature_columns = []
        self.numeric_columns = []
        self.categorical_columns = []
        self.date_columns = []


    # =====================================================
    # STEP 1: DATASET INSPECTION
    # =====================================================

    def inspect_dataset(self, df):

        if df is None or df.empty:
            raise ValueError("Dataset is empty.")

        return {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": [str(c) for c in df.columns],
            "data_types": {
                str(c): str(t)
                for c, t in df.dtypes.items()
            },
            "missing_values": {
                str(c): int(v)
                for c, v in df.isna().sum().items()
            },
            "duplicate_rows": int(df.duplicated().sum()),
            "memory_usage_mb": round(
                df.memory_usage(deep=True).sum() / 1024**2,
                3
            ),
            "preview": df.head(5).to_dict(orient="records")
        }

    # =====================================================
    # STEP 2: MISSING VALUE DETECTION
    # =====================================================

    def detect_missing_values(self, df):

        if df is None or df.empty:
            raise ValueError("Dataset is empty.")

        missing_counts = df.isna().sum()

        columns = {}

        for column in df.columns:

            count = int(missing_counts[column])

            columns[str(column)] = {
                "missing_count": count,
                "missing_percentage": round(
                    count / len(df) * 100, 2
                ),
                "status": (
                    "missing_values_found"
                    if count > 0
                    else "complete"
                )
            }

        total = int(missing_counts.sum())

        return {
            "total_missing": total,
            "columns_with_missing": int(
                (missing_counts > 0).sum()
            ),
            "missing_percentage": round(
                total / (df.shape[0] * df.shape[1]) * 100,
                2
            ),
            "columns": columns
        }

    # =====================================================
    # STEP 2: MISSING VALUE HANDLING
    # =====================================================

    def handle_missing_values(
        self,
        df,
        strategy="auto"
    ):

        if df is None or df.empty:
            raise ValueError("Dataset is empty.")

        cleaned = df.copy()

        # Normalize missing values
        for column in cleaned.columns:

            if (
                pd.api.types.is_object_dtype(cleaned[column])
                or pd.api.types.is_string_dtype(cleaned[column])
            ):
                cleaned[column] = cleaned[column].astype(
                    object
                ).where(
                    cleaned[column].notna(),
                    np.nan
                )

        cleaned.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True
        )

        report = {
            "strategy": strategy,
            "columns_processed": {},
            "columns_skipped": []
        }

        for column in cleaned.columns:

            missing_count = int(
                cleaned[column].isna().sum()
            )

            if missing_count == 0:
                continue

            if cleaned[column].isna().all():

                report["columns_skipped"].append({
                    "column": str(column),
                    "reason": "Entire column is missing"
                })

                continue

            if strategy == "auto":

                if pd.api.types.is_numeric_dtype(
                    cleaned[column]
                ):
                    selected = "median"
                else:
                    selected = "most_frequent"

            else:
                selected = strategy

            if selected in ("median", "mean"):

                if not pd.api.types.is_numeric_dtype(
                    cleaned[column]
                ):
                    report["columns_skipped"].append({
                        "column": str(column),
                        "reason": "Numeric strategy on categorical column"
                    })
                    continue

            try:

                imputer = SimpleImputer(
                    strategy=selected,
                    missing_values=np.nan
                )

                values = imputer.fit_transform(
                    cleaned[[column]]
                )

                cleaned[column] = values.ravel()

                report["columns_processed"][str(column)] = {
                    "missing_values_filled": missing_count,
                    "strategy": selected
                }

            except Exception as error:

                report["columns_skipped"].append({
                    "column": str(column),
                    "error": str(error)
                })

        report["remaining_missing_values"] = int(
            cleaned.isna().sum().sum()
        )

        return cleaned, report

    # =====================================================
    # STEP 3: DUPLICATE DETECTION AND REMOVAL
    # =====================================================

    def remove_duplicates(self, df):

        before = len(df)

        duplicate_count = int(df.duplicated().sum())

        cleaned = df.drop_duplicates().reset_index(drop=True)

        return cleaned, {
            "duplicates_found": duplicate_count,
            "duplicates_removed": before - len(cleaned)
        }

    # =====================================================
    # STEP 4: DATA TYPE DETECTION AND CORRECTION
    # =====================================================

    def correct_data_types(self, df):

        cleaned = df.copy()

        report = {}

        for column in cleaned.columns:

            original = str(cleaned[column].dtype)

            if cleaned[column].dtype == "object":

                numeric = pd.to_numeric(
                    cleaned[column],
                    errors="coerce"
                )

                valid = cleaned[column].notna().sum()

                if valid > 0:

                    ratio = numeric.notna().sum() / valid

                    if ratio >= 0.90:
                        cleaned[column] = numeric

            new_type = str(cleaned[column].dtype)

            if original != new_type:

                report[str(column)] = {
                    "original_type": original,
                    "new_type": new_type
                }

        return cleaned, report

    # =====================================================
    # STEP 5: OUTLIER DETECTION
    # =====================================================

    def detect_outliers(self, df):

        results = {}

        numeric_columns = df.select_dtypes(
            include=np.number
        ).columns

        for column in numeric_columns:

            series = df[column].dropna()

            if len(series) < 4:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)

            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            count = int(
                ((series < lower) | (series > upper)).sum()
            )

            results[str(column)] = {
                "outlier_count": count,
                "lower_bound": float(lower),
                "upper_bound": float(upper)
            }

        return results

    # =====================================================
    # STEP 5: OUTLIER HANDLING
    # =====================================================

    def handle_outliers(self, df, method="clip"):

        if method not in ("clip", "none"):
            raise ValueError("Unsupported outlier method.")

        cleaned = df.copy()

        report = {}

        if method == "none":
            return cleaned, report

        for column in cleaned.select_dtypes(
            include=np.number
        ).columns:

            series = cleaned[column].dropna()

            if len(series) < 4:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)

            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            mask = (
                (cleaned[column] < lower) |
                (cleaned[column] > upper)
            )

            count = int(mask.sum())

            cleaned[column] = cleaned[column].clip(
                lower=lower,
                upper=upper
            )

            report[str(column)] = {
                "outliers_handled": count,
                "method": method,
                "lower_bound": float(lower),
                "upper_bound": float(upper)
            }

        return cleaned, report

    # =====================================================
    # STEP 6: CATEGORICAL ENCODING
    # =====================================================

    def encode_categorical(self, df):

        cleaned = df.copy()

        categorical = cleaned.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()

        encoded = pd.get_dummies(
            cleaned,
            columns=categorical,
            dtype=int
        )

        return encoded, {
            "original_categorical_columns": [
                str(c) for c in categorical
            ],
            "encoded_columns": [
                str(c) for c in encoded.columns
            ]
        }

    # =====================================================
    # STEP 7: NUMERICAL SCALING
    # =====================================================

    def scale_numerical(
        self,
        df,
        method="standard"
    ):

        if method not in ("standard", "minmax"):
            raise ValueError("Unsupported scaling method.")

        cleaned = df.copy()

        numeric = cleaned.select_dtypes(
            include=np.number
        ).columns.tolist()

        if method == "standard":
            scaler = StandardScaler()
        else:
            scaler = MinMaxScaler()

        if numeric:

            cleaned[numeric] = scaler.fit_transform(
                cleaned[numeric]
            )

        return cleaned, {
            "method": method,
            "scaled_columns": [str(c) for c in numeric]
        }

    # =====================================================
    # STEP 8: DATE AND TIME PREPROCESSING
    # =====================================================

    def process_datetime(self, df):

        cleaned = df.copy()

        report = {}

        for column in cleaned.select_dtypes(
            include=["object", "string"]
        ).columns:

            non_missing = cleaned[column].dropna()

            if non_missing.empty:
                continue

            # Only attempt parsing when values look date-like
            date_pattern = (
                r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}"
                r"|^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"
            )

            date_like_ratio = non_missing.astype(
                str
            ).str.match(
                date_pattern
            ).mean()

            if date_like_ratio < 0.90:
                continue

            converted = pd.to_datetime(
                cleaned[column],
                format="mixed",
                errors="coerce"
            )

            valid = cleaned[column].notna().sum()

            if valid == 0:
                continue

            conversion_ratio = (
                converted.notna().sum() / valid
            )

            if conversion_ratio >= 0.90:

                cleaned[column] = converted

                report[str(column)] = {
                    "converted": True,
                    "components": [
                        "year",
                        "month",
                        "day",
                        "dayofweek"
                    ]
                }

        for column in cleaned.select_dtypes(
            include=["datetime", "datetimetz"]
        ).columns:

            cleaned[f"{column}_year"] = cleaned[column].dt.year
            cleaned[f"{column}_month"] = cleaned[column].dt.month
            cleaned[f"{column}_day"] = cleaned[column].dt.day
            cleaned[f"{column}_dayofweek"] = (
                cleaned[column].dt.dayofweek
            )

            cleaned.drop(
                columns=[column],
                inplace=True
            )

        return cleaned, report

    # =====================================================
    # STEP 9: CONSTANT AND LOW INFORMATION COLUMNS
    # =====================================================

    def remove_low_information_columns(
        self,
        df,
        threshold=0.01,
        protected_columns=None
    ):

        cleaned = df.copy()

        protected = set(protected_columns or [])

        removed = []

        for column in cleaned.columns:

            if column in protected:
                continue

            unique_ratio = (
                cleaned[column].nunique(dropna=False) /
                max(len(cleaned), 1)
            )

            if cleaned[column].nunique(dropna=False) <= 1:

                removed.append({
                    "column": str(column),
                    "reason": "Constant column"
                })

            elif unique_ratio <= threshold:

                removed.append({
                    "column": str(column),
                    "reason": "Low information"
                })

        cleaned.drop(
            columns=[item["column"] for item in removed],
            inplace=True,
            errors="ignore"
        )

        return cleaned, removed

    # =====================================================
    # STEP 10: SAFE USER-SPECIFIC DATASET STORAGE
    # =====================================================

    def save_processed_dataset(
        self,
        df,
        filename,
        user_email=None
    ):

        safe_name = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            Path(filename).stem
        )[:100]

        if not safe_name:
            safe_name = "dataset"

        # ---------------------------------
        # USER-SPECIFIC STORAGE DIRECTORY
        # ---------------------------------

        if user_email:

            if not isinstance(user_email, str):
                raise ValueError("Invalid user email.")

            normalized_email = user_email.strip().lower()

            if not normalized_email:
                raise ValueError("Invalid user email.")

            user_hash = hashlib.sha256(
                normalized_email.encode("utf-8")
            ).hexdigest()

            output_dir = (
                PROCESSED_DIR /
                "users" /
                user_hash
            )

        else:

            # Backward compatibility for existing
            # standalone preprocessing tests.
            output_dir = PROCESSED_DIR

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        output_dir = output_dir.resolve()

        if user_email:

            allowed_root = (
                PROCESSED_DIR /
                "users"
            ).resolve()

        else:

            allowed_root = PROCESSED_DIR.resolve()

        if not output_dir.is_relative_to(allowed_root):
            raise ValueError("Unsafe output directory.")

        output_path = (
            output_dir /
            f"{safe_name}_cleaned.csv"
        ).resolve()

        if not output_path.is_relative_to(output_dir):
            raise ValueError("Unsafe output path.")

        df.to_csv(
            output_path,
            index=False
        )

        return str(output_path)
    # =====================================================
    # STEP 11: QUALITY REPORT
    # =====================================================

    def generate_quality_report(self, original, processed):

        return {
            "original_shape": {
                "rows": int(original.shape[0]),
                "columns": int(original.shape[1])
            },
            "processed_shape": {
                "rows": int(processed.shape[0]),
                "columns": int(processed.shape[1])
            },
            "missing_values_before": int(
                original.isna().sum().sum()
            ),
            "missing_values_after": int(
                processed.isna().sum().sum()
            ),
            "duplicate_rows_before": int(
                original.duplicated().sum()
            ),
            "data_types_after": {
                str(c): str(t)
                for c, t in processed.dtypes.items()
            },
            "memory_usage_mb": round(
                processed.memory_usage(deep=True).sum()
                / 1024**2,
                3
            )
        }

    # =====================================================
    # STEP 12: LEAKAGE-SAFE ML PIPELINE
    # =====================================================

    def build_ml_pipeline(
        self,
        X_train,
        scaling="standard"
    ):

        numeric = X_train.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical = X_train.select_dtypes(
            include=["object", "category", "string", "bool"]
        ).columns.tolist()

        numeric_scaler = (
            StandardScaler()
            if scaling == "standard"
            else MinMaxScaler()
        )

        numeric_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                numeric_scaler
            )
        ])

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ])

        transformers = []

        if numeric:
            transformers.append(
                ("numeric", numeric_pipeline, numeric)
            )

        if categorical:
            transformers.append(
                ("categorical", categorical_pipeline, categorical)
            )

        if not transformers:
            raise ValueError("No supported feature columns found.")

        self.ml_pipeline = ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

        self.feature_columns = list(X_train.columns)
        self.numeric_columns = numeric
        self.categorical_columns = categorical

        return self.ml_pipeline

    def fit_transform_training_data(
        self,
        X_train,
        scaling="standard"
    ):

        pipeline = self.build_ml_pipeline(
            X_train,
            scaling
        )

        transformed = pipeline.fit_transform(X_train)

        return transformed

    def transform_test_data(self, X_test):

        if self.ml_pipeline is None:
            raise ValueError(
                "Training pipeline must be fitted first."
            )

        missing = set(self.feature_columns) - set(X_test.columns)

        if missing:
            raise ValueError(
                f"Missing test features: {sorted(missing)}"
            )

        X_test = X_test[self.feature_columns]

        return self.ml_pipeline.transform(X_test)

    # =====================================================
    # COMPLETE PREPROCESSING WORKFLOW
    # =====================================================

    def clean_dataset(self, df):

        if df is None or df.empty:
            raise ValueError("Dataset is empty.")

        cleaned = df.copy()

        original_shape = cleaned.shape

        cleaned = cleaned.loc[
            :, ~cleaned.columns.duplicated()
        ]

        cleaned.columns = [
            str(c).strip().replace(" ", "_").lower()
            for c in cleaned.columns
        ]

        if cleaned.columns.duplicated().any():
            raise ValueError(
                "Column names became duplicated after normalization."
            )

        cleaned.replace(
            ["", "NA", "N/A", "null", "NULL", "None"],
            np.nan,
            inplace=True
        )

        cleaned.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True
        )

        cleaned.dropna(
            axis=0,
            how="all",
            inplace=True
        )

        cleaned.dropna(
            axis=1,
            how="all",
            inplace=True
        )

        cleaned, duplicate_report = self.remove_duplicates(
            cleaned
        )

        cleaned, type_report = self.correct_data_types(
            cleaned
        )

        self.report = {
            "original_rows": int(original_shape[0]),
            "original_columns": int(original_shape[1]),
            "cleaned_rows": int(cleaned.shape[0]),
            "cleaned_columns": int(cleaned.shape[1]),
            "duplicates": duplicate_report,
            "data_type_corrections": type_report,
            "missing_values": self.detect_missing_values(cleaned)
        }

        return cleaned

    def preprocess(
        self,
        df,
        filename,
        impute=True,
        outlier_method="clip",
        remove_low_information=False,
        user_email=None
    ):

        if df is None or df.empty:
            raise ValueError("Dataset is empty.")

        original = df.copy()

        # Step 1: Inspection
        inspection = self.inspect_dataset(original)

        # Step 2-4: Basic cleaning
        cleaned = self.clean_dataset(original)

        # Step 2: Missing values
        missing_report = self.detect_missing_values(cleaned)

        if impute:
            cleaned, imputation_report = (
                self.handle_missing_values(cleaned)
            )
        else:
            imputation_report = {
                "skipped": True,
                "reason": "Imputation disabled"
            }

        # Step 5: Outlier detection and handling
        outlier_detection = self.detect_outliers(cleaned)

        if outlier_method != "none":
            cleaned, outlier_report = self.handle_outliers(
                cleaned,
                method=outlier_method
            )
        else:
            outlier_report = {}

        # Step 8: Date/time
        cleaned, datetime_report = self.process_datetime(
            cleaned
        )

        # Step 9: Low-information columns
        if remove_low_information:
            cleaned, removed_columns = (
                self.remove_low_information_columns(cleaned)
            )
        else:
            removed_columns = []

        # Step 10: Save
        output_path = self.save_processed_dataset(
            cleaned,
            filename,
            user_email=user_email
        )

        # Step 11: Quality report
        quality_report = self.generate_quality_report(
            original,
            cleaned
        )

        self.report.update({
            "inspection": inspection,
            "missing_values": missing_report,
            "imputation": imputation_report,
            "outlier_detection": outlier_detection,
            "outlier_handling": outlier_report,
            "datetime_processing": datetime_report,
            "removed_columns": removed_columns,
            "quality": quality_report,
            "saved_file": output_path,
            "remaining_missing_values": int(
                cleaned.isna().sum().sum()
            )
        })

        logger.info("Dataset preprocessing completed.")

        return {
            "status": "success",
            "message": "Dataset preprocessing completed.",
            "file_path": output_path,
            "rows": int(cleaned.shape[0]),
            "columns": int(cleaned.shape[1]),
            "report": self.report
        }


preprocessor = DataPreprocessor()