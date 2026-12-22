import re
import logging
from itertools import combinations

import numpy as np
import pandas as pd

from sklearn.feature_selection import (
    VarianceThreshold,
    mutual_info_classif,
    mutual_info_regression
)

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder


logger = logging.getLogger(__name__)


class FeatureEngineer:

    def __init__(
        self,
        correlation_threshold=0.95,
        variance_threshold=0.0,
        max_interactions=20,
        max_categories=100
    ):

        self.correlation_threshold = correlation_threshold
        self.variance_threshold = variance_threshold
        self.max_interactions = max_interactions
        self.max_categories = max_categories

        self.report = {}
        self.feature_scores = {}
        self.selected_features = []
        self.removed_features = []

    # =====================================================
    # 1. NORMALIZE COLUMN NAMES
    # =====================================================

    def normalize_name(self, name):

        name = str(name).lower().strip()
        name = re.sub(r"[^a-z0-9]+", "_", name)

        return name.strip("_")

    # =====================================================
    # 2. AUTOMATIC TARGET DETECTION
    # =====================================================

    def detect_target(self, df, prompt=""):

        if df.empty:
            raise ValueError("Dataset is empty.")

        prompt_lower = str(prompt).lower()

        columns = list(df.columns)

        normalized_columns = {
            column: self.normalize_name(column)
            for column in columns
        }

        patterns = [
            r"predict\s+(?:the\s+)?([a-zA-Z_ ]+?)(?:\s+using|\s+from|\.|,|$)",
            r"target\s+(?:column\s+)?(?:is\s+)?([a-zA-Z_ ]+?)(?:\.|,|$)",
            r"predicting\s+(?:the\s+)?([a-zA-Z_ ]+?)(?:\s+using|\s+from|\.|,|$)"
        ]

        for pattern in patterns:

            matches = re.findall(pattern, prompt_lower)

            for match in matches:

                requested = self.normalize_name(match)

                for column, normalized in normalized_columns.items():

                    if requested == normalized:

                        return str(column)

        strong_keywords = {

            "species": 120,
            "target": 110,
            "label": 105,
            "class": 100,
            "outcome": 100,
            "diagnosis": 100,
            "survived": 100,
            "survival": 95,
            "churn": 100,
            "fraud": 100,
            "approved": 95,
            "performance_index": 120,
            "final_score": 110,
            "final_grade": 110,
            "final_marks": 110,
            "exam_result": 105,
            "total_marks": 100,
            "sale_price": 100,
            "house_price": 100,
            "price": 75,
            "revenue": 85,
            "sales_amount": 100,
            "profit": 85

        }

        candidates = []

        for column in columns:

            name = normalized_columns[column]

            score = 0

            for keyword, weight in strong_keywords.items():

                if name == keyword:

                    score = max(score, weight)

                elif name.endswith("_" + keyword):

                    score = max(score, weight - 10)

            if df[column].isna().mean() > 0.5:
                score -= 30

            if df[column].nunique(dropna=True) <= 1:
                score -= 50

            if score > 0:

                candidates.append({
                    "column": column,
                    "score": score
                })

        if candidates:

            candidates.sort(
                key=lambda item: item["score"],
                reverse=True
            )

            return str(candidates[0]["column"])

        raise ValueError(
            "Target column could not be detected. "
            "Please specify the target column."
        )

      # =====================================================
    # 3. DETECT PROBLEM TYPE
    # =====================================================

    def detect_problem_type(self, target):

        target = target.dropna()

        if target.empty:
            raise ValueError(
                "Target column has no valid values."
            )

        if (
            pd.api.types.is_object_dtype(target)
            or isinstance(target.dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(target)
        ):
            return "classification"

        unique_values = target.nunique()
        total_values = len(target)

        unique_ratio = unique_values / total_values

        # Small-cardinality numerical targets
        # are generally classification targets.
        if unique_values <= 10 and unique_ratio <= 0.20:
            return "classification"

        if unique_values <= 20 and unique_ratio <= 0.05:
            return "classification"

        return "regression"
    # =====================================================
    # 4. REMOVE CONSTANT FEATURES
    # =====================================================

    def remove_constant_features(self, X):

        constant_columns = [

            column
            for column in X.columns

            if X[column].nunique(dropna=False) <= 1

        ]

        X = X.drop(
            columns=constant_columns
        )

        return X, constant_columns

    # =====================================================
    # 5. IDENTIFIER DETECTION
    # =====================================================

    def detect_identifier_columns(self, X):

        identifier_columns = []

        keywords = [
            "id",
            "index",
            "record_number",
            "serial_number"
        ]

        for column in X.columns:

            name = self.normalize_name(column)

            if (
                name in keywords
                or name.endswith("_id")
            ):

                identifier_columns.append(column)

        return identifier_columns

    # =====================================================
    # 6. DATA TYPE DETECTION
    # =====================================================

    def detect_feature_types(self, X):

        numerical = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical = X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        datetime_columns = X.select_dtypes(
            include=["datetime", "datetimetz"]
        ).columns.tolist()

        return {

            "numerical": numerical,

            "categorical": categorical,

            "datetime": datetime_columns

        }

    # =====================================================
    # 7. DATETIME FEATURE ENGINEERING
    # =====================================================

    def engineer_datetime_features(self, X):

        X = X.copy()

        datetime_report = {}

        for column in list(X.columns):

            series = X[column]

            if pd.api.types.is_datetime64_any_dtype(series):

                converted = series

            elif pd.api.types.is_object_dtype(series):

                name = self.normalize_name(column)

                date_keywords = [
                    "date",
                    "time",
                    "timestamp",
                    "datetime"
                ]

                if not any(
                    keyword in name
                    for keyword in date_keywords
                ):

                    continue

                converted = pd.to_datetime(
                    series,
                    errors="coerce",
                    format="mixed"
                )

                valid_ratio = converted.notna().mean()

                if valid_ratio < 0.5:
                    continue

            else:

                continue

            X[column] = converted

            components = []

            X[f"{column}_year"] = converted.dt.year
            X[f"{column}_month"] = converted.dt.month
            X[f"{column}_day"] = converted.dt.day
            X[f"{column}_dayofweek"] = converted.dt.dayofweek

            X[f"{column}_quarter"] = converted.dt.quarter

            components.extend([
                "year",
                "month",
                "day",
                "dayofweek",
                "quarter"
            ])

            # Cyclical month representation.

            X[f"{column}_month_sin"] = np.sin(
                2 * np.pi * converted.dt.month / 12
            )

            X[f"{column}_month_cos"] = np.cos(
                2 * np.pi * converted.dt.month / 12
            )

            components.extend([
                "month_sin",
                "month_cos"
            ])

            # Original datetime column is removed.

            X.drop(
                columns=[column],
                inplace=True
            )

            datetime_report[str(column)] = {
                "converted": True,
                "generated_features": components
            }

        return X, datetime_report

    # =====================================================
    # 8. NUMERICAL FEATURE ENGINEERING
    # =====================================================

    def engineer_numerical_features(self, X):

        X = X.copy()

        numerical_columns = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        numerical_report = {}

        for column in numerical_columns:

            series = pd.to_numeric(
                X[column],
                errors="coerce"
            )

            X[column] = series.replace(
                [np.inf, -np.inf],
                np.nan
            )

            numerical_report[str(column)] = {

                "missing_values": int(
                    X[column].isna().sum()
                ),

                "unique_values": int(
                    X[column].nunique()
                )

            }

            # Log transformation only for nonnegative,
            # strongly right-skewed numerical features.

            valid = X[column].dropna()

            if (
                len(valid) >= 5
                and (valid >= 0).all()
                and valid.skew() > 1
            ):

                new_column = f"{column}_log1p"

                X[new_column] = np.log1p(
                    X[column]
                )

                numerical_report[str(column)][
                    "log_transformation"
                ] = new_column

        return X, numerical_report

    # =====================================================
    # 9. CATEGORICAL FEATURE ANALYSIS
    # =====================================================

    def analyze_categorical_features(self, X):

        report = {}

        categorical_columns = X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        for column in categorical_columns:

            series = X[column]

            report[str(column)] = {

                "unique_values": int(
                    series.nunique(dropna=True)
                ),

                "missing_values": int(
                    series.isna().sum()
                ),

                "high_cardinality": bool(
                    series.nunique(dropna=True) > self.max_categories
                )

            }

        return report

    # =====================================================
    # 10. FEATURE INTERACTION GENERATION
    # =====================================================

    def generate_interactions(self, X):

        X = X.copy()

        numerical_columns = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        interaction_report = []

        pairs = list(
            combinations(numerical_columns, 2)
        )

        pairs = pairs[:self.max_interactions]

        for col1, col2 in pairs:

            new_column = (
                f"{self.normalize_name(col1)}_x_"
                f"{self.normalize_name(col2)}"
            )

            if new_column in X.columns:
                continue

            first = pd.to_numeric(
                X[col1],
                errors="coerce"
            )

            second = pd.to_numeric(
                X[col2],
                errors="coerce"
            )

            X[new_column] = first * second

            interaction_report.append(new_column)

        return X, interaction_report

    # =====================================================
    # 11. DETECT LEAKAGE CANDIDATES
    # =====================================================

    def detect_leakage_candidates(self, X, target_name):

        suspicious_keywords = [

            "final_result",
            "final_score",
            "final_grade",
            "total_marks",
            "overall_score",
            "outcome",
            "target",
            "result"

        ]

        leakage_candidates = []

        target_normalized = self.normalize_name(
            target_name
        )

        for column in X.columns:

            name = self.normalize_name(column)

            if name == target_normalized:
                continue

            if any(
                keyword in name
                for keyword in suspicious_keywords
            ):

                leakage_candidates.append(str(column))

        return leakage_candidates

    # =====================================================
    # 12. REMOVE HIGH CORRELATION FEATURES
    # =====================================================

    def remove_correlated_features(self, X):

        numerical = X.select_dtypes(
            include=["number"]
        )

        if numerical.shape[1] < 2:

            return X, []

        correlation = numerical.corr().abs()

        upper = correlation.where(
            np.triu(
                np.ones(correlation.shape),
                k=1
            ).astype(bool)
        )

        removed = []

        for column in upper.columns:

            if any(
                upper[column] > self.correlation_threshold
            ):

                removed.append(column)

        X = X.drop(
            columns=removed,
            errors="ignore"
        )

        return X, removed

    # =====================================================
    # 13. MULTICOLLINEARITY DETECTION
    # =====================================================

    def detect_multicollinearity(self, X):

        numerical = X.select_dtypes(
            include=["number"]
        )

        if numerical.shape[1] < 2:

            return []

        correlation = numerical.corr().abs()

        findings = []

        columns = correlation.columns.tolist()

        for i in range(len(columns)):

            for j in range(i + 1, len(columns)):

                value = correlation.iloc[i, j]

                if (
                    pd.notna(value)
                    and value >= self.correlation_threshold
                ):

                    findings.append({

                        "feature_1": str(columns[i]),

                        "feature_2": str(columns[j]),

                        "correlation": round(
                            float(value), 4
                        )

                    })

        return findings

    # =====================================================
    # 14. PREPARE FEATURES FOR SELECTION
    # =====================================================

    def prepare_for_selection(self, X):

        prepared = X.copy()

        numerical_columns = prepared.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_columns = prepared.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        if numerical_columns:

            prepared[numerical_columns] = (
                SimpleImputer(
                    strategy="median"
                ).fit_transform(
                    prepared[numerical_columns]
                )
            )

        if categorical_columns:

            categorical = prepared[
                categorical_columns
            ].astype("object")

            categorical = categorical.fillna(
                "__MISSING__"
            ).astype(str)

            encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            )

            prepared[categorical_columns] = (
                encoder.fit_transform(categorical)
            )

        prepared = prepared.replace(
            [np.inf, -np.inf],
            np.nan
        )

        return prepared.fillna(0)

    # =====================================================
    # 15. FEATURE IMPORTANCE RANKING
    # =====================================================

    def rank_feature_importance(
        self,
        X,
        y,
        problem_type
    ):

        if X.empty:

            return {}

        prepared = self.prepare_for_selection(X)

        if len(prepared) < 4:

            return {}

        try:

            if problem_type == "classification":

                scores = mutual_info_classif(
                    prepared,
                    y,
                    random_state=42
                )

            else:

                scores = mutual_info_regression(
                    prepared,
                    y,
                    random_state=42
                )

            importance = {

                str(column): round(
                    float(score), 6
                )

                for column, score in zip(
                    prepared.columns,
                    scores
                )

            }

            return dict(
                sorted(
                    importance.items(),
                    key=lambda item: item[1],
                    reverse=True
                )
            )

        except Exception as error:

            logger.warning(
                "Feature importance failed: %s",
                error
            )

            return {}

    # =====================================================
    # 16. VARIANCE-BASED FEATURE SELECTION
    # =====================================================

    def remove_low_variance_features(self, X):

        numerical = X.select_dtypes(
            include=["number"]
        )

        if numerical.empty:

            return X, []

        prepared = numerical.replace(
            [np.inf, -np.inf],
            np.nan
        )

        prepared = prepared.fillna(
            prepared.median()
        ).fillna(0)

        selector = VarianceThreshold(
            threshold=self.variance_threshold
        )

        try:

            selector.fit(prepared)

            selected = numerical.columns[
                selector.get_support()
            ].tolist()

            removed = [
                column
                for column in numerical.columns
                if column not in selected
            ]

            X = X.drop(
                columns=removed
            )

            return X, removed

        except ValueError:

            return X, []

    # =====================================================
    # 17. SELECT IMPORTANT FEATURES
    # =====================================================

    def select_features(
        self,
        X,
        y,
        problem_type,
        min_features=1
    ):

        if X.empty:
            raise ValueError(
                "No features available for selection."
            )

        importance = self.rank_feature_importance(
            X,
            y,
            problem_type
        )

        if not importance:

            return X, [], importance

        ranked = list(importance.keys())

        selected = [
            column
            for column in ranked
            if importance[column] > 0
        ]

        if len(selected) < min_features:

            selected = ranked[:min(
                min_features,
                len(ranked)
            )]

        if not selected:

            selected = ranked

        selected_X = X[selected].copy()

        removed = [
            column
            for column in X.columns
            if column not in selected
        ]

        return selected_X, removed, importance

    # =====================================================
    # 18. MAIN FEATURE ENGINEERING PIPELINE
    # =====================================================

    def engineer_features(
        self,
        df,
        target_name,
        generate_interactions=True,
        remove_correlated=True,
        select_important=True,
        min_features=1
    ):

        if df.empty:
            raise ValueError("Dataset is empty.")

        if target_name not in df.columns:

            raise ValueError(
                f"Target column '{target_name}' not found."
            )

        data = df.copy()

        # Remove invalid target rows.

        y = data[target_name].copy()

        valid_target = y.notna()

        X = data.drop(
            columns=[target_name]
        ).loc[valid_target].copy()

        y = y.loc[valid_target].copy()

        if X.empty:
            raise ValueError("No input features available.")

        # Problem type.

        problem_type = self.detect_problem_type(y)

        # Identifier detection.

        identifier_columns = (
            self.detect_identifier_columns(X)
        )

        X.drop(
            columns=identifier_columns,
            inplace=True,
            errors="ignore"
        )

        if X.empty:
            raise ValueError(
                "No usable features remain after identifier removal."
            )

        # Leakage candidates are reported, not silently removed.
        # They require domain validation before exclusion.

        leakage_candidates = (
            self.detect_leakage_candidates(
                X,
                target_name
            )
        )

        # Constant feature removal.

        X, constant_columns = (
            self.remove_constant_features(X)
        )

        if X.empty:
            raise ValueError(
                "All input features are constant."
            )

        # Datetime engineering.

        X, datetime_report = (
            self.engineer_datetime_features(X)
        )

        # Numerical feature engineering.

        X, numerical_report = (
            self.engineer_numerical_features(X)
        )

        # Categorical analysis.

        categorical_report = (
            self.analyze_categorical_features(X)
        )

        # Feature interactions.

        interaction_report = []

        if generate_interactions:

            X, interaction_report = (
                self.generate_interactions(X)
            )

        # Multicollinearity detection.

        multicollinearity = (
            self.detect_multicollinearity(X)
        )

        # Correlation-based removal.

        correlation_removed = []

        if remove_correlated:

            X, correlation_removed = (
                self.remove_correlated_features(X)
            )

        # Variance-based selection.

        X, low_variance_removed = (
            self.remove_low_variance_features(X)
        )

        if X.empty:
            raise ValueError(
                "No features remain after feature filtering."
            )

        # Feature importance and target-based selection.

        importance = {}

        importance_removed = []

        if select_important:

            X, importance_removed, importance = (
                self.select_features(
                    X,
                    y,
                    problem_type,
                    min_features=min_features
                )
            )

        # Final feature types.

        feature_types = self.detect_feature_types(X)

        # Removed feature summary.

        removed_features = list(dict.fromkeys(

            identifier_columns
            + constant_columns
            + correlation_removed
            + low_variance_removed
            + importance_removed

        ))

        self.selected_features = (
            X.columns.tolist()
        )

        self.removed_features = removed_features

        self.feature_scores = importance

        # Final report.

        self.report = {

            "status": "success",

            "target_column": str(target_name),

            "problem_type": problem_type,

            "sample_count": int(X.shape[0]),

            "original_feature_count": int(
                df.shape[1] - 1
            ),

            "final_feature_count": int(
                X.shape[1]
            ),

            "target_unique_values": int(
                y.nunique()
            ),

            "numerical_features": [
                str(c)
                for c in feature_types["numerical"]
            ],

            "categorical_features": [
                str(c)
                for c in feature_types["categorical"]
            ],

            "datetime_features": [
                str(c)
                for c in feature_types["datetime"]
            ],

            "datetime_engineering": datetime_report,

            "numerical_engineering": numerical_report,

            "categorical_analysis": categorical_report,

            "generated_interactions": interaction_report,

            "multicollinearity": multicollinearity,

            "removed_identifier_columns": [
                str(c) for c in identifier_columns
            ],

            "removed_constant_columns": [
                str(c) for c in constant_columns
            ],

            "removed_correlated_columns": [
                str(c) for c in correlation_removed
            ],

            "removed_low_variance_columns": [
                str(c) for c in low_variance_removed
            ],

            "removed_low_importance_columns": [
                str(c) for c in importance_removed
            ],

            "possible_leakage_columns": [
                str(c) for c in leakage_candidates
            ],

            "removed_features": [
                str(c) for c in removed_features
            ],

            "selected_features": [
                str(c) for c in self.selected_features
            ],

            "feature_importance": importance

        }

        logger.info(
            "Feature engineering completed: %s features selected",
            len(self.selected_features)
        )

        return {

            "X": X,

            "y": y,

            "report": self.report

        }


# =========================================================
# GLOBAL FEATURE ENGINEER INSTANCE
# =========================================================

feature_engineer = FeatureEngineer()
