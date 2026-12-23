import os
import re
import json
import logging
import hashlib
from pathlib import Path
from core.config import settings
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

try:
    import requests
except ImportError:
    requests = None



# ============================================================
# PROJECT CONFIGURATION
# ============================================================

REPORT_DIR = settings.STORAGE_DIR / "reports"
CHART_DIR = settings.STORAGE_DIR / "charts"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)


# ============================================================
# JSON SAFE CONVERSION
# ============================================================

def make_json_safe(value):

    if isinstance(value, dict):
        return {
            str(k): make_json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            make_json_safe(v)
            for v in value
        ]

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):

        if not np.isfinite(value):
            return None

        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()

    if value is None or value is pd.NA:
        return None

    if isinstance(value, (str, int, bool)):
        return value

    try:

        if pd.isna(value):
            return None

    except (TypeError, ValueError):
        pass

    return str(value)


# ============================================================
# EDA ENGINE
# ============================================================

class EDAEngine:

    def __init__(self):

        self.report_dir = REPORT_DIR
        self.chart_dir = CHART_DIR

        self.report_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.chart_dir.mkdir(
            parents=True,
            exist_ok=True
        )
            # ========================================================
    # USER-SPECIFIC EDA STORAGE
    # ========================================================

    def get_user_output_dir(self, base_dir, user_email=None):

        if not user_email:
            return base_dir

        if not isinstance(user_email, str):
            raise ValueError("Invalid user email.")

        normalized_email = user_email.strip().lower()

        if not normalized_email:
            raise ValueError("Invalid user email.")

        user_hash = hashlib.sha256(
            normalized_email.encode("utf-8")
        ).hexdigest()

        output_dir = (
            base_dir /
            "users" /
            user_hash
        ).resolve()

        allowed_root = (
            base_dir / "users"
        ).resolve()

        if not output_dir.is_relative_to(allowed_root):
            raise ValueError("Unsafe EDA storage path.")

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        return output_dir

    # ========================================================
    # STEP 1: DATASET OVERVIEW
    # ========================================================

    def inspect_dataset(self, df):

        if df is None or df.empty:
            raise ValueError("Dataset is empty.")

        return {

            "rows": int(df.shape[0]),

            "columns": int(df.shape[1]),

            "memory_usage_mb": round(
                df.memory_usage(deep=True).sum()
                / (1024 ** 2),
                3
            ),

            "column_names": [
                str(c) for c in df.columns
            ],

            "data_types": {
                str(c): str(df[c].dtype)
                for c in df.columns
            },

            "duplicate_rows": int(
                df.duplicated().sum()
            ),

            "numeric_columns": [
                str(c)
                for c in df.select_dtypes(
                    include=["number"]
                ).columns
            ],

            "categorical_columns": [
                str(c)
                for c in df.select_dtypes(
                    include=[
                        "object",
                        "category",
                        "bool",
                        "string"
                    ]
                ).columns
            ],

            "datetime_columns": [
                str(c)
                for c in df.select_dtypes(
                    include=["datetime"]
                ).columns
            ]
        }

    # ========================================================
    # STEP 2: STATISTICAL SUMMARY
    # ========================================================

    def statistical_summary(self, df):

        numeric = df.select_dtypes(
            include=["number"]
        )

        categorical = df.select_dtypes(
            include=[
                "object",
                "category",
                "bool",
                "string"
            ]
        )

        numerical_summary = {}

        for column in numeric.columns:

            series = numeric[column].dropna()

            if series.empty:
                continue

            numerical_summary[str(column)] = {

                "count": int(series.count()),

                "mean": float(series.mean()),

                "median": float(series.median()),

                "mode": (
                    float(series.mode().iloc[0])
                    if not series.mode().empty
                    else None
                ),

                "standard_deviation": (
                    float(series.std())
                    if len(series) > 1
                    else 0
                ),

                "variance": (
                    float(series.var())
                    if len(series) > 1
                    else 0
                ),

                "minimum": float(series.min()),

                "maximum": float(series.max()),

                "range": float(
                    series.max() - series.min()
                ),

                "q1": float(
                    series.quantile(0.25)
                ),

                "q2": float(
                    series.quantile(0.50)
                ),

                "q3": float(
                    series.quantile(0.75)
                ),

                "skewness": (
                    float(series.skew())
                    if len(series) > 2
                    else None
                ),

                "kurtosis": (
                    float(series.kurt())
                    if len(series) > 3
                    else None
                )
            }

        categorical_summary = {}

        for column in categorical.columns:

            series = categorical[column].dropna()

            counts = series.value_counts()

            categorical_summary[str(column)] = {

                "count": int(series.count()),

                "unique_values": int(
                    series.nunique()
                ),

                "most_frequent": (
                    str(counts.index[0])
                    if not counts.empty
                    else None
                ),

                "most_frequent_count": (
                    int(counts.iloc[0])
                    if not counts.empty
                    else 0
                ),

                "top_values": {
                    str(k): int(v)
                    for k, v in counts.head(10).items()
                }
            }

        return {

            "numerical": numerical_summary,

            "categorical": categorical_summary
        }

    # ========================================================
    # STEP 3: NUMERICAL AND CATEGORICAL ANALYSIS
    # ========================================================

    def analyze_column_types(self, df):

        result = {

            "numerical": {},

            "categorical": {},

            "datetime": {}
        }

        for column in df.columns:

            series = df[column]

            if pd.api.types.is_numeric_dtype(series):

                result["numerical"][str(column)] = {

                    "unique_values": int(
                        series.nunique()
                    ),

                    "missing_values": int(
                        series.isna().sum()
                    ),

                    "zero_values": int(
                        (series == 0).sum()
                    )
                }

            elif pd.api.types.is_datetime64_any_dtype(series):

                valid = series.dropna()

                result["datetime"][str(column)] = {

                    "missing_values": int(
                        series.isna().sum()
                    ),

                    "minimum_date": (
                        str(valid.min())
                        if not valid.empty
                        else None
                    ),

                    "maximum_date": (
                        str(valid.max())
                        if not valid.empty
                        else None
                    )
                }

            else:

                result["categorical"][str(column)] = {

                    "unique_values": int(
                        series.nunique()
                    ),

                    "missing_values": int(
                        series.isna().sum()
                    ),

                    "unique_ratio": round(
                        series.nunique() / len(df),
                        4
                    )
                }

        return result

    # ========================================================
    # STEP 4: MISSING VALUE ANALYSIS
    # ========================================================

    def analyze_missing_values(self, df):

        result = {}

        for column in df.columns:

            count = int(
                df[column].isna().sum()
            )

            percentage = (
                count / len(df)
            ) * 100

            result[str(column)] = {

                "missing_count": count,

                "missing_percentage": round(
                    percentage,
                    2
                ),

                "present_count": int(
                    len(df) - count
                ),

                "status": (
                    "missing"
                    if count > 0
                    else "complete"
                )
            }

        return result

    # ========================================================
    # STEP 5: CORRELATION ANALYSIS
    # ========================================================

    def analyze_correlations(self, df):

        numeric = df.select_dtypes(
            include=["number"]
        )

        if numeric.shape[1] < 2:

            return {

                "matrix": {},

                "strong_correlations": [],

                "message": (
                    "At least two numerical columns "
                    "are required for correlation analysis."
                )
            }

        corr = numeric.corr(
            method="pearson"
        )

        strong = []

        columns = list(corr.columns)

        for i, col1 in enumerate(columns):

            for col2 in columns[i + 1:]:

                value = corr.loc[col1, col2]

                if pd.notna(value) and abs(value) >= 0.80:

                    strong.append({

                        "column_1": str(col1),

                        "column_2": str(col2),

                        "correlation": round(
                            float(value),
                            4
                        ),

                        "relationship": (
                            "positive"
                            if value > 0
                            else "negative"
                        )
                    })

        return {

            "matrix": corr.round(4).to_dict(),

            "strong_correlations": strong,

            "method": "pearson"
        }

    # ========================================================
    # STEP 6: DISTRIBUTION ANALYSIS
    # ========================================================

    def analyze_distributions(self, df):

        distributions = {}

        numeric = df.select_dtypes(
            include=["number"]
        )

        for column in numeric.columns:

            series = numeric[column].dropna()

            if series.empty:
                continue

            counts, edges = np.histogram(
                series,
                bins=min(
                    20,
                    max(
                        1,
                        int(np.sqrt(len(series)))
                    )
                )
            )

            distributions[str(column)] = {

                "histogram": {

                    "bin_edges": [
                        float(x)
                        for x in edges
                    ],

                    "counts": [
                        int(x)
                        for x in counts
                    ]
                },

                "distribution": {

                    "mean": float(series.mean()),

                    "median": float(series.median()),

                    "skewness": (
                        float(series.skew())
                        if len(series) > 2
                        else None
                    ),

                    "standard_deviation": (
                        float(series.std())
                        if len(series) > 1
                        else 0
                    )
                }
            }

        return distributions

    # ========================================================
    # STEP 7: OUTLIER ANALYSIS
    # ========================================================

    def analyze_outliers(self, df):

        result = {}

        numeric = df.select_dtypes(
            include=["number"]
        )

        for column in numeric.columns:

            series = numeric[column].dropna()

            if len(series) < 4:
                continue

            q1 = series.quantile(0.25)

            q3 = series.quantile(0.75)

            iqr = q3 - q1

            lower = q1 - 1.5 * iqr

            upper = q3 + 1.5 * iqr

            outliers = series[
                (series < lower)
                | (series > upper)
            ]

            result[str(column)] = {

                "outlier_count": int(
                    len(outliers)
                ),

                "outlier_percentage": round(
                    len(outliers) / len(series) * 100,
                    2
                ),

                "lower_bound": float(lower),

                "upper_bound": float(upper),

                "outlier_values": [
                    float(x)
                    for x in outliers.head(100)
                ]
            }

        return result

    # ========================================================
    # STEP 8: TARGET VARIABLE ANALYSIS
    # ========================================================

    def analyze_target(self, df, target_column=None):

        if target_column is None:

            return {

                "available": False,

                "message": (
                    "No target column supplied. "
                    "Target analysis was skipped."
                )
            }

        if target_column not in df.columns:

            raise ValueError(
                f"Target column '{target_column}' "
                "does not exist in the dataset."
            )

        series = df[target_column]

        if series.isna().all():

            return {

                "available": True,

                "target_column": str(target_column),

                "error": "Target column contains only missing values."
            }

        if pd.api.types.is_numeric_dtype(series):

            unique_count = series.nunique()

            # Numeric targets with relatively few distinct
            # values may represent classification labels.
            is_classification = (
                unique_count <= 20
                and unique_count < len(series) * 0.20
            )

            task = (
                "classification"
                if is_classification
                else "regression"
            )

            result = {

                "available": True,

                "target_column": str(target_column),

                "task_type": task,

                "unique_values": int(unique_count),

                "missing_values": int(
                    series.isna().sum()
                )
            }

            if task == "classification":

                result["class_distribution"] = {
                    str(k): int(v)
                    for k, v in series.value_counts().items()
                }

            else:

                valid = series.dropna()

                result["statistics"] = {

                    "mean": float(valid.mean()),

                    "median": float(valid.median()),

                    "minimum": float(valid.min()),

                    "maximum": float(valid.max())
                }

            return result

        return {

            "available": True,

            "target_column": str(target_column),

            "task_type": "classification",

            "unique_values": int(
                series.nunique()
            ),

            "class_distribution": {

                str(k): int(v)
                for k, v in series.value_counts().items()
            },

            "missing_values": int(
                series.isna().sum()
            )
        }

     # ========================================================
    # STEP 9: AUTOMATED CHART GENERATION
    # ========================================================

    def generate_charts(
        self,
        df,
        dataset_name,
        target_column=None,
        user_email=None
    ):

        safe_name = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            Path(dataset_name).stem
        )[:80]

        charts = {}

        chart_output_dir = self.get_user_output_dir(
            self.chart_dir,
            user_email
        )

        numeric = df.select_dtypes(
            include=["number"]
        )

        categorical = df.select_dtypes(
            include=[
                "object",
                "category",
                "bool",
                "string"
            ]
        )

        def save_figure(fig, chart_name):

            path = chart_output_dir / (
                f"{safe_name}_{chart_name}.png"
            )

            fig.savefig(
                path,
                dpi=150,
                bbox_inches="tight"
            )

            plt.close(fig)

            return str(path)

        # Numerical distribution charts

        for column in numeric.columns:

            series = numeric[column].dropna()

            if series.empty:
                continue

            fig, ax = plt.subplots(
                figsize=(8, 5)
            )

            ax.hist(
                series,
                bins="auto",
                edgecolor="black"
            )

            ax.set_title(
                f"Distribution of {column}"
            )

            ax.set_xlabel(str(column))

            ax.set_ylabel("Frequency")

            charts[f"{column}_histogram"] = save_figure(
                fig,
                f"{column}_histogram"
            )

        # Categorical charts

        for column in categorical.columns:

            counts = df[column].value_counts().head(15)

            if counts.empty:
                continue

            fig, ax = plt.subplots(
                figsize=(9, 5)
            )

            counts.plot(
                kind="bar",
                ax=ax
            )

            ax.set_title(
                f"Category Distribution - {column}"
            )

            ax.set_xlabel(str(column))

            ax.set_ylabel("Count")

            plt.xticks(rotation=45, ha="right")

            charts[f"{column}_bar"] = save_figure(
                fig,
                f"{column}_bar"
            )

        # Correlation heatmap

        if numeric.shape[1] >= 2:

            corr = numeric.corr()

            fig, ax = plt.subplots(
                figsize=(9, 7)
            )

            image = ax.imshow(
                corr,
                cmap="coolwarm",
                vmin=-1,
                vmax=1
            )

            ax.set_xticks(
                range(len(corr.columns))
            )

            ax.set_yticks(
                range(len(corr.columns))
            )

            ax.set_xticklabels(
                corr.columns,
                rotation=45,
                ha="right"
            )

            ax.set_yticklabels(
                corr.columns
            )

            ax.set_title(
                "Correlation Heatmap"
            )

            fig.colorbar(
                image,
                ax=ax
            )

            charts["correlation_heatmap"] = save_figure(
                fig,
                "correlation_heatmap"
            )

        # Outlier boxplots

        if not numeric.empty:

            fig, ax = plt.subplots(
                figsize=(10, 6)
            )

            numeric.plot(
                kind="box",
                ax=ax
            )

            ax.set_title(
                "Numerical Outlier Analysis"
            )

            ax.tick_params(
                axis="x",
                rotation=45
            )

            charts["outlier_boxplot"] = save_figure(
                fig,
                "outlier_boxplot"
            )

        # Missing-value chart

        missing_counts = df.isna().sum()

        missing_counts = missing_counts[
            missing_counts > 0
        ]

        if not missing_counts.empty:

            fig, ax = plt.subplots(
                figsize=(9, 5)
            )

            missing_counts.plot(
                kind="bar",
                ax=ax
            )

            ax.set_title(
                "Missing Values by Column"
            )

            ax.set_ylabel("Missing Count")

            plt.xticks(rotation=45, ha="right")

            charts["missing_values"] = save_figure(
                fig,
                "missing_values"
            )

        # Target variable chart

        if (
            target_column is not None
            and target_column in df.columns
        ):

            series = df[target_column].dropna()

            if not series.empty:

                fig, ax = plt.subplots(
                    figsize=(8, 5)
                )

                if (
                    pd.api.types.is_numeric_dtype(series)
                    and series.nunique() > 20
                ):

                    ax.hist(
                        series,
                        bins="auto",
                        edgecolor="black"
                    )

                else:

                    series.value_counts().head(20).plot(
                        kind="bar",
                        ax=ax
                    )

                ax.set_title(
                    f"Target Analysis - {target_column}"
                )

                charts["target_analysis"] = save_figure(
                    fig,
                    "target_analysis"
                )

        return charts

    # ========================================================
    # STEP 10: RULE-BASED INSIGHTS
    # ========================================================

    def generate_rule_based_insights(
        self,
        report
    ):

        insights = []

        overview = report["overview"]

        insights.append({

            "type": "dataset_overview",

            "message": (
                f"The dataset contains "
                f"{overview['rows']} rows and "
                f"{overview['columns']} columns."
            )
        })

        # Missing-value insights

        for column, details in report["missing_values"].items():

            if details["missing_count"] > 0:

                insights.append({

                    "type": "missing_values",

                    "column": column,

                    "message": (
                        f"{details['missing_percentage']}% "
                        f"of values are missing in {column}."
                    )
                })

        # Correlation insights

        for item in report["correlation"]["strong_correlations"]:

            insights.append({

                "type": "strong_correlation",

                "column": item["column_1"],

                "message": (
                    f"{item['column_1']} and "
                    f"{item['column_2']} have a "
                    f"{item['relationship']} correlation "
                    f"of {item['correlation']}."
                )
            })

        # Outlier insights

        for column, details in report["outliers"].items():

            if details["outlier_count"] > 0:

                insights.append({

                    "type": "outliers",

                    "column": column,

                    "message": (
                        f"{details['outlier_count']} potential "
                        f"outliers detected in {column}."
                    )
                })

        # Constant columns

        for column, details in report["column_analysis"]["numerical"].items():

            if details["unique_values"] <= 1:

                insights.append({

                    "type": "constant_column",

                    "column": column,

                    "message": (
                        f"{column} contains no meaningful "
                        "variation because it has only one "
                        "unique value."
                    )
                })

        return insights

    # ========================================================
    # STEP 10: LOCAL OLLAMA AI INSIGHTS
    # ========================================================

    def generate_ai_insights(self, report):

        fallback = self.generate_rule_based_insights(
            report
        )

        if requests is None:

            return {

                "provider": "rule_based_fallback",

                "status": "fallback",

                "insights": fallback,

                "reason": "Requests package is unavailable."
            }

        ollama_url = os.getenv(
            "OLLAMA_URL",
            "http://127.0.0.1:11434"
        ).rstrip("/")

        model = os.getenv(
            "OLLAMA_MODEL",
            "qwen2.5-coder:7b"
        )

        # Send only compact factual results to the model.
        context = {

            "overview": report["overview"],

            "numeric_summary": report["statistical_summary"]["numerical"],

            "categorical_summary": report["statistical_summary"]["categorical"],

            "missing_values": report["missing_values"],

            "correlations": report["correlation"]["strong_correlations"],

            "outliers": report["outliers"],

            "target_analysis": report["target_analysis"]
        }

        prompt = f"""
You are an expert data scientist.

Analyze the following actual exploratory data analysis results.

Generate clear, accurate and useful insights.

Rules:
1. Only describe patterns supported by the supplied data.
2. Do not invent statistics.
3. Identify important data quality issues.
4. Explain important correlations without claiming causation.
5. Mention possible outlier problems.
6. Suggest useful next data science steps.
7. Return readable plain text.

EDA RESULTS:

{json.dumps(make_json_safe(context), indent=2)}

Generate the analysis.
"""

        try:

            response = requests.post(

                f"{ollama_url}/api/generate",

                json={

                    "model": model,

                    "prompt": prompt,

                    "stream": False,

                    "options": {
                        "temperature": 0.2
                    }
                },

                timeout=90
            )

            response.raise_for_status()

            result = response.json()

            ai_text = result.get(
                "response",
                ""
            ).strip()

            if not ai_text:

                raise ValueError(
                    "Ollama returned an empty response."
                )

            return {

                "provider": "ollama",

                "model": model,

                "status": "success",

                "insights": ai_text
            }

        except Exception as error:

            logger.warning(
                "AI insight generation failed: %s",
                error
            )

            return {

                "provider": "rule_based_fallback",

                "status": "fallback",

                "insights": fallback,

                "reason": str(error)
            }

      # ========================================================
    # STEP 11: REPORT STORAGE
    # ========================================================

    def save_report(
        self,
        report,
        dataset_name,
        user_email=None
    ):

        safe_name = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            Path(dataset_name).stem
        )[:80]

        report_output_dir = self.get_user_output_dir(
            self.report_dir,
            user_email
        )

        report_path = (
            report_output_dir
            / f"{safe_name}_eda.json"
        )

        safe_report = make_json_safe(
            report
        )

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                safe_report,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

        return str(report_path)

      # ========================================================
    # STEP 12: COMPLETE EDA PIPELINE
    # ========================================================

    def analyze(
        self,
        df: pd.DataFrame,
        dataset_name="dataset",
        target_column=None,
        generate_chart_files=True,
        generate_ai=True,
        user_email=None
    ):

        if df is None or df.empty:

            raise ValueError(
                "Cannot analyse an empty dataset."
            )

        if not df.columns.is_unique:

            raise ValueError(
                "Dataset contains duplicate column names. "
                "Resolve duplicate names before EDA."
            )

        # Remove unsupported infinite numerical values
        # from analytical calculations.

        analysis_df = df.copy()

        numeric_columns = analysis_df.select_dtypes(
            include=["number"]
        ).columns

        analysis_df[numeric_columns] = (
            analysis_df[numeric_columns]
            .replace(
                [np.inf, -np.inf],
                np.nan
            )
        )

        # STEP 1: DATASET OVERVIEW

        overview = self.inspect_dataset(
            analysis_df
        )

        # STEP 2: STATISTICAL SUMMARY

        statistics = self.statistical_summary(
            analysis_df
        )

        # STEP 3: COLUMN TYPE ANALYSIS

        column_analysis = self.analyze_column_types(
            analysis_df
        )

        # STEP 4: MISSING VALUE ANALYSIS

        missing = self.analyze_missing_values(
            analysis_df
        )

        # STEP 5: CORRELATION ANALYSIS

        correlation = self.analyze_correlations(
            analysis_df
        )

        # STEP 6: DISTRIBUTION ANALYSIS

        distributions = self.analyze_distributions(
            analysis_df
        )

        # STEP 7: OUTLIER ANALYSIS

        outliers = self.analyze_outliers(
            analysis_df
        )

        # STEP 8: TARGET ANALYSIS

        target_analysis = self.analyze_target(
            analysis_df,
            target_column
        )

        # STEP 9: AUTOMATED CHART GENERATION

        charts = {}

        if generate_chart_files:

            charts = self.generate_charts(
                analysis_df,
                dataset_name,
                target_column,
                user_email=user_email
            )

        # BUILD EDA REPORT

        report = {

            "status": "success",

            "dataset_name": dataset_name,

            "overview": overview,

            "statistical_summary": statistics,

            "column_analysis": column_analysis,

            "missing_values": missing,

            "correlation": correlation,

            "distributions": distributions,

            "outliers": outliers,

            "target_analysis": target_analysis,

            "charts": charts,

            "insights": []
        }

        # STEP 10: GENERATE INSIGHTS

        report["rule_based_insights"] = (
            self.generate_rule_based_insights(
                report
            )
        )

        if generate_ai:

            report["ai_insights"] = (
                self.generate_ai_insights(
                    report
                )
            )

        else:

            report["ai_insights"] = {

                "provider": "disabled",

                "status": "skipped",

                "insights": []
            }

        report["insights"] = (
            report["rule_based_insights"]
        )

        # STEP 11: SAVE REPORT

        report = make_json_safe(
            report
        )

        report_path = self.save_report(
            report,
            dataset_name,
            user_email=user_email
        )

        report["report_path"] = report_path

        return report


# ============================================================
# GLOBAL INSTANCE
# ============================================================

eda_engine = EDAEngine()