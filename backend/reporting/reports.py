import json
import logging
import math
import re
import uuid

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle,
)
from reportlab.lib.units import mm

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    HRFlowable,
    Image,
)


logger = logging.getLogger(__name__)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

STORAGE_DIR = PROJECT_ROOT / "storage"

REPORT_DIR = STORAGE_DIR / "reports"
CHART_DIR = STORAGE_DIR / "charts"
DATASET_DIR = STORAGE_DIR / "datasets"
PREDICTION_DIR = STORAGE_DIR / "predictions"
MODEL_DIR = STORAGE_DIR / "models"

for directory in [
    REPORT_DIR,
    CHART_DIR,
    DATASET_DIR,
    PREDICTION_DIR,
    MODEL_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# JSON SAFE CONVERSION
# ============================================================

def make_json_safe(value):

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, np.generic):
        return make_json_safe(value.item())

    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, float):
        if not math.isfinite(value):
            return None

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)


# ============================================================
# REPORT GENERATOR
# ============================================================

class PDFReportGenerator:

    def __init__(self):

        self.output_dir = REPORT_DIR
        self.chart_dir = CHART_DIR

        self.styles = getSampleStyleSheet()

        self.styles.add(
            ParagraphStyle(
                name="ReportTitle",
                parent=self.styles["Title"],
                fontSize=25,
                leading=32,
                textColor=colors.HexColor("#5632B8"),
                alignment=TA_CENTER,
                spaceAfter=15,
            )
        )

        self.styles.add(
            ParagraphStyle(
                name="SectionHeading",
                parent=self.styles["Heading2"],
                fontSize=15,
                leading=20,
                textColor=colors.HexColor("#5632B8"),
                spaceBefore=16,
                spaceAfter=10,
            )
        )

        self.styles.add(
            ParagraphStyle(
                name="BodyTextCustom",
                parent=self.styles["BodyText"],
                fontSize=9,
                leading=14,
                textColor=colors.HexColor("#39354B"),
                spaceAfter=7,
            )
        )

        self.styles.add(
            ParagraphStyle(
                name="SmallText",
                parent=self.styles["BodyText"],
                fontSize=8,
                leading=11,
                textColor=colors.HexColor("#777777"),
            )
        )

    # ========================================================
    # GENERAL HELPERS
    # ========================================================

    def safe_filename(self, value):

        value = str(value)

        value = re.sub(
            r"[^A-Za-z0-9_.-]+",
            "_",
            value,
        )

        return value.strip("._")[:80] or "report"

    def safe_text(self, value):

        value = make_json_safe(value)

        if value is None:
            return "Not available"

        if isinstance(value, float):
            return f"{value:.4f}"

        if isinstance(value, (dict, list)):
            return json.dumps(
                value,
                ensure_ascii=False,
                default=str,
            )

        return str(value)

    def paragraph(self, value):

        text = self.safe_text(value)

        text = (
            text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )

        return Paragraph(
            text,
            self.styles["BodyTextCustom"],
        )
    def add_heading(self, story, title):

        story.append(Spacer(1, 8))

        story.append(
            Paragraph(
                self.safe_text(title),
                self.styles["SectionHeading"]
            )
        )

        story.append(
            HRFlowable(
                width="100%",
                thickness=0.7,
                color=colors.HexColor("#D9D2EF"),
                spaceBefore=3,
                spaceAfter=8
            )
        )


    def validate_dataframe(self, dataframe):

        if not isinstance(dataframe, pd.DataFrame):
            raise ValueError(
                "Input must be a pandas DataFrame."
            )

        if dataframe.empty:
            raise ValueError(
                "Dataset is empty."
            )

        if dataframe.columns.duplicated().any():
            raise ValueError(
                "Dataset contains duplicate column names."
            )

        return dataframe.copy()

    def resolve_storage_path(self, path):

        path = Path(path).resolve()

        allowed_directories = [
            REPORT_DIR.resolve(),
            CHART_DIR.resolve(),
            PREDICTION_DIR.resolve(),
        ]

        if not any(
            path.is_relative_to(directory)
            for directory in allowed_directories
        ):
            raise ValueError(
                "File path is outside the permitted storage directories."
            )

        return path

    # ========================================================
    # 1. DATASET SUMMARY REPORT
    # ========================================================

    def generate_dataset_summary(self, dataframe):

        dataframe = self.validate_dataframe(dataframe)

        numerical_columns = dataframe.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = dataframe.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        datetime_columns = dataframe.select_dtypes(
            include=["datetime", "datetimetz"]
        ).columns.tolist()

        missing_by_column = (
            dataframe.isnull()
            .sum()
            .to_dict()
        )

        duplicate_rows = int(
            dataframe.duplicated().sum()
        )

        return make_json_safe({
            "total_rows": int(len(dataframe)),
            "total_columns": int(len(dataframe.columns)),
            "numerical_columns": numerical_columns,
            "categorical_columns": categorical_columns,
            "datetime_columns": datetime_columns,
            "column_names": dataframe.columns.tolist(),
            "missing_values": int(
                dataframe.isnull().sum().sum()
            ),
            "missing_by_column": missing_by_column,
            "duplicate_rows": duplicate_rows,
            "memory_usage_bytes": int(
                dataframe.memory_usage(deep=True).sum()
            ),
            "data_types": {
                str(column): str(dtype)
                for column, dtype in dataframe.dtypes.items()
            },
        })

    # ========================================================
    # 2. PREPROCESSING REPORT
    # ========================================================

    def generate_preprocessing_report(
        self,
        original_dataframe,
        processed_dataframe,
    ):

        original = self.validate_dataframe(
            original_dataframe
        )

        processed = self.validate_dataframe(
            processed_dataframe
        )

        original_missing = int(
            original.isnull().sum().sum()
        )

        processed_missing = int(
            processed.isnull().sum().sum()
        )

        original_duplicates = int(
            original.duplicated().sum()
        )

        processed_duplicates = int(
            processed.duplicated().sum()
        )

        return make_json_safe({
            "original_rows": len(original),
            "processed_rows": len(processed),
            "original_columns": len(original.columns),
            "processed_columns": len(processed.columns),
            "original_missing_values": original_missing,
            "processed_missing_values": processed_missing,
            "missing_values_removed": (
                original_missing - processed_missing
            ),
            "original_duplicate_rows": original_duplicates,
            "processed_duplicate_rows": processed_duplicates,
            "duplicate_rows_removed": (
                original_duplicates - processed_duplicates
            ),
            "removed_columns": [
                column
                for column in original.columns
                if column not in processed.columns
            ],
            "added_columns": [
                column
                for column in processed.columns
                if column not in original.columns
            ],
        })

    # ========================================================
    # 3. EDA REPORT
    # ========================================================

    def generate_eda_report(
        self,
        dataframe,
        target_column=None,
    ):

        dataframe = self.validate_dataframe(dataframe)

        numerical = dataframe.select_dtypes(
            include=np.number
        )

        categorical = dataframe.select_dtypes(
            include=["object", "category", "bool"]
        )

        numerical_summary = {}

        if not numerical.empty:

            numerical_summary = make_json_safe(
                numerical.describe().to_dict()
            )

        categorical_summary = {}

        for column in categorical.columns:

            categorical_summary[column] = {
                "unique_values": int(
                    categorical[column].nunique()
                ),
                "most_frequent": (
                    str(categorical[column].mode().iloc[0])
                    if not categorical[column].mode().empty
                    else None
                ),
            }

        correlations = {}

        if len(numerical.columns) >= 2:

            correlations = make_json_safe(
                numerical.corr().to_dict()
            )

        target_analysis = {}

        if target_column and target_column in dataframe.columns:

            target = dataframe[target_column]

            target_analysis = {
                "target_column": target_column,
                "unique_values": int(target.nunique()),
                "missing_values": int(target.isnull().sum()),
                "value_counts": make_json_safe(
                    target.value_counts()
                    .head(20)
                    .to_dict()
                ),
            }

        return make_json_safe({
            "overview": {
                "rows": len(dataframe),
                "columns": len(dataframe.columns),
                "numerical_features": len(numerical.columns),
                "categorical_features": len(categorical.columns),
                "missing_values": int(
                    dataframe.isnull().sum().sum()
                ),
            },
            "numerical_summary": numerical_summary,
            "categorical_summary": categorical_summary,
            "correlation_matrix": correlations,
            "target_analysis": target_analysis,
        })

    # ========================================================
    # 4. STATISTICAL ANALYSIS REPORT
    # ========================================================

    def generate_statistical_report(self, dataframe):

        dataframe = self.validate_dataframe(dataframe)

        numerical = dataframe.select_dtypes(
            include=np.number
        )

        result = {}

        for column in numerical.columns:

            series = numerical[column].dropna()

            if series.empty:
                continue

            result[column] = {
                "count": int(series.count()),
                "mean": float(series.mean()),
                "median": float(series.median()),
                "std": float(series.std()) if len(series) > 1 else 0.0,
                "variance": float(series.var()) if len(series) > 1 else 0.0,
                "minimum": float(series.min()),
                "maximum": float(series.max()),
                "q1": float(series.quantile(0.25)),
                "q3": float(series.quantile(0.75)),
                "skewness": float(series.skew()),
                "kurtosis": float(series.kurtosis()),
            }

        return make_json_safe(result)

    # ========================================================
    # 5. AUTOMATIC DATA VISUALIZATIONS
    # ========================================================

    def generate_dataset_visualizations(
        self,
        dataframe,
        dataset_name="dataset",
        max_columns=12,
    ):

        dataframe = self.validate_dataframe(dataframe)

        dataset_name = self.safe_filename(dataset_name)

        charts = []

        numerical = dataframe.select_dtypes(
            include=np.number
        )

        categorical = dataframe.select_dtypes(
            include=["object", "category", "bool"]
        )

        # Numerical distributions

        for column in numerical.columns[:max_columns]:

            values = numerical[column].dropna()

            if values.empty:
                continue

            filename = (
                f"{dataset_name}_{self.safe_filename(column)}_distribution.png"
            )

            path = self.chart_dir / filename

            fig, ax = plt.subplots(figsize=(8, 5))

            ax.hist(
                values,
                bins=25,
                edgecolor="black",
            )

            ax.set_title(
                f"Distribution of {column}"
            )

            ax.set_xlabel(str(column))
            ax.set_ylabel("Frequency")

            fig.tight_layout()
            fig.savefig(path, dpi=150)
            plt.close(fig)

            charts.append({
                "name": f"{column} distribution",
                "type": "histogram",
                "file_path": str(path),
            })

        # Categorical distributions

        for column in categorical.columns[:max_columns]:

            counts = (
                categorical[column]
                .astype(str)
                .value_counts()
                .head(15)
            )

            if counts.empty:
                continue

            filename = (
                f"{dataset_name}_{self.safe_filename(column)}_categories.png"
            )

            path = self.chart_dir / filename

            fig, ax = plt.subplots(figsize=(8, 5))

            counts.plot(
                kind="bar",
                ax=ax,
            )

            ax.set_title(
                f"Category Distribution: {column}"
            )

            ax.set_xlabel(str(column))
            ax.set_ylabel("Count")

            fig.tight_layout()
            fig.savefig(path, dpi=150)
            plt.close(fig)

            charts.append({
                "name": f"{column} categories",
                "type": "bar",
                "file_path": str(path),
            })

        # Correlation heatmap

        if len(numerical.columns) >= 2:

            correlation = numerical.corr()

            filename = f"{dataset_name}_correlation.png"

            path = self.chart_dir / filename

            fig, ax = plt.subplots(figsize=(9, 7))

            image = ax.imshow(
                correlation,
                cmap="coolwarm",
                aspect="auto",
                vmin=-1,
                vmax=1,
            )

            ax.set_xticks(
                range(len(correlation.columns))
            )

            ax.set_yticks(
                range(len(correlation.columns))
            )

            ax.set_xticklabels(
                correlation.columns,
                rotation=45,
                ha="right",
            )

            ax.set_yticklabels(
                correlation.columns
            )

            ax.set_title("Correlation Heatmap")

            fig.colorbar(image, ax=ax)

            fig.tight_layout()
            fig.savefig(path, dpi=150)
            plt.close(fig)

            charts.append({
                "name": "Correlation heatmap",
                "type": "heatmap",
                "file_path": str(path),
            })

        return charts

    # ========================================================
    # 6. MODEL PERFORMANCE REPORT
    # ========================================================

    def generate_model_performance_report(
        self,
        evaluation,
        model_name="Unknown Model",
    ):

        if not isinstance(evaluation, dict):
            raise ValueError(
                "Evaluation results must be a dictionary."
            )

        metrics = evaluation.get(
            "metrics",
            evaluation,
        )

        if not isinstance(metrics, dict):
            metrics = {}

        return make_json_safe({
            "model_name": model_name,
            "problem_type": evaluation.get(
                "problem_type",
                "Not available",
            ),
            "metrics": metrics,
            "cross_validation": evaluation.get(
                "cross_validation",
                {},
            ),
            "summary": evaluation.get(
                "summary",
                {},
            ),
        })

    # ========================================================
    # 7. MODEL COMPARISON CHART
    # ========================================================

    def generate_model_comparison_chart(
        self,
        model_results,
        metric="accuracy",
        dataset_name="dataset",
    ):

        if not isinstance(model_results, list):
            raise ValueError(
                "Model results must be a list."
            )

        names = []
        scores = []

        for item in model_results:

            if not isinstance(item, dict):
                continue

            metrics = item.get("metrics", item)

            if not isinstance(metrics, dict):
                continue

            score = metrics.get(metric)

            if score is None:
                continue

            try:
                score = float(score)
            except (ValueError, TypeError):
                continue

            if not math.isfinite(score):
                continue

            names.append(
                item.get(
                    "model_name",
                    item.get("model", "Unknown"),
                )
            )

            scores.append(score)

        if not scores:
            raise ValueError(
                f"No valid values found for metric: {metric}"
            )

        filename = (
            f"{self.safe_filename(dataset_name)}_"
            f"model_comparison_{self.safe_filename(metric)}.png"
        )

        path = self.chart_dir / filename

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.bar(
            names,
            scores,
        )

        ax.set_title(
            f"Model Comparison - {metric}"
        )

        ax.set_ylabel(metric)

        ax.tick_params(
            axis="x",
            rotation=30,
        )

        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

        return {
            "name": "Model comparison",
            "metric": metric,
            "file_path": str(path),
        }

    # ========================================================
    # 8. FEATURE IMPORTANCE CHART
    # ========================================================

    def generate_feature_importance_chart(
        self,
        importance,
        dataset_name="dataset",
        top_n=20,
    ):

        if isinstance(importance, dict):

            items = list(
                importance.items()
            )

        elif isinstance(importance, list):

            items = []

            for item in importance:

                if not isinstance(item, dict):
                    continue

                items.append((
                    item.get("feature", "Unknown"),
                    item.get(
                        "importance",
                        item.get("mean", 0),
                    ),
                ))

        else:
            raise ValueError(
                "Feature importance must be a dictionary or list."
            )

        valid_items = []

        for name, score in items:

            try:
                score = float(score)
            except (ValueError, TypeError):
                continue

            if math.isfinite(score):
                valid_items.append((str(name), score))

        valid_items.sort(
            key=lambda item: abs(item[1]),
            reverse=True,
        )

        valid_items = valid_items[:top_n]

        if not valid_items:
            raise ValueError(
                "No valid feature importance values found."
            )

        names = [
            item[0]
            for item in valid_items
        ]

        scores = [
            item[1]
            for item in valid_items
        ]

        filename = (
            f"{self.safe_filename(dataset_name)}_"
            "feature_importance.png"
        )

        path = self.chart_dir / filename

        fig, ax = plt.subplots(figsize=(9, 6))

        ax.barh(
            names[::-1],
            scores[::-1],
        )

        ax.set_title("Feature Importance")

        ax.set_xlabel("Importance")

        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

        return {
            "name": "Feature importance",
            "file_path": str(path),
        }

    # ========================================================
    # 9. PREDICTION REPORT
    # ========================================================

    def generate_prediction_report(
        self,
        predictions,
        dataset_name="dataset",
    ):

        if isinstance(predictions, pd.DataFrame):

            records = predictions.to_dict(
                orient="records"
            )

        elif isinstance(predictions, list):

            records = predictions

        elif isinstance(predictions, dict):

            records = predictions.get(
                "results",
                [predictions],
            )

        else:
            raise ValueError(
                "Unsupported prediction format."
            )

        if not isinstance(records, list):
            raise ValueError(
                "Prediction records must be a list."
            )

        return make_json_safe({
            "dataset_name": dataset_name,
            "total_predictions": len(records),
            "predictions": records,
            "generated_at": datetime.now().isoformat(),
        })

    # ========================================================
    # 10. PDF TABLE GENERATOR
    # ========================================================
    def create_table(self, headers, rows):

        def cell(value, is_header=False):

            value = self.safe_text(value)

            value = (
                value.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
                .replace("\n", "<br/>")
            )

            style = ParagraphStyle(
                name="TableHeaderCell" if is_header else "TableBodyCell",
                fontName="Helvetica-Bold" if is_header else "Helvetica",
                fontSize=8,
                leading=11,
                textColor=colors.white if is_header else colors.HexColor("#39354B"),
            )

            return Paragraph(value, style)

        table_data = [
            [cell(value, True) for value in headers]
        ]

        for row in rows:
            table_data.append([
                cell(value) for value in row
            ])

        column_count = len(headers)

        available_width = A4[0] - 36 * mm

        if column_count == 2:
            widths = [
                available_width * 0.38,
                available_width * 0.62,
            ]

        elif column_count == 3:
            widths = [
                available_width * 0.34,
                available_width * 0.33,
                available_width * 0.33,
            ]

        elif column_count == 4:
            widths = [
                available_width * 0.28,
                available_width * 0.24,
                available_width * 0.24,
                available_width * 0.24,
            ]

        else:
            widths = None

        table = Table(
            table_data,
            colWidths=widths,
            repeatRows=1,
            hAlign="LEFT",
        )

        table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#5632B8")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#DED9EB")),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#F5F2FC")],
                ),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ])
        )

        return table

        # ========================================================
        # PDF SECTION BUILDERS
        # ========================================================

    def add_dataset_section(self, story, dataset):
        self.add_heading(story, "1. Dataset Overview")

        if not isinstance(dataset, dict):
            dataset = {}

        inspection = dataset.get("inspection", {})
        if not isinstance(inspection, dict):
            inspection = {}

        rows = [
            ["Dataset Name", dataset.get("dataset_name", dataset.get("name", "N/A"))],
            ["Source", dataset.get("source", "N/A")],
            ["Total Records", dataset.get("rows", inspection.get("rows", "N/A"))],
            ["Total Columns", dataset.get("columns", inspection.get("columns", "N/A"))],
            ["Memory Usage", f'{inspection.get("memory_usage_mb", "N/A")} MB'],
            ["Duplicate Rows", inspection.get("duplicate_rows", "N/A")],
            ["Ranking Score", dataset.get("ranking_score", "N/A")],
        ]

        story.append(self.create_table(["Dataset Property", "Details"], rows))
        story.append(Spacer(1, 12))

        column_names = dataset.get(
            "column_names",
            inspection.get("column_names", [])
        )

        data_types = inspection.get("data_types", {})

        if column_names:
            story.append(Paragraph("Dataset Schema", self.styles["Heading3"]))

            schema_rows = [
                [column, data_types.get(column, "N/A")]
                for column in column_names
            ]

            story.append(
                self.create_table(["Column Name", "Data Type"], schema_rows)
            )

        lifecycle = dataset.get("lifecycle", {})

        if isinstance(lifecycle, dict) and lifecycle:
            story.append(Spacer(1, 10))
            lifecycle_rows = [
                ["Discovered", lifecycle.get("discovered", False)],
                ["Downloaded", lifecycle.get("downloaded", False)],
                ["Validated", lifecycle.get("validated", False)],
            ]
            story.append(
                self.create_table(["Collection Stage", "Status"], lifecycle_rows)
            )


    def add_preprocessing_section(self, story, preprocessing):
        self.add_heading(story, "2. Data Cleaning and Preprocessing")

        if not isinstance(preprocessing, dict):
            preprocessing = {}

        report = preprocessing.get("report", {})
        if not isinstance(report, dict):
            report = {}

        duplicates = report.get("duplicates", {})
        missing = report.get("missing_values", {})
        quality = report.get("quality", {})
        imputation = report.get("imputation", {})
        outlier_handling = report.get("outlier_handling", {})

        original_shape = quality.get("original_shape", {})
        processed_shape = quality.get("processed_shape", {})

        rows = [
            ["Original Rows", report.get("original_rows", original_shape.get("rows", "N/A"))],
            ["Cleaned Rows", report.get("cleaned_rows", processed_shape.get("rows", "N/A"))],
            ["Original Columns", report.get("original_columns", original_shape.get("columns", "N/A"))],
            ["Cleaned Columns", report.get("cleaned_columns", processed_shape.get("columns", "N/A"))],
            ["Duplicates Found", duplicates.get("duplicates_found", "N/A")],
            ["Duplicates Removed", duplicates.get("duplicates_removed", "N/A")],
            ["Missing Values Before", quality.get("missing_values_before", missing.get("total_missing", "N/A"))],
            ["Missing Values After", report.get("remaining_missing_values", "N/A")],
            ["Imputation Strategy", imputation.get("strategy", "N/A")],
            ["Memory Usage", f'{quality.get("memory_usage_mb", "N/A")} MB'],
        ]

        story.append(
            self.create_table(["Preprocessing Operation", "Result"], rows)
        )

        if isinstance(outlier_handling, dict) and outlier_handling:
            story.append(Spacer(1, 12))
            story.append(Paragraph("Outlier Handling", self.styles["Heading3"]))

            outlier_rows = []

            for column, details in outlier_handling.items():
                if not isinstance(details, dict):
                    continue

                outlier_rows.append([
                    column,
                    details.get("outliers_handled", 0),
                    details.get("method", "N/A"),
                ])

            if outlier_rows:
                story.append(
                    self.create_table(
                        ["Column", "Outliers Handled", "Method"],
                        outlier_rows
                    )
                )

        removed_columns = report.get("removed_columns", [])

        if removed_columns:
            story.append(Spacer(1, 8))
            story.append(
                self.paragraph(
                    "Removed Columns: " + ", ".join(map(str, removed_columns))
                )
            )

        saved_file = preprocessing.get(
            "file_path",
            report.get("saved_file", "N/A")
        )

        story.append(Spacer(1, 8))
        story.append(self.paragraph("Processed Dataset: " + str(saved_file)))


    def add_eda_section(self, story, eda):
        self.add_heading(story, "3. Exploratory Data Analysis")

        if not isinstance(eda, dict):
            eda = {}

        overview = eda.get("overview", {})
        if not isinstance(overview, dict):
            overview = {}

        overview_rows = [
            ["Total Rows", overview.get("rows", "N/A")],
            ["Total Columns", overview.get("columns", "N/A")],
            ["Numerical Columns", len(overview.get("numeric_columns", []))],
            ["Categorical Columns", len(overview.get("categorical_columns", []))],
            ["Duplicate Rows", overview.get("duplicate_rows", "N/A")],
            ["Memory Usage", f'{overview.get("memory_usage_mb", "N/A")} MB'],
        ]

        story.append(
            self.create_table(["EDA Overview", "Value"], overview_rows)
        )

        summary = eda.get("statistical_summary", {})
        if not isinstance(summary, dict):
            summary = {}

        numerical = summary.get("numerical", {})

        if isinstance(numerical, dict) and numerical:
            story.append(Spacer(1, 12))
            story.append(
                Paragraph(
                    "Numerical Statistical Summary",
                    self.styles["Heading3"]
                )
            )

            numerical_rows = []

            for column, values in numerical.items():
                if not isinstance(values, dict):
                    continue

                if str(column).lower() == "id":
                    continue

                numerical_rows.append([
                    column,
                    values.get("mean", "N/A"),
                    values.get("median", "N/A"),
                    values.get("standard_deviation", "N/A"),
                    values.get("minimum", "N/A"),
                    values.get("maximum", "N/A"),
                ])

            if numerical_rows:
                story.append(
                    self.create_table(
                        ["Feature", "Mean", "Median", "Std Dev", "Minimum", "Maximum"],
                        numerical_rows
                    )
                )

        categorical = summary.get("categorical", {})

        if isinstance(categorical, dict) and categorical:
            story.append(Spacer(1, 12))
            story.append(
                Paragraph(
                    "Categorical Statistical Summary",
                    self.styles["Heading3"]
                )
            )

            categorical_rows = []

            for column, values in categorical.items():
                if not isinstance(values, dict):
                    continue

                categorical_rows.append([
                    column,
                    values.get("count", "N/A"),
                    values.get("unique_values", "N/A"),
                    values.get("most_frequent", "N/A"),
                    values.get("most_frequent_count", "N/A"),
                ])

            if categorical_rows:
                story.append(
                    self.create_table(
                        ["Column", "Count", "Unique Values", "Most Frequent", "Frequency"],
                        categorical_rows
                    )
                )

        insights = eda.get("insights", [])

        if isinstance(insights, list) and insights:
            story.append(Spacer(1, 12))
            story.append(
                Paragraph("Key Analytical Insights", self.styles["Heading3"])
            )

            for insight in insights:
                if isinstance(insight, dict):
                    message = insight.get("message", str(insight))
                    story.append(self.paragraph("? " + str(message)))

        target_analysis = eda.get("target_analysis", {})

        if isinstance(target_analysis, dict):
            message = target_analysis.get("message")

            if message:
                story.append(Spacer(1, 8))
                story.append(
                    self.paragraph("Target Analysis: " + str(message))
                )


    def add_model_section(self, story, automl, evaluation):

        self.add_heading(
            story,
            "4. Machine Learning Model Evaluation"
        )

        automl = automl if isinstance(automl, dict) else {}
        evaluation = evaluation if isinstance(evaluation, dict) else {}

        best_summary = automl.get("best_model_summary", {})
        if not isinstance(best_summary, dict):
            best_summary = {}

        best_model = best_summary.get(
            "model_name",
            automl.get("best_model", automl.get("best_model_name", "Not available"))
        )

        story.append(
            self.paragraph("Selected Best Model: " + str(best_model))
        )

        metrics = best_summary.get("metrics", {})

        if not isinstance(metrics, dict):
            metrics = {}

        def display_metric(value):
            if isinstance(value, (int, float)):
                return f"{value * 100:.2f}%"
            return str(value)

        metric_rows = []

        for key in [
            "accuracy",
            "precision_weighted",
            "recall_weighted",
            "f1_weighted",
        ]:
            if key in metrics:
                metric_rows.append([
                    key.replace("_", " ").title(),
                    display_metric(metrics[key])
                ])

        selection_score = best_summary.get("selection_score")

        if selection_score is not None:
            metric_rows.append([
                "Test Selection Score",
                display_metric(selection_score)
            ])

        if metric_rows:
            story.append(
                self.create_table(
                    ["Evaluation Metric", "Value"],
                    metric_rows
                )
            )

        story.append(Spacer(1, 12))

        story.append(
            self.paragraph(
                "Model selection is based on the recorded held-out test "
                "selection score. Cross-validation results are displayed "
                "separately to show performance across multiple folds."
            )
        )

        model_results = automl.get(
            "model_comparison",
            automl.get("model_results", [])
        )

        if isinstance(model_results, list) and model_results:

            story.append(Spacer(1, 12))

            story.append(
                Paragraph(
                    "Machine Learning Model Comparison",
                    self.styles["Heading3"]
                )
            )

            comparison_rows = []

            for item in model_results:

                if not isinstance(item, dict):
                    continue

                model_metrics = item.get("metrics", {})

                if not isinstance(model_metrics, dict):
                    model_metrics = {}

                cv = item.get("cross_validation", {})

                if not isinstance(cv, dict):
                    cv = {}

                cv_mean = cv.get("mean", "N/A")
                cv_std = cv.get("standard_deviation", "N/A")

                comparison_rows.append([
                    item.get("model_name", item.get("model", "Unknown")),
                    display_metric(model_metrics.get("accuracy", "N/A")),
                    display_metric(model_metrics.get("f1_weighted", "N/A")),
                    display_metric(cv_mean),
                    display_metric(cv_std),
                    item.get("status", "N/A"),
                ])

            if comparison_rows:
                story.append(
                    self.create_table(
                        [
                            "Model",
                            "Test Accuracy",
                            "Test F1",
                            "CV Mean F1",
                            "CV Std Dev",
                            "Status",
                        ],
                        comparison_rows
                    )
                )

        cv_summary = evaluation.get("cross_validation", {})

        if isinstance(cv_summary, dict) and cv_summary:

            story.append(Spacer(1, 12))

            story.append(
                Paragraph(
                    "Selected Model Cross-Validation Summary",
                    self.styles["Heading3"]
                )
            )

            cv_metrics = cv_summary.get("metrics", {})

            if isinstance(cv_metrics, dict):

                cv_rows = []

                for name, values in cv_metrics.items():

                    if not isinstance(values, dict):
                        continue

                    cv_rows.append([
                        name.replace("_", " ").title(),
                        display_metric(values.get("mean", "N/A")),
                        display_metric(values.get("std", "N/A")),
                    ])

                if cv_rows:
                    story.append(
                        self.create_table(
                            ["Metric", "Mean", "Standard Deviation"],
                            cv_rows
                        )
                    )

            folds = cv_summary.get("folds")

            if folds is not None:
                story.append(
                    self.paragraph(
                        f"Cross-validation folds: {folds}"
                    )
                )

        confusion_matrix = metrics.get("confusion_matrix")

        if isinstance(confusion_matrix, list) and confusion_matrix:

            story.append(Spacer(1, 12))

            story.append(
                Paragraph(
                    "Confusion Matrix",
                    self.styles["Heading3"]
                )
            )

            matrix_rows = []

            for row in confusion_matrix:
                if isinstance(row, (list, tuple)):
                    matrix_rows.append([str(value) for value in row])

            if matrix_rows:
                story.append(
                    self.create_table(
                        [
                            f"Predicted {i + 1}"
                            for i in range(len(matrix_rows[0]))
                        ],
                        matrix_rows
                    )
                )



    def add_importance_section(self, story, importance):

        if not importance:
            return

        self.add_heading(
            story,
            "5. Feature Importance"
        )

        rows = []

        if isinstance(importance, dict):

            for name, value in importance.items():

                if isinstance(value, dict):
                    score = value.get(
                        "importance",
                        value.get("mean", "N/A")
                    )
                    std = value.get(
                        "standard_deviation",
                        value.get("std", "N/A")
                    )
                else:
                    score = value
                    std = "N/A"

                rows.append([str(name), score, std])

        elif isinstance(importance, list):

            for item in importance:

                if not isinstance(item, dict):
                    continue

                feature = item.get(
                    "feature",
                    item.get("feature_name", "Unknown")
                )

                score = item.get(
                    "importance",
                    item.get("mean", "N/A")
                )

                std = item.get(
                    "std",
                    item.get(
                        "standard_deviation",
                        "N/A"
                    )
                )

                rows.append([
                    str(feature),
                    score,
                    std
                ])

        def numeric_value(row):
            value = row[1]
            return value if isinstance(value, (int, float)) else float("-inf")

        rows.sort(
            key=numeric_value,
            reverse=True
        )

        if not rows:
            story.append(
                self.paragraph(
                    "Feature importance information was not available."
                )
            )
            return

        formatted_rows = []

        for feature, score, std in rows:

            if isinstance(score, (int, float)):
                score = f"{score:.6f}"

            if isinstance(std, (int, float)):
                std = f"{std:.6f}"

            formatted_rows.append([
                feature,
                str(score),
                str(std)
            ])

        story.append(
            self.paragraph(
                "Features are ranked by their calculated importance. "
                "Higher values indicate a stronger contribution according "
                "to the reported importance method."
            )
        )

        story.append(Spacer(1, 8))

        story.append(
            self.create_table(
                [
                    "Feature",
                    "Importance Score",
                    "Standard Deviation"
                ],
                formatted_rows
            )
        )


    def add_prediction_section(
        self,
        story,
        predictions,
    ):

        if not predictions:
            return

        self.add_heading(
            story,
            "6. Prediction Summary",
        )

        if isinstance(predictions, dict):

            summary = {
                key: value
                for key, value in predictions.items()
                if key != "predictions"
            }

            for key, value in summary.items():

                story.append(
                    self.paragraph(
                        f"{key.replace('_', ' ').title()}: "
                        f"{self.safe_text(value)}"
                    )
                )

            records = predictions.get(
                "predictions",
                [],
            )

            if isinstance(records, list) and records:

                story.append(
                    self.paragraph(
                        f"Prediction records: {len(records)}"
                    )
                )

        elif isinstance(predictions, list):

            story.append(
                self.paragraph(
                    f"Total predictions: {len(predictions)}"
                )
            )

    def add_visualization_section(self, story, charts):

        if not charts:
            return

        self.add_heading(
            story,
            "7. Data Visualizations"
        )

        if isinstance(charts, dict):
            charts = [
                {
                    "name": name.replace("_", " ").title(),
                    "file_path": file_path
                }
                for name, file_path in charts.items()
            ]

        if not isinstance(charts, (list, tuple)):
            return

        included = 0
        skipped = 0

        for chart in charts:

            if isinstance(chart, str):
                raw_path = chart
                chart_name = Path(chart).stem.replace("_", " ").title()

            elif isinstance(chart, dict):
                raw_path = chart.get(
                    "file_path",
                    chart.get("path", "")
                )

                chart_name = chart.get(
                    "name",
                    "Data Visualization"
                )

            else:
                skipped += 1
                continue

            if not raw_path:
                skipped += 1
                continue

            try:
                chart_path = self.resolve_storage_path(
                    Path(raw_path)
                )

                if not chart_path.is_file():
                    skipped += 1
                    continue

                chart_image = Image(
                    str(chart_path),
                    width=165 * mm,
                    height=90 * mm,
                    kind="proportional"
                )

                story.append(Spacer(1, 8))

                story.append(
                    Paragraph(
                        str(chart_name),
                        self.styles["Heading3"]
                    )
                )

                story.append(chart_image)
                story.append(Spacer(1, 14))

                included += 1

            except (ValueError, OSError) as exc:
                logging.warning(
                    "Skipping invalid chart %s: %s",
                    chart_name,
                    exc
                )
                skipped += 1

            except Exception:
                logging.exception(
                    "Could not embed chart: %s",
                    chart_name
                )
                skipped += 1

        story.append(
            self.paragraph(
                f"Visualizations successfully embedded: {included}. "
                f"Unavailable or skipped charts: {skipped}."
            )
        )


    def add_conclusion(self, story, conclusion):

        self.add_heading(
            story,
            "8. Conclusion"
        )

        if isinstance(conclusion, dict):

            title = conclusion.get("title")
            summary = conclusion.get("summary")
            recommendations = conclusion.get("recommendations", [])

            if title:
                story.append(
                    Paragraph(
                        str(title),
                        self.styles["Heading3"]
                    )
                )

            if summary:
                story.append(
                    self.paragraph(str(summary))
                )

            if isinstance(recommendations, list) and recommendations:

                story.append(Spacer(1, 8))

                story.append(
                    Paragraph(
                        "Recommendations",
                        self.styles["Heading3"]
                    )
                )

                for recommendation in recommendations:
                    story.append(
                        self.paragraph(
                            "? " + str(recommendation)
                        )
                    )

        elif isinstance(conclusion, str) and conclusion.strip():

            paragraphs = [
                paragraph.strip()
                for paragraph in conclusion.split("\n\n")
                if paragraph.strip()
            ]

            for paragraph in paragraphs:
                story.append(
                    self.paragraph(paragraph)
                )

        else:

            story.append(
                self.paragraph(
                    "The report presents the available dataset "
                    "information, preprocessing results, exploratory "
                    "data analysis, feature importance and machine "
                    "learning evaluation. Review the reported metrics, "
                    "data quality findings and model limitations before "
                    "using the selected model in a production environment."
                )
            )

        story.append(Spacer(1, 12))


    # ========================================================
    # PDF FOOTER
    # ========================================================

    def add_page_footer(self, canvas, doc):

        canvas.saveState()

        canvas.setFont(
            "Helvetica",
            8,
        )

        canvas.setFillColor(
            colors.HexColor("#777777")
        )

        canvas.drawString(
            18 * mm,
            12 * mm,
            "DatascienceAI | AI Data Science Studio",
        )

        canvas.drawRightString(
            A4[0] - 18 * mm,
            12 * mm,
            f"Page {doc.page}",
        )

        canvas.restoreState()

    # ========================================================
    # 10. PROFESSIONAL PDF GENERATION
    # ========================================================

    def generate_report(
        self,
        report_data: dict,
        filename=None,
    ):

        if not isinstance(report_data, dict):
            raise ValueError(
                "Report data must be a dictionary."
            )

        if not filename:

            filename = (
                "datascienceai_report_"
                + datetime.now().strftime("%Y%m%d_%H%M%S")
                + "_"
                + uuid.uuid4().hex[:8]
                + ".pdf"
            )

        filename = Path(filename).name

        if not filename.lower().endswith(".pdf"):
            filename += ".pdf"

        if not re.fullmatch(
            r"[A-Za-z0-9_.-]+\.pdf",
            filename,
            flags=re.IGNORECASE,
        ):
            raise ValueError(
                "Invalid report filename."
            )

        output_path = self.output_dir / filename

        doc = SimpleDocTemplate(
            str(output_path),
            pagesize=A4,
            rightMargin=18 * mm,
            leftMargin=18 * mm,
            topMargin=18 * mm,
            bottomMargin=20 * mm,
        )

        story = []

        story.append(
            Spacer(1, 35 * mm)
        )

        story.append(
            Paragraph(
                "DatascienceAI",
                self.styles["ReportTitle"],
            )
        )

        story.append(
            Paragraph(
                "AUTOMATED DATA SCIENCE REPORT",
                ParagraphStyle(
                    "SubtitleCustom",
                    parent=self.styles["Heading2"],
                    alignment=TA_CENTER,
                    textColor=colors.HexColor("#16A6D8"),
                    fontSize=12,
                ),
            )
        )

        story.append(
            Spacer(1, 20 * mm)
        )

        story.append(
            self.paragraph(
                "Project: "
                + str(
                    report_data.get(
                        "project_name",
                        "Data Science Project",
                    )
                )
            )
        )

        story.append(
            self.paragraph(
                "Generated: "
                + datetime.now().strftime(
                    "%d %B %Y, %H:%M"
                )
            )
        )

        story.append(
            self.paragraph(
                "Prompt: "
                + str(
                    report_data.get(
                        "prompt",
                        "Not provided",
                    )
                )
            )
        )

        story.append(
            PageBreak()
        )

        self.add_dataset_section(
            story,
            report_data.get("dataset", {}),
        )

        self.add_preprocessing_section(
            story,
            report_data.get("preprocessing", {}),
        )

        self.add_eda_section(
            story,
            report_data.get("eda", {}),
        )

        self.add_model_section(
            story,
            report_data.get("automl", {}),
            report_data.get("evaluation", {}),
        )

        self.add_importance_section(
            story,
            report_data.get("feature_importance", {}),
        )

        self.add_prediction_section(
            story,
            report_data.get("predictions", {}),
        )

        self.add_visualization_section(
            story,
            report_data.get("charts", []),
        )

        self.add_conclusion(
            story,
            report_data.get("conclusion"),
        )

        doc.build(
            story,
            onFirstPage=self.add_page_footer,
            onLaterPages=self.add_page_footer,
        )

        if not output_path.exists():
            raise RuntimeError(
                "PDF report was not created."
            )

        return {
            "status": "success",
            "filename": filename,
            "file_path": str(output_path),
            "download_url": (
                f"/api/reports/download/{filename}"
            ),
            "file_size_bytes": output_path.stat().st_size,
        }

    # ========================================================
    # 11. JSON EXPORT
    # ========================================================

    def export_json(
        self,
        data,
        filename=None,
    ):

        if filename is None:

            filename = (
                "report_"
                + uuid.uuid4().hex[:10]
                + ".json"
            )

        filename = Path(filename).name

        if not filename.lower().endswith(".json"):
            filename += ".json"

        if not re.fullmatch(
            r"[A-Za-z0-9_.-]+\.json",
            filename,
            flags=re.IGNORECASE,
        ):
            raise ValueError(
                "Invalid JSON filename."
            )

        output_path = self.output_dir / filename

        safe_data = make_json_safe(data)

        with open(
            output_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                safe_data,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

        return {
            "status": "success",
            "file_path": str(output_path),
            "filename": filename,
        }

    # ========================================================
    # 11. CSV EXPORT
    # ========================================================

    def export_csv(
        self,
        data,
        filename=None,
    ):

        if filename is None:

            filename = (
                "report_"
                + uuid.uuid4().hex[:10]
                + ".csv"
            )

        filename = Path(filename).name

        if not filename.lower().endswith(".csv"):
            filename += ".csv"

        if not re.fullmatch(
            r"[A-Za-z0-9_.-]+\.csv",
            filename,
            flags=re.IGNORECASE,
        ):
            raise ValueError(
                "Invalid CSV filename."
            )

        output_path = self.output_dir / filename

        if isinstance(data, pd.DataFrame):

            dataframe = data.copy()

        elif isinstance(data, list):

            dataframe = pd.DataFrame(data)

        elif isinstance(data, dict):

            dataframe = pd.DataFrame([data])

        else:

            raise ValueError(
                "CSV export requires a DataFrame, list or dictionary."
            )

        dataframe.to_csv(
            output_path,
            index=False,
        )

        return {
            "status": "success",
            "file_path": str(output_path),
            "filename": filename,
            "rows": len(dataframe),
        }

    # ========================================================
    # 12. COMPLETE AUTOMATED REPORTING PIPELINE
    # ========================================================

    def generate_complete_report(
        self,
        dataframe,
        dataset_name="dataset",
        project_name="Data Science Project",
        prompt=None,
        processed_dataframe=None,
        target_column=None,
        automl_results=None,
        evaluation_results=None,
        feature_importance=None,
        predictions=None,
        conclusion=None,
        export_formats=None,
        generate_charts=True,
    ):

        dataframe = self.validate_dataframe(
            dataframe
        )

        if processed_dataframe is None:
            processed_dataframe = dataframe

        processed_dataframe = self.validate_dataframe(
            processed_dataframe
        )

        dataset_name = self.safe_filename(
            dataset_name
        )

        report_id = str(uuid.uuid4())

        result = {
            "report_id": report_id,
            "project_name": project_name,
            "dataset_name": dataset_name,
            "generated_at": datetime.now().isoformat(),
            "prompt": prompt,
            "dataset": {},
            "preprocessing": {},
            "eda": {},
            "statistical_analysis": {},
            "automl": {},
            "evaluation": {},
            "feature_importance": {},
            "predictions": {},
            "charts": [],
            "conclusion": conclusion,
        }

        # Dataset summary

        result["dataset"] = (
            self.generate_dataset_summary(dataframe)
        )

        # Preprocessing summary

        result["preprocessing"] = (
            self.generate_preprocessing_report(
                dataframe,
                processed_dataframe,
            )
        )

        # EDA

        result["eda"] = (
            self.generate_eda_report(
                processed_dataframe,
                target_column,
            )
        )

        # Statistical analysis

        result["statistical_analysis"] = (
            self.generate_statistical_report(
                processed_dataframe
            )
        )

        # AutoML results

        if isinstance(automl_results, dict):

            result["automl"] = make_json_safe(
                automl_results
            )

        # Evaluation results

        if isinstance(evaluation_results, dict):

            result["evaluation"] = (
                self.generate_model_performance_report(
                    evaluation_results,
                    evaluation_results.get(
                        "model_name",
                        "Best Model",
                    ),
                )
            )

        # Feature importance

        if feature_importance:

            result["feature_importance"] = (
                make_json_safe(feature_importance)
            )

        # Prediction report

        if predictions is not None:

            result["predictions"] = (
                self.generate_prediction_report(
                    predictions,
                    dataset_name,
                )
            )

        # Charts

        if generate_charts:

            result["charts"] = (
                self.generate_dataset_visualizations(
                    processed_dataframe,
                    dataset_name,
                )
            )

            model_results = []

            if isinstance(automl_results, dict):

                model_results = automl_results.get(
                    "model_comparison",
                    automl_results.get(
                        "model_results",
                        [],
                    ),
                )

            if model_results:

                metrics_to_plot = []

                for candidate in [
                    "accuracy",
                    "f1_weighted",
                    "r2",
                ]:

                    metrics = [
                        item.get(
                            "metrics",
                            item,
                        )
                        for item in model_results
                        if isinstance(item, dict)
                    ]

                    if any(
                        isinstance(item, dict)
                        and candidate in item
                        for item in metrics
                    ):
                        metrics_to_plot.append(candidate)

                for metric in metrics_to_plot:

                    try:

                        chart = (
                            self.generate_model_comparison_chart(
                                model_results,
                                metric,
                                dataset_name,
                            )
                        )

                        result["charts"].append(chart)

                    except ValueError:

                        logger.warning(
                            "Could not generate comparison chart: %s",
                            metric,
                        )

            if feature_importance:

                try:

                    chart = (
                        self.generate_feature_importance_chart(
                            feature_importance,
                            dataset_name,
                        )
                    )

                    result["charts"].append(chart)

                except ValueError:

                    logger.warning(
                        "Could not generate feature importance chart."
                    )

        # Export report JSON

        json_result = self.export_json(
            result,
            f"{dataset_name}_{report_id[:8]}_report.json",
        )

        result["json_export"] = json_result

        # PDF

        pdf_result = self.generate_report(
            result,
            f"{dataset_name}_{report_id[:8]}_report.pdf",
        )

        result["pdf_export"] = pdf_result

        # Optional CSV

        requested_formats = export_formats or []

        if "csv" in requested_formats:

            csv_result = self.export_csv(
                result["statistical_analysis"],
                f"{dataset_name}_{report_id[:8]}_statistics.csv",
            )

            result["csv_export"] = csv_result

        return make_json_safe({
            "status": "success",
            "report_id": report_id,
            "dataset_name": dataset_name,
            "report": result,
            "files": {
                "pdf": pdf_result,
                "json": json_result,
                "csv": result.get("csv_export"),
            },
            "total_charts": len(result["charts"]),
            "message": (
                "Complete automated reporting pipeline finished."
            ),
        })

    # ========================================================
    # REPORT FILE LISTING
    # ========================================================

    def list_reports(self):

        reports = []

        for path in REPORT_DIR.iterdir():

            if not path.is_file():
                continue

            if path.suffix.lower() not in [
                ".pdf",
                ".json",
                ".csv",
            ]:
                continue

            reports.append({
                "filename": path.name,
                "extension": path.suffix.lower(),
                "file_path": str(path),
                "size_bytes": path.stat().st_size,
                "created_at": datetime.fromtimestamp(
                    path.stat().st_mtime
                ).isoformat(),
            })

        reports.sort(
            key=lambda item: item["created_at"],
            reverse=True,
        )

        return reports

    # ========================================================
    # READ REPORT JSON
    # ========================================================

    def read_json_report(self, filename):

        filename = Path(filename).name

        if not filename.endswith(".json"):
            raise ValueError(
                "Only JSON reports can be read."
            )

        path = self.resolve_storage_path(
            REPORT_DIR / filename
        )

        if not path.exists():
            raise FileNotFoundError(
                "Report not found."
            )

        with open(
            path,
            "r",
            encoding="utf-8",
        ) as file:

            return json.load(file)


# ============================================================
# GLOBAL REPORT GENERATOR
# ============================================================

report_generator = PDFReportGenerator()