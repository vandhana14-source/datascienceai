import json
import logging
import re
import uuid
import warnings

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone

from sklearn.model_selection import (
    cross_validate,
    StratifiedKFold,
    KFold
)

from sklearn.inspection import permutation_importance

from sklearn.preprocessing import label_binarize

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)


logger = logging.getLogger(__name__)

warnings.filterwarnings(
    "ignore",
    category=UserWarning
)


# =====================================================
# STORAGE CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "storage" / "reports"

CHART_DIR = PROJECT_ROOT / "storage" / "charts"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHART_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================================
# JSON SAFE CONVERSION
# =====================================================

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

        return make_json_safe(
            value.tolist()
        )

    if isinstance(value, np.generic):

        return value.item()

    if isinstance(value, (pd.Timestamp, datetime)):

        return value.isoformat()

    if isinstance(value, Path):

        return str(value)

    if isinstance(value, float) and not np.isfinite(value):

        return None

    return value


# =====================================================
# MODEL EVALUATOR
# =====================================================

class ModelEvaluator:

    def __init__(self):

        self.results = {}

        self.comparison_results = []

        self.best_model = None

        self.best_model_name = None

        self.evaluation_id = None

    # =================================================
    # 1. INPUT VALIDATION
    # =================================================

    def validate_inputs(
        self,
        model,
        X,
        y,
        problem_type
    ):

        if not isinstance(X, pd.DataFrame):

            X = pd.DataFrame(X)

        if not isinstance(y, pd.Series):

            y = pd.Series(
                y,
                index=X.index
            )

        if len(X) != len(y):

            raise ValueError(
                "Feature and target row counts do not match."
            )

        if not X.index.equals(y.index):

            raise ValueError(
                "Feature and target indexes do not match."
            )

        if X.empty:

            raise ValueError(
                "Feature dataset is empty."
            )

        if y.isna().any():

            raise ValueError(
                "Target contains missing values."
            )

        if problem_type not in (
            "classification",
            "regression"
        ):

            raise ValueError(
                "Unsupported problem type."
            )

        if problem_type == "classification":

            if y.nunique() < 2:

                raise ValueError(
                    "Classification requires at least two classes."
                )

        if problem_type == "regression":

            y = pd.to_numeric(
                y,
                errors="coerce"
            )

            if y.isna().any():

                raise ValueError(
                    "Regression target must contain numeric values."
                )

            if y.nunique() < 2:

                raise ValueError(
                    "Regression requires at least two target values."
                )

        if not hasattr(model, "predict"):

            raise ValueError(
                "Model must implement predict()."
            )

        return X, y

    # =================================================
    # 2. CLASSIFICATION METRICS
    # =================================================

    def evaluate_classification(
        self,
        y_true,
        predictions,
        model=None,
        X_test=None
    ):

        labels = list(
            pd.unique(
                pd.concat([
                    pd.Series(y_true),
                    pd.Series(predictions)
                ])
            )
        )

        metrics = {

            "accuracy": float(
                accuracy_score(
                    y_true,
                    predictions
                )
            ),

            "precision_weighted": float(
                precision_score(
                    y_true,
                    predictions,
                    average="weighted",
                    zero_division=0
                )
            ),

            "recall_weighted": float(
                recall_score(
                    y_true,
                    predictions,
                    average="weighted",
                    zero_division=0
                )
            ),

            "f1_weighted": float(
                f1_score(
                    y_true,
                    predictions,
                    average="weighted",
                    zero_division=0
                )
            ),

            "precision_macro": float(
                precision_score(
                    y_true,
                    predictions,
                    average="macro",
                    zero_division=0
                )
            ),

            "recall_macro": float(
                recall_score(
                    y_true,
                    predictions,
                    average="macro",
                    zero_division=0
                )
            ),

            "f1_macro": float(
                f1_score(
                    y_true,
                    predictions,
                    average="macro",
                    zero_division=0
                )
            ),

            "confusion_matrix": confusion_matrix(
                y_true,
                predictions,
                labels=labels
            ).tolist(),

            "class_labels": [
                str(label)
                for label in labels
            ],

            "classification_report": classification_report(
                y_true,
                predictions,
                output_dict=True,
                zero_division=0
            )

        }

        # ROC-AUC and probability metrics.

        if (
            model is not None
            and X_test is not None
            and hasattr(model, "predict_proba")
        ):

            try:

                probabilities = model.predict_proba(
                    X_test
                )

                model_classes = model.classes_

                if len(model_classes) == 2:

                    metrics["roc_auc"] = float(
                        roc_auc_score(
                            y_true,
                            probabilities[:, 1],
                            labels=model_classes
                        )
                    )

                    metrics["average_precision"] = float(
                        average_precision_score(
                            np.asarray(y_true) == model_classes[1],
                            probabilities[:, 1]
                        )
                    )

                elif len(model_classes) > 2:

                    metrics["roc_auc_ovr_weighted"] = float(
                        roc_auc_score(
                            y_true,
                            probabilities,
                            labels=model_classes,
                            multi_class="ovr",
                            average="weighted"
                        )
                    )

                    metrics["roc_auc_ovo_weighted"] = float(
                        roc_auc_score(
                            y_true,
                            probabilities,
                            labels=model_classes,
                            multi_class="ovo",
                            average="weighted"
                        )
                    )

            except Exception as error:

                logger.warning(
                    "Probability metrics unavailable: %s",
                    error
                )

        return metrics

    # =================================================
    # 3. REGRESSION METRICS
    # =================================================

    def evaluate_regression(
        self,
        y_true,
        predictions
    ):

        mse = mean_squared_error(
            y_true,
            predictions
        )

        return {

            "mae": float(
                mean_absolute_error(
                    y_true,
                    predictions
                )
            ),

            "mse": float(mse),

            "rmse": float(
                np.sqrt(mse)
            ),

            "r2": float(
                r2_score(
                    y_true,
                    predictions
                )
            ),

            "mean_actual": float(
                np.mean(y_true)
            ),

            "mean_predicted": float(
                np.mean(predictions)
            )

        }

    # =================================================
    # 4. CROSS VALIDATION PERFORMANCE
    # =================================================

    def cross_validate_model(
        self,
        model,
        X,
        y,
        problem_type,
        folds=5
    ):

        if len(X) < 2:

            raise ValueError(
                "Not enough samples for cross-validation."
            )

        if problem_type == "classification":

            minimum_class_count = int(
                y.value_counts().min()
            )

            actual_folds = min(
                folds,
                minimum_class_count
            )

            if actual_folds < 2:

                raise ValueError(
                    "Each class needs at least two samples."
                )

            cv = StratifiedKFold(

                n_splits=actual_folds,

                shuffle=True,

                random_state=42

            )

            scoring = [

                "accuracy",

                "precision_weighted",

                "recall_weighted",

                "f1_weighted"

            ]

        elif problem_type == "regression":

            actual_folds = min(
                folds,
                len(X)
            )

            if actual_folds < 2:

                raise ValueError(
                    "Not enough samples for cross-validation."
                )

            cv = KFold(

                n_splits=actual_folds,

                shuffle=True,

                random_state=42

            )

            scoring = [

                "neg_mean_absolute_error",

                "neg_mean_squared_error",

                "neg_root_mean_squared_error",

                "r2"

            ]

        else:

            raise ValueError(
                "Unsupported problem type."
            )

        scores = cross_validate(

            clone(model),

            X,

            y,

            cv=cv,

            scoring=scoring,

            n_jobs=1,

            error_score="raise"

        )

        report = {

            "folds": actual_folds,

            "metrics": {}

        }

        for metric in scoring:

            values = scores[
                f"test_{metric}"
            ]

            if metric.startswith("neg_"):

                values = -values

                metric_name = metric.replace(
                    "neg_",
                    ""
                )

            else:

                metric_name = metric

            report["metrics"][metric_name] = {

                "mean": float(
                    np.mean(values)
                ),

                "standard_deviation": float(
                    np.std(values)
                ),

                "individual_scores": [
                    float(value)
                    for value in values
                ]

            }

        self.results["cross_validation"] = report

        return report

    # =================================================
    # 5. CONFUSION MATRIX ANALYSIS
    # =================================================

    def analyze_confusion_matrix(
        self,
        y_true,
        predictions
    ):

        labels = list(
            pd.unique(
                pd.concat([
                    pd.Series(y_true),
                    pd.Series(predictions)
                ])
            )
        )

        matrix = confusion_matrix(
            y_true,
            predictions,
            labels=labels
        )

        report = {

            "labels": [
                str(label)
                for label in labels
            ],

            "matrix": matrix.tolist(),

            "total_predictions": int(
                matrix.sum()
            ),

            "correct_predictions": int(
                np.trace(matrix)
            ),

            "incorrect_predictions": int(
                matrix.sum() - np.trace(matrix)
            )

        }

        self.results["confusion_matrix_analysis"] = report

        return report

    # =================================================
    # 6. ROC CURVE AND AUC
    # =================================================

    def generate_roc_analysis(
        self,
        model,
        X_test,
        y_test,
        dataset_name="dataset"
    ):

        if not hasattr(
            model,
            "predict_proba"
        ) and not hasattr(
            model,
            "decision_function"
        ):

            return {
                "status": "unavailable",
                "reason": "Model does not provide probability or decision scores."
            }

        classes = np.asarray(
            model.classes_
        )

        if len(classes) < 2:

            return {
                "status": "unavailable",
                "reason": "ROC requires at least two classes."
            }

        try:

            if hasattr(model, "predict_proba"):

                scores = model.predict_proba(
                    X_test
                )

            else:

                scores = model.decision_function(
                    X_test
                )

            plt.figure(figsize=(8, 6))

            results = {}

            if len(classes) == 2:

                if np.asarray(scores).ndim == 2:

                    scores = scores[:, 1]

                positive_class = classes[1]

                binary_y = (
                    np.asarray(y_test) == positive_class
                ).astype(int)

                if len(np.unique(binary_y)) < 2:

                    raise ValueError(
                        "Test data must contain both classes for ROC."
                    )

                fpr, tpr, thresholds = roc_curve(
                    binary_y,
                    scores
                )

                auc_value = roc_auc_score(
                    binary_y,
                    scores
                )

                plt.plot(
                    fpr,
                    tpr,
                    label=f"AUC = {auc_value:.4f}"
                )

                results = {

                    "type": "binary",

                    "auc": float(auc_value),

                    "positive_class": str(
                        positive_class
                    )

                }

            else:

                binary_y = label_binarize(
                    y_test,
                    classes=classes
                )

                auc_values = []

                for index, class_name in enumerate(classes):

                    if len(
                        np.unique(
                            binary_y[:, index]
                        )
                    ) < 2:

                        continue

                    fpr, tpr, _ = roc_curve(

                        binary_y[:, index],

                        scores[:, index]

                    )

                    auc_value = roc_auc_score(

                        binary_y[:, index],

                        scores[:, index]

                    )

                    auc_values.append(
                        auc_value
                    )

                    plt.plot(

                        fpr,

                        tpr,

                        label=(
                            f"Class {class_name}: "
                            f"AUC={auc_value:.3f}"
                        )

                    )

                results = {

                    "type": "multiclass",

                    "class_auc": [
                        float(value)
                        for value in auc_values
                    ],

                    "mean_auc": (
                        float(np.mean(auc_values))
                        if auc_values
                        else None
                    )

                }

            plt.plot(
                [0, 1],
                [0, 1],
                linestyle="--"
            )

            plt.xlabel("False Positive Rate")

            plt.ylabel("True Positive Rate")

            plt.title("ROC Curve")

            plt.legend()

            plt.tight_layout()

            filename = (
                f"{self.safe_filename(dataset_name)}_"
                f"{self.evaluation_id}_roc.png"
            )

            path = CHART_DIR / filename

            plt.savefig(
                path,
                dpi=150
            )

            plt.close()

            results["status"] = "success"

            results["chart_path"] = str(path)

            self.results["roc_analysis"] = results

            return results

        except Exception as error:

            plt.close()

            logger.exception(
                "ROC analysis failed."
            )

            return {

                "status": "failed",

                "error": str(error)

            }

    # =================================================
    # 7. PRECISION RECALL ANALYSIS
    # =================================================

    def generate_precision_recall_analysis(
        self,
        model,
        X_test,
        y_test,
        dataset_name="dataset"
    ):

        if not hasattr(
            model,
            "predict_proba"
        ):

            return {

                "status": "unavailable",

                "reason": "Model does not provide predict_proba()."

            }

        try:

            probabilities = model.predict_proba(
                X_test
            )

            classes = model.classes_

            plt.figure(figsize=(8, 6))

            results = {}

            if len(classes) == 2:

                binary_y = (
                    np.asarray(y_test) == classes[1]
                ).astype(int)

                precision, recall, thresholds = (
                    precision_recall_curve(
                        binary_y,
                        probabilities[:, 1]
                    )
                )

                ap = average_precision_score(
                    binary_y,
                    probabilities[:, 1]
                )

                plt.plot(

                    recall,

                    precision,

                    label=f"AP = {ap:.4f}"

                )

                results = {

                    "type": "binary",

                    "average_precision": float(ap)

                }

            else:

                class_results = []

                for index, class_name in enumerate(classes):

                    binary_y = (
                        np.asarray(y_test) == class_name
                    ).astype(int)

                    if len(np.unique(binary_y)) < 2:

                        continue

                    precision, recall, _ = (
                        precision_recall_curve(
                            binary_y,
                            probabilities[:, index]
                        )
                    )

                    ap = average_precision_score(

                        binary_y,

                        probabilities[:, index]

                    )

                    class_results.append({

                        "class": str(class_name),

                        "average_precision": float(ap)

                    })

                    plt.plot(

                        recall,

                        precision,

                        label=f"Class {class_name}: AP={ap:.3f}"

                    )

                results = {

                    "type": "multiclass",

                    "classes": class_results

                }

            plt.xlabel("Recall")

            plt.ylabel("Precision")

            plt.title("Precision-Recall Curve")

            plt.legend()

            plt.tight_layout()

            filename = (
                f"{self.safe_filename(dataset_name)}_"
                f"{self.evaluation_id}_precision_recall.png"
            )

            path = CHART_DIR / filename

            plt.savefig(
                path,
                dpi=150
            )

            plt.close()

            results["status"] = "success"

            results["chart_path"] = str(path)

            self.results[
                "precision_recall_analysis"
            ] = results

            return results

        except Exception as error:

            plt.close()

            logger.exception(
                "Precision-recall analysis failed."
            )

            return {

                "status": "failed",

                "error": str(error)

            }

    # =================================================
    # 8. FEATURE IMPORTANCE
    # =================================================

    def get_feature_importance(
        self,
        model,
        X,
        y,
        problem_type,
        top_n=20
    ):

        scoring = (

            "f1_weighted"

            if problem_type == "classification"

            else "r2"

        )

        importance_result = permutation_importance(

            model,

            X,

            y,

            n_repeats=5,

            random_state=42,

            n_jobs=1,

            scoring=scoring

        )

        importance = pd.DataFrame({

            "feature": X.columns.astype(str),

            "importance": importance_result.importances_mean,

            "standard_deviation": importance_result.importances_std

        })

        importance = importance.sort_values(

            by="importance",

            ascending=False

        )

        importance = importance.head(
            top_n
        )

        result = importance.to_dict(
            orient="records"
        )

        result = make_json_safe(
            result
        )

        self.results["feature_importance"] = result

        return result

    # =================================================
    # 9. MODEL PERFORMANCE COMPARISON
    # =================================================

    def compare_models(
        self,
        model_results,
        problem_type
    ):

        if problem_type not in (
            "classification",
            "regression"
        ):

            raise ValueError(
                "Unsupported problem type."
            )

        successful = []

        for item in model_results:

            if item.get("status") != "success":

                continue

            metrics = item.get(
                "metrics",
                {}
            )

            score = (

                metrics.get("f1_weighted", 0)

                if problem_type == "classification"

                else metrics.get("r2", -float("inf"))

            )

            successful.append({

                "model_name": item.get(
                    "model_name",
                    "Unknown"
                ),

                "metrics": metrics,

                "selection_score": float(score)

            })

        successful.sort(

            key=lambda item: item["selection_score"],

            reverse=True

        )

        for rank, item in enumerate(
            successful,
            start=1
        ):

            item["rank"] = rank

        self.comparison_results = successful

        self.results["model_comparison"] = successful

        return successful

    # =================================================
    # 10. BEST MODEL SELECTION
    # =================================================

    def select_best_model(
        self,
        model_results,
        problem_type
    ):

        ranked = self.compare_models(
            model_results,
            problem_type
        )

        if not ranked:

            raise ValueError(
                "No successful models available for selection."
            )

        best_result = ranked[0]

        self.best_model_name = best_result[
            "model_name"
        ]

        self.results["best_model"] = {

            "model_name": self.best_model_name,

            "selection_score": best_result[
                "selection_score"
            ],

            "metrics": best_result["metrics"],

            "selection_metric": (

                "f1_weighted"

                if problem_type == "classification"

                else "r2"

            )

        }

        return self.results["best_model"]

    # =================================================
    # FILE NAMING
    # =================================================

    def safe_filename(self, value):

        value = Path(
            str(value)
        ).stem

        value = re.sub(
            r"[^a-zA-Z0-9_-]+",
            "_",
            value
        )

        return value.strip("_")[:60] or "dataset"

    # =================================================
    # 11. EVALUATION REPORT GENERATION
    # =================================================

    def save_report(
        self,
        dataset_name="dataset",
        model_name="model"
    ):

        safe_dataset = self.safe_filename(
            dataset_name
        )

        safe_model = self.safe_filename(
            model_name
        )

        report_path = (

            REPORT_DIR /

            f"{safe_dataset}_{safe_model}_"
            f"{self.evaluation_id}_evaluation.json"

        )

        report = make_json_safe(
            self.results
        )

        with open(

            report_path,

            "w",

            encoding="utf-8"

        ) as file:

            json.dump(

                report,

                file,

                indent=4,

                allow_nan=False

            )

        return str(report_path)

    # =================================================
    # 12. COMPLETE EVALUATION PIPELINE
    # =================================================

    def evaluate(
        self,
        model,
        X_test,
        y_test,
        problem_type,
        dataset_name="dataset",
        model_name="model",
        training_X=None,
        training_y=None,
        run_cross_validation=False,
        generate_charts=True,
        calculate_feature_importance=True
    ):

        self.results = {}

        self.evaluation_id = uuid.uuid4().hex[:10]

        # Validate.

        X_test, y_test = self.validate_inputs(

            model,

            X_test,

            y_test,

            problem_type

        )

        logger.info(
            "Starting model evaluation."
        )

        # Predictions.

        predictions = model.predict(
            X_test
        )

        # Classification.

        if problem_type == "classification":

            metrics = self.evaluate_classification(

                y_test,

                predictions,

                model,

                X_test

            )

            confusion_report = (
                self.analyze_confusion_matrix(
                    y_test,
                    predictions
                )
            )

        # Regression.

        else:

            metrics = self.evaluate_regression(

                y_test,

                predictions

            )

            confusion_report = None

        self.results["metrics"] = metrics

        self.results["problem_type"] = problem_type

        self.results["model_name"] = model_name

        self.results["dataset_name"] = dataset_name

        self.results["evaluation_id"] = self.evaluation_id

        self.results["evaluated_at"] = datetime.now(
            timezone.utc
        ).isoformat()

        # Cross-validation.

        if run_cross_validation:

            if training_X is None or training_y is None:

                raise ValueError(
                    "training_X and training_y are required "
                    "for cross-validation."
                )

            self.cross_validate_model(

                model,

                training_X,

                training_y,

                problem_type

            )

        # ROC and precision-recall.

        if (
            problem_type == "classification"
            and generate_charts
        ):

            self.generate_roc_analysis(

                model,

                X_test,

                y_test,

                dataset_name

            )

            self.generate_precision_recall_analysis(

                model,

                X_test,

                y_test,

                dataset_name

            )

        # Feature importance.

        if calculate_feature_importance:

            try:

                self.get_feature_importance(

                    model,

                    X_test,

                    y_test,

                    problem_type

                )

            except Exception as error:

                logger.warning(
                    "Feature importance unavailable: %s",
                    error
                )

                self.results["feature_importance"] = {

                    "status": "unavailable",

                    "reason": str(error)

                }

        # Final summary.

        self.results["summary"] = {

            "status": "success",

            "model_name": model_name,

            "problem_type": problem_type,

            "test_rows": int(len(X_test)),

            "total_metrics": len(metrics)

        }

        report_path = self.save_report(

            dataset_name,

            model_name

        )

        self.results["report_path"] = report_path

        return make_json_safe(
            self.results
        )


# =====================================================
# GLOBAL INSTANCE
# =====================================================

model_evaluator = ModelEvaluator()