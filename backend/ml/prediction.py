import json
import logging
import uuid
import math
import os

from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = (PROJECT_ROOT / "storage" / "models").resolve()
PREDICTION_DIR = (PROJECT_ROOT / "storage" / "predictions").resolve()

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# JSON SAFETY
# ============================================================

def make_json_safe(value):

    if isinstance(value, dict):
        return {
            str(k): make_json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [make_json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, np.generic):
        return make_json_safe(value.item())

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, float) and not math.isfinite(value):
        return None

    if value is pd.NA or value is pd.NaT:
        return None

    return value


# ============================================================
# PREDICTION ENGINE
# ============================================================

class PredictionEngine:

    def __init__(self):

        self.history_file = (
            PREDICTION_DIR / "prediction_history.json"
        )

        self.max_input_rows = 100000

    # ========================================================
    # STEP 1: MODEL PATH VALIDATION
    # ========================================================

    def validate_model_path(self, model_path):

        if not model_path:
            raise ValueError("Model path is required.")

        model_path = Path(model_path).expanduser().resolve()

        try:
            model_path.relative_to(MODEL_DIR)
        except ValueError:
            raise ValueError(
                "Model path must be inside the models directory."
            )

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Trained model not found: {model_path}"
            )

        if model_path.suffix.lower() not in {".joblib", ".pkl"}:
            raise ValueError(
                "Unsupported model file format."
            )

        return model_path

    # ========================================================
    # STEP 2: LOAD SAVED TRAINED MODEL
    # ========================================================

    def load_model(self, model_path):

        model_path = self.validate_model_path(model_path)

        try:

            model = joblib.load(model_path)

        except Exception as exc:

            logger.exception("Model loading failed.")

            raise ValueError(
                f"Could not load trained model: {exc}"
            )

        if not hasattr(model, "predict"):
            raise ValueError(
                "Loaded object is not a valid prediction model."
            )

        if not hasattr(model, "feature_names_in_"):
            raise ValueError(
                "Model does not contain feature metadata. "
                "Train the model using a pandas DataFrame."
            )

        return model

    # ========================================================
    # STEP 3: SINGLE RECORD INPUT
    # ========================================================

    def prepare_input(self, data):

        if isinstance(data, dict):

            dataframe = pd.DataFrame([data])

        elif isinstance(data, pd.DataFrame):

            dataframe = data.copy()

        elif isinstance(data, list):

            if not data:
                raise ValueError("Prediction input is empty.")

            if not all(isinstance(row, dict) for row in data):
                raise ValueError(
                    "List input must contain dictionaries."
                )

            dataframe = pd.DataFrame(data)

        else:

            raise ValueError(
                "Input must be a dictionary, list of dictionaries, "
                "or pandas DataFrame."
            )

        if dataframe.empty:
            raise ValueError("Prediction input is empty.")

        if len(dataframe) > self.max_input_rows:
            raise ValueError(
                f"Maximum supported input rows: {self.max_input_rows}"
            )

        if dataframe.columns.duplicated().any():
            raise ValueError(
                "Input contains duplicate column names."
            )

        if dataframe.columns.isna().any():
            raise ValueError(
                "Input contains an empty column name."
            )

        dataframe.columns = [
            str(column) for column in dataframe.columns
        ]

        if dataframe.isna().all(axis=1).any():
            raise ValueError(
                "Input contains completely empty rows."
            )

        return dataframe

    # ========================================================
    # STEP 4: BATCH PREDICTION INPUT
    # ========================================================

    def prepare_batch_input(self, data):

        dataframe = self.prepare_input(data)

        if len(dataframe) < 2:
            logger.info(
                "Batch input contains only one record."
            )

        return dataframe

    # ========================================================
    # STEP 5: INPUT VALIDATION
    # ========================================================

    def validate_input(self, model, dataframe):

        expected_columns = list(model.feature_names_in_)

        if not expected_columns:
            raise ValueError(
                "Model does not have required feature columns."
            )

        missing_columns = [
            column
            for column in expected_columns
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required features: {missing_columns}"
            )

        extra_columns = [
            column
            for column in dataframe.columns
            if column not in expected_columns
        ]

        if extra_columns:
            logger.warning(
                "Ignoring extra input columns: %s",
                extra_columns
            )

        dataframe = dataframe[expected_columns].copy()

        # Reject infinite numeric values.
        for column in dataframe.select_dtypes(
            include=["number"]
        ).columns:

            values = pd.to_numeric(
                dataframe[column],
                errors="coerce"
            )

            if np.isinf(values.dropna()).any():
                raise ValueError(
                    f"Feature '{column}' contains infinite values."
                )

        return dataframe

    # ========================================================
    # STEP 6: AUTOMATIC INPUT PREPROCESSING
    # ========================================================

    def preprocess_input(self, model, dataframe):

        # The saved sklearn Pipeline performs the fitted
        # preprocessing steps automatically during predict().
        #
        # This avoids fitting new preprocessing transformations
        # on prediction data and preserves training consistency.

        expected_columns = list(model.feature_names_in_)

        dataframe = dataframe[expected_columns].copy()

        return dataframe

    # ========================================================
    # STEP 7: CLASSIFICATION PREDICTIONS
    # ========================================================

    def classification_predictions(self, model, dataframe):

        predictions = model.predict(dataframe)

        result = pd.DataFrame({
            "prediction": predictions
        })

        result["prediction_type"] = "classification"

        return result

    # ========================================================
    # STEP 8: REGRESSION PREDICTIONS
    # ========================================================

    def regression_predictions(self, model, dataframe):

        predictions = model.predict(dataframe)

        result = pd.DataFrame({
            "prediction": predictions
        })

        result["prediction_type"] = "regression"

        return result

    # ========================================================
    # STEP 9: PROBABILITY AND CONFIDENCE
    # ========================================================

    def calculate_confidence(self, model, dataframe, result):

        result["confidence"] = None

        if not hasattr(model, "predict_proba"):
            return result

        try:

            probabilities = model.predict_proba(dataframe)

            probabilities = np.asarray(probabilities)

            if probabilities.ndim != 2:
                return result

            if probabilities.shape[0] != len(result):
                return result

            classes = getattr(
                model,
                "classes_",
                np.arange(probabilities.shape[1])
            )

            if probabilities.shape[1] != len(classes):
                return result

            for index, class_name in enumerate(classes):

                result[
                    f"probability_{class_name}"
                ] = probabilities[:, index]

            confidence = probabilities.max(axis=1)

            result["confidence"] = confidence

        except Exception:

            logger.exception(
                "Could not calculate prediction probabilities."
            )

        return result

    # ========================================================
    # STEP 10: PREDICTION HISTORY STORAGE
    # ========================================================

    def get_history(self):

        if not self.history_file.exists():
            return []

        try:

            with open(
                self.history_file,
                "r",
                encoding="utf-8"
            ) as file:

                history = json.load(file)

            if not isinstance(history, list):
                raise ValueError(
                    "Prediction history must be a JSON list."
                )

            return history

        except (json.JSONDecodeError, OSError, ValueError):

            logger.exception(
                "Could not read prediction history."
            )

            return []

    def save_history(self, record):

        history = self.get_history()

        history.append(
            make_json_safe(record)
        )

        temporary_file = self.history_file.with_suffix(
            ".tmp"
        )

        try:

            with open(
                temporary_file,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    history,
                    file,
                    indent=4,
                    ensure_ascii=False,
                    allow_nan=False
                )

            os.replace(
                temporary_file,
                self.history_file
            )

        except Exception:

            if temporary_file.exists():
                temporary_file.unlink()

            logger.exception(
                "Could not save prediction history."
            )

            raise

        return True

    # ========================================================
    # STEP 11: PREDICTION RESULT EXPORT
    # ========================================================

    def export_predictions(
        self,
        result,
        prediction_id,
        export_format="csv"
    ):

        export_format = export_format.lower()

        if export_format not in {"csv", "json"}:
            raise ValueError(
                "Export format must be csv or json."
            )

        safe_id = str(uuid.UUID(str(prediction_id)))

        dataframe = pd.DataFrame(result)

        if dataframe.empty:
            raise ValueError(
                "Cannot export empty prediction results."
            )

        if export_format == "csv":

            output_path = (
                PREDICTION_DIR /
                f"prediction_{safe_id}.csv"
            )

            dataframe.to_csv(
                output_path,
                index=False
            )

        else:

            output_path = (
                PREDICTION_DIR /
                f"prediction_{safe_id}.json"
            )

            with open(
                output_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    make_json_safe(result),
                    file,
                    indent=4,
                    ensure_ascii=False,
                    allow_nan=False
                )

        return str(output_path)

    # ========================================================
    # MAIN PREDICTION WORKFLOW
    # ========================================================

    def generate_predictions(
        self,
        model_path,
        data,
        prediction_type="single",
        export_format="csv"
    ):

        prediction_type = prediction_type.lower()

        if prediction_type not in {"single", "batch", "auto"}:
            raise ValueError(
                "Prediction type must be single, batch or auto."
            )

        model_path = self.validate_model_path(model_path)

        model = self.load_model(model_path)

        dataframe = self.prepare_input(data)

        if prediction_type == "single" and len(dataframe) != 1:
            raise ValueError(
                "Single prediction requires exactly one input row."
            )

        if prediction_type == "batch" and len(dataframe) < 1:
            raise ValueError(
                "Batch prediction requires at least one input row."
            )

        dataframe = self.validate_input(
            model,
            dataframe
        )

        dataframe = self.preprocess_input(
            model,
            dataframe
        )

        # Predict using the fitted model pipeline.
        predictions = model.predict(dataframe)

        result = pd.DataFrame({
            "prediction": predictions
        })

        # Determine task type from the model output.
        # Probability availability is not used as the only
        # indicator because some classifiers lack predict_proba.

        model_classes = getattr(
            model,
            "classes_",
            None
        )

        if model_classes is not None:

            detected_problem_type = "classification"

            result["prediction_type"] = "classification"

            result = self.calculate_confidence(
                model,
                dataframe,
                result
            )

        else:

            detected_problem_type = "regression"

            result["prediction_type"] = "regression"

            result["confidence"] = None

        prediction_id = str(uuid.uuid4())

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        result.insert(
            0,
            "prediction_id",
            prediction_id
        )

        result.insert(
            1,
            "timestamp",
            timestamp
        )

        result = result.replace(
            [np.inf, -np.inf],
            np.nan
        )

        result_records = make_json_safe(
            result.to_dict(orient="records")
        )

        download_file = self.export_predictions(
            result_records,
            prediction_id,
            export_format
        )

        record = {
            "prediction_id": prediction_id,
            "timestamp": timestamp,
            "prediction_type": prediction_type,
            "problem_type": detected_problem_type,
            "model_path": str(model_path),
            "input_rows": int(len(dataframe)),
            "output_file": Path(download_file).name,
            "export_format": export_format,
            "predictions": result_records
        }

        self.save_history(record)

        return {
            "status": "success",
            "prediction_id": prediction_id,
            "prediction_type": prediction_type,
            "problem_type": detected_problem_type,
            "total_predictions": int(len(result)),
            "results": result_records,
            "download_file": download_file,
            "history_saved": True
        }

    # ========================================================
    # SINGLE PREDICTION
    # ========================================================

    def predict_single(self, model_path, data):

        return self.generate_predictions(
            model_path=model_path,
            data=data,
            prediction_type="single"
        )

    # ========================================================
    # BATCH PREDICTION
    # ========================================================

    def predict_batch(self, model_path, data):

        return self.generate_predictions(
            model_path=model_path,
            data=data,
            prediction_type="batch"
        )

    # ========================================================
    # PREDICTION HISTORY SEARCH
    # ========================================================

    def get_prediction_by_id(self, prediction_id):

        history = self.get_history()

        for record in history:

            if record.get("prediction_id") == prediction_id:
                return record

        return None

    # ========================================================
    # PREDICTION HISTORY SUMMARY
    # ========================================================

    def get_history_summary(self):

        history = self.get_history()

        total_predictions = sum(
            record.get("input_rows", 0)
            for record in history
        )

        return {
            "total_prediction_runs": len(history),
            "total_predictions": total_predictions,
            "single_predictions": sum(
                1 for record in history
                if record.get("prediction_type") == "single"
            ),
            "batch_predictions": sum(
                1 for record in history
                if record.get("prediction_type") == "batch"
            ),
            "history_file": str(self.history_file)
        }


# ============================================================
# GLOBAL INSTANCE
# ============================================================

prediction_engine = PredictionEngine()
