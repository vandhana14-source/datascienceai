import json
import logging
import uuid
import math
import os
import hashlib

from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from core.config import settings
import joblib
import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)

MODEL_DIR = (
    settings.STORAGE_DIR / "models"
).resolve()

PREDICTION_DIR = (
    settings.STORAGE_DIR / "predictions"
).resolve()

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PREDICTION_DIR.mkdir(
    parents=True,
    exist_ok=True
)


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

        return [
            make_json_safe(v)
            for v in value
        ]

    if isinstance(value, np.ndarray):

        return make_json_safe(
            value.tolist()
        )

    if isinstance(value, np.generic):

        return make_json_safe(
            value.item()
        )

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
            PREDICTION_DIR /
            "prediction_history.json"
        )

        self.max_input_rows = 100000

        self.history_lock = RLock()

    # ========================================================
    # USER-SPECIFIC STORAGE
    # ========================================================

    def get_user_directory(self, user_email):

        if (
            not isinstance(user_email, str)
            or not user_email.strip()
        ):

            raise ValueError(
                "Valid user email is required."
            )

        email_hash = hashlib.sha256(
            user_email.strip().casefold().encode("utf-8")
        ).hexdigest()

        user_directory = (
            PREDICTION_DIR /
            "users" /
            email_hash
        ).resolve()

        users_directory = (
            PREDICTION_DIR /
            "users"
        ).resolve()

        try:

            user_directory.relative_to(
                users_directory
            )

        except ValueError:

            raise ValueError(
                "Invalid user storage directory."
            )

        user_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        return user_directory

    def get_user_model_directory(self, user_email):

        if (
            not isinstance(user_email, str)
            or not user_email.strip()
        ):

            raise ValueError(
                "Authenticated user email is required."
            )

        email_hash = hashlib.sha256(
            user_email.strip().casefold().encode("utf-8")
        ).hexdigest()

        user_model_directory = (
            MODEL_DIR /
            "users" /
            email_hash
        ).resolve()

        users_directory = (
            MODEL_DIR /
            "users"
        ).resolve()

        try:

            user_model_directory.relative_to(
                users_directory
            )

        except ValueError:

            raise ValueError(
                "Invalid model storage directory."
            )

        return user_model_directory

    def get_history_file(self, user_email=None):

        if user_email is None:

            raise ValueError(
                "Authenticated user email is required."
            )

        return (
            self.get_user_directory(user_email)
            / "prediction_history.json"
        )

    # ========================================================
    # STEP 1: USER-SPECIFIC MODEL PATH VALIDATION
    # ========================================================

    def validate_model_path(
        self,
        model_path,
        user_email=None
    ):

        if not user_email or not user_email.strip():

            raise ValueError(
                "Authenticated user email is required."
            )

        if not model_path:

            raise ValueError(
                "Model path is required."
            )

        user_model_directory = (
            self.get_user_model_directory(
                user_email
            )
        )

        model_path = (
            Path(model_path)
            .expanduser()
            .resolve()
        )

        try:

            model_path.relative_to(
                user_model_directory
            )

        except ValueError:

            raise PermissionError(
                "Access denied. This model belongs to another user."
            )

        if not model_path.is_file():

            raise FileNotFoundError(
                f"Trained model not found: {model_path}"
            )

        if model_path.suffix.lower() not in {
            ".joblib",
            ".pkl"
        }:

            raise ValueError(
                "Unsupported model file format."
            )

        return model_path

    # ========================================================
    # STEP 2: LOAD SAVED TRAINED MODEL
    # ========================================================

    def load_model(
        self,
        model_path,
        user_email=None
    ):

        model_path = self.validate_model_path(
            model_path,
            user_email=user_email
        )

        try:

            model = joblib.load(
                model_path
            )

        except Exception as exc:

            logger.exception(
                "Model loading failed."
            )

            raise ValueError(
                f"Could not load trained model: {exc}"
            ) from exc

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

            dataframe = pd.DataFrame(
                [data]
            )

        elif isinstance(data, pd.DataFrame):

            dataframe = data.copy()

        elif isinstance(data, list):

            if not data:

                raise ValueError(
                    "Prediction input is empty."
                )

            if not all(
                isinstance(row, dict)
                for row in data
            ):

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

            raise ValueError(
                "Prediction input is empty."
            )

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
            str(column)
            for column in dataframe.columns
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

        expected_columns = list(
            model.feature_names_in_
        )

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

        dataframe = dataframe[
            expected_columns
        ].copy()

        for column in dataframe.select_dtypes(
            include=["number"]
        ).columns:

            values = pd.to_numeric(
                dataframe[column],
                errors="coerce"
            )

            if np.isinf(
                values.dropna()
            ).any():

                raise ValueError(
                    f"Feature '{column}' contains infinite values."
                )

        return dataframe

    # ========================================================
    # STEP 6: AUTOMATIC INPUT PREPROCESSING
    # ========================================================

    def preprocess_input(self, model, dataframe):

        expected_columns = list(
            model.feature_names_in_
        )

        return dataframe[
            expected_columns
        ].copy()

    # ========================================================
    # STEP 7: CLASSIFICATION PREDICTIONS
    # ========================================================

    def classification_predictions(
        self,
        model,
        dataframe
    ):

        predictions = model.predict(
            dataframe
        )

        result = pd.DataFrame({
            "prediction": predictions
        })

        result["prediction_type"] = "classification"

        return result

    # ========================================================
    # STEP 8: REGRESSION PREDICTIONS
    # ========================================================

    def regression_predictions(
        self,
        model,
        dataframe
    ):

        predictions = model.predict(
            dataframe
        )

        result = pd.DataFrame({
            "prediction": predictions
        })

        result["prediction_type"] = "regression"

        return result

    # ========================================================
    # STEP 9: PROBABILITY AND CONFIDENCE
    # ========================================================

    def calculate_confidence(
        self,
        model,
        dataframe,
        result
    ):

        result["confidence"] = None

        if not hasattr(
            model,
            "predict_proba"
        ):

            return result

        try:

            probabilities = model.predict_proba(
                dataframe
            )

            probabilities = np.asarray(
                probabilities
            )

            if probabilities.ndim != 2:

                return result

            if probabilities.shape[0] != len(result):

                return result

            classes = getattr(
                model,
                "classes_",
                np.arange(
                    probabilities.shape[1]
                )
            )

            if probabilities.shape[1] != len(classes):

                return result

            for index, class_name in enumerate(classes):

                result[
                    f"probability_{class_name}"
                ] = probabilities[:, index]

            confidence = probabilities.max(
                axis=1
            )

            result["confidence"] = confidence

        except Exception:

            logger.exception(
                "Could not calculate prediction probabilities."
            )

        return result

    # ========================================================
    # STEP 10: PREDICTION HISTORY STORAGE
    # ========================================================

    def get_history(self, user_email=None):

        history_file = self.get_history_file(
            user_email
        )

        if not history_file.exists():

            return []

        try:

            with open(
                history_file,
                "r",
                encoding="utf-8"
            ) as file:

                history = json.load(file)

            if not isinstance(history, list):

                raise ValueError(
                    "Prediction history must be a JSON list."
                )

            return history

        except (
            json.JSONDecodeError,
            OSError,
            ValueError
        ):

            logger.exception(
                "Could not read prediction history."
            )

            return []

    def save_history(
        self,
        record,
        user_email=None
    ):

        history_file = self.get_history_file(
            user_email
        )

        with self.history_lock:

            history = self.get_history(
                user_email
            )

            history.append(
                make_json_safe(record)
            )

            temporary_file = history_file.with_name(
                history_file.name
                + "."
                + str(uuid.uuid4())
                + ".tmp"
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
                    history_file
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
        export_format="csv",
        user_email=None
    ):

        if not user_email or not user_email.strip():

            raise ValueError(
                "Authenticated user email is required for export."
            )

        export_format = export_format.lower()

        if export_format not in {
            "csv",
            "json"
        }:

            raise ValueError(
                "Export format must be csv or json."
            )

        safe_id = str(
            uuid.UUID(
                str(prediction_id)
            )
        )

        dataframe = pd.DataFrame(result)

        if dataframe.empty:

            raise ValueError(
                "Cannot export empty prediction results."
            )

        output_directory = self.get_user_directory(
            user_email
        )

        if export_format == "csv":

            output_path = (
                output_directory /
                f"prediction_{safe_id}.csv"
            )

            dataframe.to_csv(
                output_path,
                index=False
            )

        else:

            output_path = (
                output_directory /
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
        export_format="csv",
        user_email=None
    ):

        if not isinstance(user_email, str) or not user_email.strip():

            raise ValueError(
                "Authenticated user email is required for predictions."
            )

        prediction_type = prediction_type.lower()

        if prediction_type not in {
            "single",
            "batch",
            "auto"
        }:

            raise ValueError(
                "Prediction type must be single, batch or auto."
            )

        # =============================================
        # VALIDATE MODEL OWNERSHIP
        # =============================================

        model_path = self.validate_model_path(
            model_path,
            user_email=user_email
        )

        # =============================================
        # LOAD AUTHORIZED MODEL
        # =============================================

        model = self.load_model(
            model_path,
            user_email=user_email
        )

        # =============================================
        # PREPARE INPUT
        # =============================================

        dataframe = self.prepare_input(
            data
        )

        if (
            prediction_type == "single"
            and len(dataframe) != 1
        ):

            raise ValueError(
                "Single prediction requires exactly one input row."
            )

        if (
            prediction_type == "batch"
            and len(dataframe) < 1
        ):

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

        # =============================================
        # GENERATE PREDICTIONS
        # =============================================

        predictions = model.predict(
            dataframe
        )

        result = pd.DataFrame({
            "prediction": predictions
        })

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

        # =============================================
        # CREATE PREDICTION IDENTIFIER
        # =============================================

        prediction_id = str(
            uuid.uuid4()
        )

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
            result.to_dict(
                orient="records"
            )
        )

        # =============================================
        # EXPORT PREDICTION RESULTS
        # =============================================

        download_file = self.export_predictions(
            result_records,
            prediction_id,
            export_format,
            user_email=user_email
        )

        # =============================================
        # SAVE USER-SPECIFIC HISTORY
        # =============================================

        record = {

            "prediction_id": prediction_id,

            "timestamp": timestamp,

            "prediction_type": prediction_type,

            "problem_type": detected_problem_type,

            "model_path": str(model_path),

            "input_rows": int(
                len(dataframe)
            ),

            "output_file": Path(
                download_file
            ).name,

            "export_format": export_format,

            "predictions": result_records

        }

        self.save_history(
            record,
            user_email=user_email
        )

        # =============================================
        # RETURN RESULTS
        # =============================================

        return {

            "status": "success",

            "prediction_id": prediction_id,

            "prediction_type": prediction_type,

            "problem_type": detected_problem_type,

            "total_predictions": int(
                len(result)
            ),

            "results": result_records,

            "download_file": download_file,

            "history_saved": True

        }

    # ========================================================
    # SINGLE PREDICTION
    # ========================================================

    def predict_single(
        self,
        model_path,
        data,
        user_email=None
    ):

        return self.generate_predictions(

            model_path=model_path,

            data=data,

            prediction_type="single",

            user_email=user_email

        )

    # ========================================================
    # BATCH PREDICTION
    # ========================================================

    def predict_batch(
        self,
        model_path,
        data,
        user_email=None
    ):

        return self.generate_predictions(

            model_path=model_path,

            data=data,

            prediction_type="batch",

            user_email=user_email

        )

    # ========================================================
    # PREDICTION HISTORY SEARCH
    # ========================================================

    def get_prediction_by_id(
        self,
        prediction_id,
        user_email=None
    ):

        history = self.get_history(
            user_email
        )

        for record in history:

            if record.get("prediction_id") == prediction_id:

                return record

        return None

    # ========================================================
    # PREDICTION HISTORY SUMMARY
    # ========================================================

    def get_history_summary(
        self,
        user_email=None
    ):

        history = self.get_history(
            user_email
        )

        total_predictions = sum(
            record.get("input_rows", 0)
            for record in history
        )

        return {

            "total_prediction_runs": len(
                history
            ),

            "total_predictions": total_predictions,

            "single_predictions": sum(
                1 for record in history
                if record.get("prediction_type") == "single"
            ),

            "batch_predictions": sum(
                1 for record in history
                if record.get("prediction_type") == "batch"
            ),

            "history_file": str(
                self.get_history_file(user_email)
            )

        }


# ============================================================
# GLOBAL INSTANCE
# ============================================================

prediction_engine = PredictionEngine()