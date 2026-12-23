import logging
import threading
import traceback
import uuid
import math
import hashlib
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from datetime import datetime, date

import pandas as pd

from data.collection import dataset_collection
from data.preprocessing import preprocessor
from data.eda import eda_engine

from ml.features import feature_engineer
from ml.automl import AutoMLEngine
from ml.evaluation import model_evaluator

from core.database import SessionLocal, ProjectRecord


logger = logging.getLogger(__name__)


# =========================================
# DATA SCIENCE ORCHESTRATOR
# =========================================

class DataScienceOrchestrator:

    def __init__(self):

        self.jobs = {}

        self.lock = threading.Lock()

        self.executor = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="datascience-workflow"
        )

    # =========================================
    # JSON SAFE CONVERSION
    # =========================================

    def make_json_safe(self, value):

        if value is None:
            return None

        if isinstance(value, (str, int, bool)):
            return value

        if isinstance(value, float):

            return (
                value
                if math.isfinite(value)
                else None
            )

        if isinstance(value, (datetime, date)):
            return value.isoformat()

        if isinstance(value, Path):
            return str(value)

        if isinstance(value, pd.DataFrame):

            return value.to_dict(
                orient="records"
            )

        if isinstance(value, pd.Series):
            return value.tolist()

        if isinstance(value, dict):

            return {
                str(key): self.make_json_safe(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple, set)):

            return [
                self.make_json_safe(item)
                for item in value
            ]

        if hasattr(value, "tolist"):

            return self.make_json_safe(
                value.tolist()
            )

        if hasattr(value, "item"):

            return self.make_json_safe(
                value.item()
            )

        return str(value)

    # =========================================
    # SAVE WORKFLOW TO DATABASE
    # =========================================

    def persist_job(self, job_id):

        job = self.get_workflow(job_id)

        if job is None:
            return

        user_email = job.get("user_email")

        if not user_email:
            logger.error(
                "Workflow has no owner: %s",
                job_id
            )
            return

        db = SessionLocal()

        try:

            record = (
                db.query(ProjectRecord)
                .filter(
                    ProjectRecord.job_id == job_id
                )
                .first()
            )

            if record is None:

                record = ProjectRecord(
                    job_id=job_id,
                    user_email=user_email,
                    prompt=job["prompt"]
                )

                db.add(record)

            elif record.user_email != user_email:

                raise ValueError(
                    "Project ownership mismatch."
                )

            record.prompt = job["prompt"]
            record.status = job["status"]
            record.progress = job["progress"]
            record.current_step = job["current_step"]

            record.results = self.make_json_safe(
                job.get("results", {})
            )

            record.error = job.get("error")

            db.commit()

        except Exception:

            db.rollback()

            logger.exception(
                "Could not persist workflow: %s",
                job_id
            )

        finally:
            db.close()

    # =========================================
    # CREATE WORKFLOW
    # =========================================

    def create_workflow(
        self,
        prompt,
        model=None,
        user_email=None
    ):

        if not isinstance(prompt, str) or not prompt.strip():

            raise ValueError(
                "Prompt cannot be empty."
            )

        if not isinstance(user_email, str) or not user_email.strip():

            raise ValueError(
                "Authenticated user email is required."
            )

        user_email = user_email.strip().lower()

        job_id = str(uuid.uuid4())

        steps = [
            "dataset_collection",
            "preprocessing",
            "eda",
            "feature_engineering",
            "automl",
            "evaluation"
        ]

        job = {

            "job_id": job_id,

            "prompt": prompt.strip(),

            "model": model,

            "user_email": user_email,

            "status": "queued",

            "progress": 0,

            "current_step": "Waiting",

            "steps": {

                step: {

                    "status": "pending",

                    "result": None,

                    "error": None

                }

                for step in steps

            },

            "results": {},

            "error": None

        }

        with self.lock:

            self.jobs[job_id] = job

        # Save initial workflow.
        self.persist_job(job_id)

        # Start background execution.
        try:

            self.executor.submit(
                self.run_pipeline,
                job_id
            )

        except Exception as error:

            self.update_job(
                job_id,
                status="failed",
                current_step="Failed",
                error=str(error)
            )

            raise

        return {

            "job_id": job_id,

            "status": "queued",

            "message": (
                "Automated data science workflow started."
            )

        }

    # =========================================
    # UPDATE WORKFLOW
    # =========================================

    def update_job(self, job_id, **updates):

        with self.lock:

            if job_id not in self.jobs:
                return

            self.jobs[job_id].update(updates)

        self.persist_job(job_id)

    # =========================================
    # UPDATE INDIVIDUAL STEP
    # =========================================

    def update_step(
        self,
        job_id,
        step,
        status,
        result=None,
        error=None
    ):

        with self.lock:

            if job_id not in self.jobs:
                return

            job = self.jobs[job_id]

            if step not in job["steps"]:
                return

            job["steps"][step]["status"] = status

            if result is not None:

                job["steps"][step]["result"] = result

            if error is not None:

                job["steps"][step]["error"] = error

    # =========================================
    # EXECUTE AUTOMATED PIPELINE
    # =========================================

    def run_pipeline(self, job_id):

        job = self.get_workflow(job_id)

        if not job:

            logger.error(
                "Workflow not found: %s",
                job_id
            )
            return

        prompt = job["prompt"]

        user_email = job.get("user_email")

        if not user_email:

            logger.error(
                "Authenticated user email missing: %s",
                job_id
            )

            self.update_job(
                job_id,
                status="failed",
                current_step="Failed",
                error="Authenticated user email is missing."
            )

            return

        # Independent engine for this workflow.
        job_automl_engine = AutoMLEngine()

        try:

            self.update_job(
                job_id,
                status="running",
                current_step="Starting workflow",
                progress=1
            )

            # =================================
            # STEP 1: DATASET COLLECTION
            # =================================

            self.update_job(
                job_id,
                current_step="Collecting datasets",
                progress=5
            )

            self.update_step(
                job_id,
                "dataset_collection",
                "running"
            )

            collection_result = (
                dataset_collection.select_and_download(
                    prompt=prompt,
                    user_email=user_email
                )
            )

            if collection_result.get("status") != "success":

                raise RuntimeError(
                    "Dataset collection failed: "
                    + str(collection_result)
                )

            dataset_path = Path(
                collection_result["local_path"]
            )

            if not dataset_path.is_file():

                raise FileNotFoundError(
                    "Downloaded dataset file was not found."
                )

            df = dataset_collection.read_dataset(
                dataset_path
            )

            if df is None or df.empty:

                raise ValueError(
                    "Downloaded dataset is empty."
                )

            self.update_step(
                job_id,
                "dataset_collection",
                "completed",
                {
                    "dataset_name": dataset_path.name,
                    "rows": int(df.shape[0]),
                    "columns": int(df.shape[1]),
                    "local_path": str(dataset_path)
                }
            )

            self.update_job(
                job_id,
                progress=20
            )

            # =================================
            # STEP 2: PREPROCESSING
            # =================================

            self.update_job(
                job_id,
                current_step="Cleaning dataset"
            )

            self.update_step(
                job_id,
                "preprocessing",
                "running"
            )

            preprocessing_result = (
    preprocessor.preprocess(
        df,
        dataset_path.name,
        user_email=user_email
    )
)

            if preprocessing_result.get("status") != "success":

                raise RuntimeError(
                    "Dataset preprocessing failed."
                )

            cleaned_path = Path(
                preprocessing_result["file_path"]
            )

            if not cleaned_path.is_file():

                raise FileNotFoundError(
                    "Cleaned dataset file was not found."
                )

            cleaned_df = pd.read_csv(
                cleaned_path
            )

            if cleaned_df.empty:

                raise ValueError(
                    "Cleaned dataset is empty."
                )

            self.update_step(
                job_id,
                "preprocessing",
                "completed",
                preprocessing_result
            )

            self.update_job(
                job_id,
                progress=35
            )

            # =================================
            # STEP 3: EXPLORATORY DATA ANALYSIS
            # =================================

            self.update_job(
                job_id,
                current_step="Performing exploratory data analysis"
            )

            self.update_step(
                job_id,
                "eda",
                "running"
            )

            eda_result = eda_engine.analyze(
                df=cleaned_df,
                dataset_name=dataset_path.stem,
                generate_chart_files=True,
                generate_ai=True,
                user_email=user_email
            )

            self.update_step(
                job_id,
                "eda",
                "completed",
                eda_result
            )

            self.update_job(
                job_id,
                progress=50
            )

            # =================================
            # STEP 4: FEATURE ENGINEERING
            # =================================

            self.update_job(
                job_id,
                current_step="Engineering machine learning features"
            )

            self.update_step(
                job_id,
                "feature_engineering",
                "running"
            )

            detected_target = (
                feature_engineer.detect_target(
                    cleaned_df,
                    prompt
                )
            )

            feature_result = (
                feature_engineer.engineer_features(
                    cleaned_df,
                    target_name=detected_target
                )
            )

            X = feature_result["X"]

            y = feature_result["y"]

            feature_report = feature_result["report"]

            problem_type = feature_report["problem_type"]

            self.update_step(
                job_id,
                "feature_engineering",
                "completed",
                feature_report
            )

            self.update_job(
                job_id,
                progress=65
            )

            # =================================
            # STEP 5: AUTOMATIC MODEL TRAINING
            # =================================

            self.update_job(
                job_id,
                current_step="Training machine learning models"
            )

            self.update_step(
                job_id,
                "automl",
                "running"
            )

            # Each workflow has its own AutoML instance.
            # This prevents concurrent workflow conflicts.

            automl_result = job_automl_engine.train(

                X=X,

                y=y,

                problem_type=problem_type,

                dataset_name=(
                    f"{dataset_path.stem}_{job_id[:8]}"
                ),
                 user_email=user_email

            )

            self.update_step(
                job_id,
                "automl",
                "completed",
                automl_result
            )

            self.update_job(
                job_id,
                progress=85
            )

            # =================================
            # STEP 6: MODEL EVALUATION
            # =================================

            self.update_job(
                job_id,
                current_step="Evaluating best model"
            )

            self.update_step(
                job_id,
                "evaluation",
                "running"
            )

            evaluation_result = {}

            # Use this workflow's best model.
            best_model = job_automl_engine.best_model

            if best_model is None:

                raise RuntimeError(
                    "Best trained model is unavailable."
                )

            # ---------------------------------
            # CROSS VALIDATION
            # ---------------------------------

            try:

                evaluation_result["cross_validation"] = (
                    model_evaluator.cross_validate_model(
                        best_model,
                        X,
                        y,
                        problem_type
                    )
                )

            except Exception as error:

                logger.warning(
                    "Cross-validation unavailable: %s",
                    error
                )

                evaluation_result[
                    "cross_validation_error"
                ] = str(error)

            # ---------------------------------
            # FEATURE IMPORTANCE
            # ---------------------------------

            try:

                evaluation_result["feature_importance"] = (
                    model_evaluator.get_feature_importance(
                        best_model,
                        X,
                        y,
                        problem_type
                    )
                )

            except Exception as error:

                logger.warning(
                    "Feature importance unavailable: %s",
                    error
                )

                evaluation_result[
                    "feature_importance_error"
                ] = str(error)

            # ---------------------------------
            # EVALUATION REPORT
            # ---------------------------------

            try:

                evaluation_result["report_path"] = (
                    model_evaluator.save_report(
                        dataset_path.stem,
                        automl_result["best_model"]
                    )
                )

            except Exception as error:

                logger.warning(
                    "Evaluation report unavailable: %s",
                    error
                )

                evaluation_result[
                    "report_error"
                ] = str(error)

            self.update_step(
                job_id,
                "evaluation",
                "completed",
                evaluation_result
            )

            # =================================
            # WORKFLOW RESULTS
            # =================================

            results = {

                "dataset": collection_result,

                "preprocessing": preprocessing_result,

                "eda": eda_result,

                "features": feature_report,

                "automl": automl_result,

                "evaluation": evaluation_result

            }

            # =================================
            # WORKFLOW COMPLETED
            # =================================

            self.update_job(

                job_id,

                status="completed",

                progress=100,

                current_step="Completed",

                results=results,

                error=None

            )

            logger.info(
                "Workflow completed successfully: %s",
                job_id
            )

        except Exception as error:

            logger.exception(
                "Workflow failed: %s",
                job_id
            )

            # Mark currently running step as failed.
            with self.lock:

                if job_id in self.jobs:

                    job = self.jobs[job_id]

                    for step_name, step_data in job["steps"].items():

                        if step_data["status"] == "running":

                            step_data["status"] = "failed"

                            step_data["error"] = str(error)

            self.update_job(

                job_id,

                status="failed",

                current_step="Failed",

                error=str(error),

                traceback=traceback.format_exc()

            )

    # =========================================
    # GET WORKFLOW
    # =========================================

    def get_workflow(self, job_id):

        # First check in-memory workflows.
        with self.lock:

            job = self.jobs.get(job_id)

            if job is not None:

                return deepcopy(job)

        # Retrieve from SQLite if not in memory.
        db = SessionLocal()

        try:

            record = (
                db.query(ProjectRecord)
                .filter(
                    ProjectRecord.job_id == job_id
                )
                .first()
            )

            if record is None:
                return None

            return {

                "job_id": record.job_id,

                "prompt": record.prompt,

                "model": None,

                "user_email": record.user_email,

                "status": record.status,

                "progress": record.progress,

                "current_step": record.current_step,

                "steps": {},

                "results": record.results or {},

                "error": record.error

            }

        except Exception:

            logger.exception(
                "Could not retrieve workflow from database: %s",
                job_id
            )

            return None

        finally:

            db.close()


# =========================================
# GLOBAL ORCHESTRATOR
# =========================================

orchestrator = DataScienceOrchestrator()
