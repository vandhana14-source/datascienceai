import logging
import os
import platform
import json
import sys
from core.config import settings

from pathlib import Path
from typing import Any, Optional
from datetime import datetime, timedelta, timezone

import pandas as pd

from fastapi import APIRouter, HTTPException, Depends, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field


from google.auth.transport import requests as google_requests
from google.auth.exceptions import GoogleAuthError
from google.oauth2 import id_token

from jose import jwt, JWTError

from ai.llm_manager import llm_manager

from ai.prompts import (
    DATA_SCIENTIST_PROMPT,
    PLANNING_PROMPT,
    CODING_PROMPT

)
from ml.features import feature_engineer
from ml.automl import automl_engine
from ml.evaluation import model_evaluator
from ml.prediction import prediction_engine
from reporting.reports import report_generator
from services.dashboard_service import ProjectDashboardService
from data.eda import eda_engine

from reporting.reports import report_generator

from core.database import (
    SessionLocal,
    ProjectRecord
)

from agents.orchestrator import orchestrator

from data.collection import dataset_collection

from ml.prediction import prediction_engine


# =========================================
# INITIALIZATION
# =========================================

logger = logging.getLogger(__name__)

router = APIRouter()

MODEL_DIR = settings.STORAGE_DIR / "models"
PREDICTION_DIR = settings.STORAGE_DIR / "predictions"
REPORT_DIR = settings.STORAGE_DIR / "reports"

dashboard_service = ProjectDashboardService(
    report_dir=REPORT_DIR
)

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
SECRET_KEY = os.getenv("SECRET_KEY")

ACCESS_TOKEN_EXPIRE_MINUTES = int(
    os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60")
)

ALGORITHM = "HS256"


# =========================================
# REQUEST MODELS
# =========================================

class WorkflowRequest(BaseModel):

    prompt: str = Field(
        min_length=5,
        max_length=2000
    )

    model: Optional[str] = None


class PredictionRequest(BaseModel):

    model_path: str

    data: Any


class GoogleAuthRequest(BaseModel):

    credential: str = Field(
        min_length=20
    )


class AssistantChatRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=5000
    )

    job_id: Optional[str] = None

    task: str = "explanation"

    model: Optional[str] = None

    history: list[dict[str, str]] = Field(
        default_factory=list
    )


class ReportRequest(BaseModel):

    job_id: str = Field(min_length=1)


# =========================================
# AUTHENTICATION HELPERS
# =========================================

def create_access_token(user_data: dict) -> str:

    if not SECRET_KEY:

        raise RuntimeError(
            "SECRET_KEY is not configured."
        )

    expire = datetime.now(timezone.utc) + timedelta(
        minutes=ACCESS_TOKEN_EXPIRE_MINUTES
    )

    payload = {
        "sub": user_data["email"],
        "name": user_data["name"],
        "picture": user_data.get("picture"),
        "exp": expire
    }

    return jwt.encode(
        payload,
        SECRET_KEY,
        algorithm=ALGORITHM
    )


# =========================================
# JWT TOKEN VALIDATION
# =========================================

security = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Security(security)
) -> dict:

    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    if not SECRET_KEY:
        logger.error("SECRET_KEY is not configured.")
        raise HTTPException(
            status_code=500,
            detail="Authentication service is not configured."
        )

    try:
        payload = jwt.decode(
            credentials.credentials,
            SECRET_KEY,
            algorithms=[ALGORITHM]
        )

        email = payload.get("sub")

        if not email:
            raise HTTPException(
                status_code=401,
                detail="Invalid authentication token."
            )

        return {
            "email": email,
            "name": payload.get("name"),
            "picture": payload.get("picture")
        }

    except JWTError:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"}
        )

# =========================================
# HEALTH
# =========================================

@router.get("/health")
def health():

    return {
        "status": "success",
        "message": "DatascienceAI backend is running."
    }


# =========================================
# SYSTEM INFORMATION
# =========================================

@router.get("/system/info")
def get_system_info():

    return {
        "status": "success",
        "project": "DatascienceAI",
        "python_version": sys.version,
        "platform": platform.platform()
    }


# =========================================
# GOOGLE AUTHENTICATION
# =========================================

@router.post("/auth/google")
def google_login(request: GoogleAuthRequest):

    if not GOOGLE_CLIENT_ID:

        raise HTTPException(
            status_code=500,
            detail="Google Client ID is not configured."
        )

    if not SECRET_KEY:

        raise HTTPException(
            status_code=500,
            detail="Authentication secret is not configured."
        )

    try:

        google_user = id_token.verify_oauth2_token(
            request.credential,
            google_requests.Request(),
            GOOGLE_CLIENT_ID
        )

        email = google_user.get("email")

        if not email or not google_user.get("email_verified"):

            raise HTTPException(
                status_code=401,
                detail="Google email is not verified."
            )

        user_data = {
            "email": email,
            "name": google_user.get(
                "name",
                "Data Scientist"
            ),
            "picture": google_user.get("picture"),
            "google_id": google_user.get("sub")
        }

        access_token = create_access_token(user_data)

        return {
            "status": "success",
            "message": "Google authentication successful.",
            "access_token": access_token,
            "token_type": "bearer",
            "user": user_data
        }

    except HTTPException:
        raise

    except ValueError:

        raise HTTPException(
            status_code=401,
            detail="Invalid or expired Google credential."
        )

    except GoogleAuthError as exc:

        logger.exception(
            "Google identity verification failed."
        )

        raise HTTPException(
            status_code=502,
            detail="Unable to verify Google credential."
        ) from exc

    except Exception as exc:

        logger.exception(
            "Google authentication failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Google authentication could not be completed."
        ) from exc


# =========================================
# DATASET DISCOVERY
# =========================================

@router.post("/datasets/discover", dependencies=[Depends(get_current_user)])
def discover_datasets(request: WorkflowRequest):

    try:

        return dataset_collection.discover_datasets(
            request.prompt
        )

    except Exception as error:

        logger.exception(
            "Dataset discovery failed."
        )

        raise HTTPException(
            status_code=500,
            detail=str(error)
        ) from error


# =========================================
# DATASET COLLECTION
# =========================================

@router.post("/datasets/collect", dependencies=[Depends(get_current_user)])
def collect_dataset(request: WorkflowRequest, current_user: dict = Depends(get_current_user)):

    try:

        return dataset_collection.select_and_download(
            request.prompt,
            user_email=current_user["email"]
        )

    except Exception as error:

        logger.exception(
            "Dataset collection failed."
        )

        raise HTTPException(
            status_code=500,
            detail=str(error)
        ) from error


# =========================================
# START AUTOMATED WORKFLOW
# =========================================

@router.post("/workflow/start", dependencies=[Depends(get_current_user)])
def start_workflow(request: WorkflowRequest, current_user: dict = Depends(get_current_user)):

    try:

        return orchestrator.create_workflow(
            prompt=request.prompt,
            model=request.model,
            user_email=current_user["email"]
        )

    except Exception as error:

        logger.exception(
            "Workflow could not start."
        )

        raise HTTPException(
            status_code=500,
            detail=str(error)
        ) from error


# =========================================
# GET WORKFLOW STATUS
# =========================================

@router.get("/workflow/{job_id}", dependencies=[Depends(get_current_user)])
def get_workflow(job_id: str):

    result = orchestrator.get_workflow(job_id)

    if result is None:

        raise HTTPException(
            status_code=404,
            detail="Workflow not found."
        )

    return result


# =========================================
# SINGLE AND BATCH PREDICTIONS
# =========================================

@router.post("/predictions/generate", dependencies=[Depends(get_current_user)])
def generate_predictions(request: PredictionRequest):

    try:

        if isinstance(request.data, dict):

            data = request.data
            prediction_type = "single"

        elif isinstance(request.data, list):

            if not request.data:

                raise ValueError(
                    "Prediction data cannot be empty."
                )

            data = pd.DataFrame(request.data)

            prediction_type = "batch"

        else:

            raise ValueError(
                "Data must be an object or a list of objects."
            )

        return prediction_engine.generate_predictions(
            model_path=request.model_path,
            data=data,
            prediction_type=prediction_type
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except Exception as error:

        logger.exception(
            "Prediction failed."
        )

        raise HTTPException(
            status_code=500,
            detail=str(error)
        ) from error


# =========================================
# DASHBOARD OVERVIEW
# =========================================

@router.get("/dashboard/overview", dependencies=[Depends(get_current_user)])
def get_dashboard_overview():

    db = SessionLocal()

    try:

        projects = (
            db.query(ProjectRecord)
            .order_by(ProjectRecord.created_at.desc())
            .all()
        )

        total_projects = len(projects)

        completed_projects = sum(
            1 for p in projects
            if p.status == "completed"
        )

        running_projects = sum(
            1 for p in projects
            if p.status in [
                "running",
                "processing",
                "queued"
            ]
        )

        failed_projects = sum(
            1 for p in projects
            if p.status == "failed"
        )

        # ---------------------------------
        # TRAINED MODELS
        # ---------------------------------

        model_response = get_models()

        trained_models = model_response.get(
            "models", []
        )

        total_models = len(trained_models)

        classification_models = [
            model for model in trained_models
            if str(
                model.get("problem_type", "")
            ).lower() == "classification"
        ]

        regression_models = [
            model for model in trained_models
            if str(
                model.get("problem_type", "")
            ).lower() == "regression"
        ]

        # ---------------------------------
        # BEST CLASSIFICATION MODEL
        # ---------------------------------

        valid_models = []

        for model in classification_models:

            metrics = model.get("metrics") or {}

            accuracy = metrics.get("accuracy")

            if isinstance(accuracy, (int, float)):

                valid_models.append(model)

        best_model = None
        best_accuracy = None

        if valid_models:

            best_model = max(
                valid_models,
                key=lambda item: item["metrics"]["accuracy"]
            )

            best_accuracy = best_model["metrics"]["accuracy"]

        # ---------------------------------
        # DATASET STATISTICS
        # ---------------------------------

        dataset_directory = (
            settings.STORAGE_DIR / "datasets"
        )

        supported_extensions = {
            ".csv",
            ".xlsx",
            ".xls",
            ".json",
            ".parquet"
        }

        dataset_files = []

        if dataset_directory.exists():

            dataset_files = [
                file
                for file in dataset_directory.iterdir()
                if file.is_file()
                and file.suffix.lower() in supported_extensions
            ]

        total_datasets = len(dataset_files)

        # ---------------------------------
        # MODEL COMPARISON
        # ---------------------------------

        model_comparison = []

        if best_model:

            comparison = best_model.get(
                "model_comparison", []
            )

            if isinstance(comparison, list):

                for item in comparison:

                    if not isinstance(item, dict):
                        continue

                    metrics = item.get("metrics") or {}

                    model_comparison.append({

                        "model_name": item.get(
                            "model_name",
                            "Unknown"
                        ),

                        "accuracy": metrics.get(
                            "accuracy"
                        ),

                        "precision": metrics.get(
                            "precision_weighted"
                        ),

                        "recall": metrics.get(
                            "recall_weighted"
                        ),

                        "f1_score": metrics.get(
                            "f1_weighted"
                        ),

                        "status": item.get(
                            "status",
                            "completed"
                        )

                    })

        # ---------------------------------
        # RECENT PROJECTS
        # ---------------------------------

        recent_projects = []

        for project in projects[:5]:

            recent_projects.append({

                "job_id": project.job_id,

                "prompt": project.prompt,

                "status": project.status,

                "progress": project.progress,

                "current_step": project.current_step,

                "created_at": (
                    project.created_at.isoformat()
                    if project.created_at else None
                )

            })

        return {

            "status": "success",

            "statistics": {

                "total_projects": total_projects,

                "completed_projects": completed_projects,

                "running_projects": running_projects,

                "failed_projects": failed_projects,

                "total_datasets": total_datasets,

                "total_models": total_models,

                "classification_models": len(
                    classification_models
                ),

                "regression_models": len(
                    regression_models
                ),

                "best_accuracy": best_accuracy

            },

            "best_model": best_model,

            "model_comparison": model_comparison,

            "recent_projects": recent_projects

        }

    except Exception as error:

        logger.exception(
            "Could not retrieve dashboard overview."
        )

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve dashboard overview."
        ) from error

    finally:

        db.close()


# =========================================
# PROJECT MANAGEMENT
# =========================================

@router.get("/projects", dependencies=[Depends(get_current_user)])
def get_projects():

    db = SessionLocal()

    try:

        projects = (
            db.query(ProjectRecord)
            .order_by(ProjectRecord.created_at.desc())
            .all()
        )

        return {

            "status": "success",

            "total": len(projects),

            "projects": [

                {

                    "id": project.id,

                    "job_id": project.job_id,

                    "prompt": project.prompt,

                    "status": project.status,

                    "progress": project.progress,

                    "current_step": project.current_step,

                    "created_at": (
                        project.created_at.isoformat()
                        if project.created_at else None
                    ),

                    "updated_at": (
                        project.updated_at.isoformat()
                        if project.updated_at else None
                    )

                }

                for project in projects

            ]

        }

    except Exception as error:

        logger.exception(
            "Could not retrieve projects."
        )

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve projects."
        ) from error

    finally:

        db.close()


@router.get("/projects/{job_id}", dependencies=[Depends(get_current_user)])
def get_project_details(job_id: str):

    db = SessionLocal()

    try:

        project = (
            db.query(ProjectRecord)
            .filter(
                ProjectRecord.job_id == job_id
            )
            .first()
        )

        if project is None:

            raise HTTPException(
                status_code=404,
                detail="Project not found."
            )

        return {

            "status": "success",

            "project": {

                "id": project.id,

                "job_id": project.job_id,

                "prompt": project.prompt,

                "status": project.status,

                "progress": project.progress,

                "current_step": project.current_step,

                "results": project.results,

                "error": project.error,

                "created_at": (
                    project.created_at.isoformat()
                    if project.created_at else None
                ),

                "updated_at": (
                    project.updated_at.isoformat()
                    if project.updated_at else None
                )

            }

        }

    except HTTPException:
        raise

    except Exception as error:

        logger.exception(
            "Could not retrieve project details."
        )

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve project details."
        ) from error

    finally:

        db.close()




# =========================================
# PROJECT-SPECIFIC AUTOMATIC DASHBOARD
# =========================================

@router.get(
    "/projects/{job_id}/dashboard",
    dependencies=[Depends(get_current_user)]
)
def get_project_dashboard(job_id: str):

    db = SessionLocal()

    try:

        project = (
            db.query(ProjectRecord)
            .filter(ProjectRecord.job_id == job_id)
            .first()
        )

        if project is None:
            raise HTTPException(
                status_code=404,
                detail="Project not found."
            )

        if project.status != "completed":
            raise HTTPException(
                status_code=409,
                detail="Project dashboard is available after workflow completion."
            )

        if not isinstance(project.results, dict) or not project.results:
            raise HTTPException(
                status_code=422,
                detail="Project analysis results are unavailable."
            )

        return dashboard_service.build_dashboard(project)

    except HTTPException:
        raise

    except Exception as error:

        logger.exception(
            "Could not build project dashboard: %s",
            job_id
        )

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve project dashboard."
        ) from error

    finally:
        db.close()


@router.delete("/projects/{job_id}", dependencies=[Depends(get_current_user)])
def delete_project(job_id: str):

    db = SessionLocal()

    try:

        project = (
            db.query(ProjectRecord)
            .filter(
                ProjectRecord.job_id == job_id
            )
            .first()
        )

        if project is None:

            raise HTTPException(
                status_code=404,
                detail="Project not found."
            )

        db.delete(project)

        db.commit()

        with orchestrator.lock:

            orchestrator.jobs.pop(
                job_id,
                None
            )

        return {

            "status": "success",

            "message": "Project deleted successfully.",

            "job_id": job_id

        }

    except HTTPException:
        raise

    except Exception as error:

        db.rollback()

        logger.exception(
            "Project deletion failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Could not delete project."
        ) from error

    finally:

        db.close()


# =========================================
# PREDICTION HISTORY
# =========================================

@router.get("/predictions/history", dependencies=[Depends(get_current_user)])
def prediction_history():

    try:

        return {

            "status": "success",

            "history": prediction_engine.get_history()

        }

    except Exception as error:

        logger.exception(
            "Could not retrieve prediction history."
        )

        raise HTTPException(
            status_code=500,
            detail=str(error)
        ) from error


# =========================================
# DOWNLOAD PREDICTION CSV
# =========================================

@router.get("/predictions/download/{filename}", dependencies=[Depends(get_current_user)])
def download_prediction(filename: str):

    if Path(filename).name != filename:

        raise HTTPException(
            status_code=400,
            detail="Invalid filename."
        )

    file_path = PREDICTION_DIR / filename

    if (
        not file_path.is_file()
        or file_path.suffix.lower() != ".csv"
    ):

        raise HTTPException(
            status_code=404,
            detail="Prediction file not found."
        )

    return FileResponse(
        path=str(file_path),
        filename=filename,
        media_type="text/csv"
    )


# =========================================
# GENERATE PDF REPORT
# =========================================

# =========================================
# GENERATE PDF REPORT
# =========================================

@router.post(
    "/reports/generate",
    dependencies=[Depends(get_current_user)]
)
def generate_report(request: ReportRequest):

    try:
        workflow = orchestrator.get_workflow(request.job_id)

        if workflow is None:
            raise HTTPException(
                status_code=404,
                detail="Workflow not found."
            )

        status = str(workflow.get("status", "")).lower()

        if status not in ("completed", "success", "finished"):
            raise HTTPException(
                status_code=400,
                detail="Workflow must be completed before generating a report."
            )

        results = workflow.get("results") or workflow.get("result")

        if not isinstance(results, dict):
            raise HTTPException(
                status_code=400,
                detail="Workflow results are not available."
            )

        dataset = results.get("dataset") or {}
        preprocessing = results.get("preprocessing") or {}
        eda = results.get("eda") or {}
        features = results.get("features") or {}
        automl = results.get("automl") or {}
        evaluation = results.get("evaluation") or {}

        report_data = {
            "project_name": (
                dataset.get("dataset_name")
                or dataset.get("name")
                or "DatascienceAI Analysis"
            ),
            "prompt": workflow.get(
                "prompt",
                "Automated Data Science Analysis"
            ),
            "dataset": dataset,
            "preprocessing": preprocessing,
            "eda": eda,
            "features": features,
            "automl": automl,
            "evaluation": evaluation,
            "feature_importance": (
                evaluation.get("feature_importance")
                or features.get("feature_importance")
                or {}
            ),
            "predictions": results.get("predictions", {}),
            "charts": eda.get("charts", []),
            "conclusion": results.get("conclusion")
        }

        pdf_result = report_generator.generate_report(
            report_data=report_data,
            filename=f"datascienceai_report_{request.job_id}.pdf"
        )

        if not isinstance(pdf_result, dict):
            raise RuntimeError("PDF generator returned an invalid response.")

        if pdf_result.get("status") != "success":
            raise RuntimeError("PDF report generation failed.")

        filename = pdf_result.get("filename")

        if not filename:
            raise RuntimeError("Generated PDF filename is missing.")

        return {
            "status": "success",
            "message": "PDF report generated successfully.",
            "filename": filename,
            "download_url": pdf_result.get("download_url"),
            "file_size_bytes": pdf_result.get("file_size_bytes")
        }

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("PDF report generation failed.")
        raise HTTPException(
            status_code=500,
            detail="Could not generate PDF report."
        ) from error


# DOWNLOAD REPORT
# =========================================

@router.get("/reports/download/{filename}", dependencies=[Depends(get_current_user)])
def download_report(filename: str):

    if Path(filename).name != filename:

        raise HTTPException(
            status_code=400,
            detail="Invalid filename."
        )

    file_path = REPORT_DIR / filename

    if not file_path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Report not found."
        )

    if file_path.suffix.lower() == ".pdf":

        media_type = "application/pdf"

    elif file_path.suffix.lower() == ".json":

        media_type = "application/json"

    else:

        raise HTTPException(
            status_code=400,
            detail="Unsupported report format."
        )

    return FileResponse(
        path=str(file_path),
        filename=filename,
        media_type=media_type
    )


# =========================================
# MODEL MANAGEMENT
# =========================================

@router.get("/models", dependencies=[Depends(get_current_user)])
def get_models():

    db = SessionLocal()

    try:

        projects = (
            db.query(ProjectRecord)
            .filter(
                ProjectRecord.status == "completed"
            )
            .order_by(
                ProjectRecord.created_at.desc()
            )
            .all()
        )

        models = []

        model_directory = MODEL_DIR.resolve()

        for project in projects:

            results = project.results or {}

            automl = results.get("automl") or {}

            if not isinstance(automl, dict):
                continue

            comparison = automl.get(
                "model_comparison",
                []
            )

            report_path = automl.get("report_path")

            # ---------------------------------
            # LOAD COMPARISON REPORT IF NEEDED
            # ---------------------------------

            if not comparison and report_path:

                try:

                    report_file = Path(
                        report_path
                    ).resolve()

                    if report_file.is_file():

                        with open(
                            report_file,
                            "r",
                            encoding="utf-8"
                        ) as file:

                            report = json.load(file)

                        comparison = report.get(
                            "results",
                            []
                        )

                except Exception:

                    logger.warning(
                        "Could not load model comparison report."
                    )

            if not isinstance(comparison, list):
                comparison = []

            # ---------------------------------
            # SAVED MODELS
            # ---------------------------------

            saved_models = automl.get(
                "saved_models",
                []
            )

            # ---------------------------------
            # LEGACY PROJECT SUPPORT
            # ---------------------------------

            if not saved_models:

                legacy_path = automl.get("model_path")

                if legacy_path:

                    saved_models = [

                        {

                            "model_name": automl.get(
                                "best_model",
                                "Unknown"
                            ),

                            "model_path": legacy_path,

                            "metrics": {},

                            "problem_type": automl.get(
                                "problem_type",
                                "Unknown"
                            )

                        }

                    ]

            # ---------------------------------
            # PROCESS TRAINED MODELS
            # ---------------------------------

            for saved_model in saved_models:

                if not isinstance(saved_model, dict):
                    continue

                raw_path = (
                    saved_model.get("model_path")
                    or saved_model.get("model_filename")
                )

                if not raw_path:
                    continue

                try:

                    model_file = Path(raw_path)

                    if not model_file.is_absolute():

                        model_file = (
                            MODEL_DIR / model_file
                        )

                    model_file = model_file.resolve()

                    if not model_file.is_relative_to(
                        model_directory
                    ):

                        logger.warning(
                            "Rejected model path outside model directory."
                        )

                        continue

                    if not model_file.is_file():
                        continue

                    if model_file.suffix.lower() != ".joblib":
                        continue

                except (OSError, ValueError):

                    continue

                model_name = saved_model.get(
                    "model_name",
                    "Unknown"
                )

                metrics = saved_model.get(
                    "metrics",
                    {}
                )

                if not isinstance(metrics, dict):
                    metrics = {}

                if not metrics:

                    for item in comparison:

                        if (
                            isinstance(item, dict)
                            and item.get("model_name") == model_name
                        ):

                            metrics = item.get(
                                "metrics",
                                {}
                            ) or {}

                            break

                models.append({

                    "job_id": project.job_id,

                    "project_name": project.prompt,

                    "model_name": model_name,

                    "problem_type": saved_model.get(
                        "problem_type",
                        automl.get(
                            "problem_type",
                            "Unknown"
                        )
                    ),

                    "model_filename": model_file.name,

                    "model_path": str(model_file),

                    "training_rows": automl.get(
                        "training_rows",
                        0
                    ),

                    "testing_rows": automl.get(
                        "testing_rows",
                        0
                    ),

                    "metrics": metrics,

                    "model_comparison": comparison,

                    "selection_score": saved_model.get(
                        "selection_score"
                    ),

                    "created_at": (
                        project.created_at.isoformat()
                        if project.created_at else None
                    )

                })

        return {

            "status": "success",

            "total": len(models),

            "models": models

        }

    except Exception as error:

        logger.exception(
            "Could not retrieve trained models."
        )

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve trained models."
        ) from error

    finally:

        db.close()


# =========================================
# DOWNLOAD TRAINED MODEL
# =========================================

@router.get("/models/download/{filename}", dependencies=[Depends(get_current_user)])
def download_model(filename: str):

    if Path(filename).name != filename:

        raise HTTPException(
            status_code=400,
            detail="Invalid model filename."
        )

    if Path(filename).suffix.lower() != ".joblib":

        raise HTTPException(
            status_code=400,
            detail="Unsupported model format."
        )

    file_path = MODEL_DIR / filename

    if not file_path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Model file not found."
        )

    return FileResponse(
        path=str(file_path),
        filename=filename,
        media_type="application/octet-stream"
    )


# =========================================
# GET REQUIRED MODEL FEATURES
# =========================================

@router.get("/models/features/{filename}", dependencies=[Depends(get_current_user)])
def get_model_features(filename: str):

    if Path(filename).name != filename:

        raise HTTPException(
            status_code=400,
            detail="Invalid model filename."
        )

    if Path(filename).suffix.lower() != ".joblib":

        raise HTTPException(
            status_code=400,
            detail="Unsupported model format."
        )

    model_path = MODEL_DIR / filename

    if not model_path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Model file not found."
        )

    try:

        model = prediction_engine.load_model(
            model_path
        )

        if not hasattr(model, "feature_names_in_"):

            raise HTTPException(
                status_code=400,
                detail="Model feature information is unavailable."
            )

        return {

            "status": "success",

            "model_filename": filename,

            "features": [
                str(column)
                for column in model.feature_names_in_
            ]

        }

    except HTTPException:
        raise

    except Exception as error:

        logger.exception(
            "Could not retrieve model features."
        )

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve model features."
        ) from error


# =========================================
# OLLAMA SETTINGS
# =========================================

@router.get("/settings/ollama/status", dependencies=[Depends(get_current_user)])
def get_ollama_status():

    try:

        status = llm_manager.get_model_status()

        return {

            "status": "success",

            "ollama_url": llm_manager.base_url,

            **status

        }

    except Exception as error:

        logger.exception(
            "Ollama status check failed."
        )

        return {

            "status": "error",

            "ollama_connected": False,

            "ollama_url": llm_manager.base_url,

            "total_installed": 0,

            "installed_models": [],

            "model_roles": {},

            "message": str(error)

        }


@router.post("/settings/ollama/refresh", dependencies=[Depends(get_current_user)])
def refresh_ollama_models():

    try:

        installed = llm_manager.get_installed_models(
            force_refresh=True
        )

        return {

            "status": "success",

            "message": "Ollama model list refreshed.",

            "total_installed": len(installed),

            "installed_models": installed

        }

    except Exception as error:

        logger.exception(
            "Ollama model refresh failed."
        )

        raise HTTPException(
            status_code=503,
            detail="Could not connect to Ollama."
        ) from error


# =========================================
# AI ASSISTANT - VERIFIED STATISTICS
# =========================================

def build_statistical_facts(
    eda: dict,
    features: dict
) -> dict:

    """
    Calculate reliable dataset facts before sending
    project context to the language model.
    """

    statistical_facts = {

        "target_column": features.get(
            "target_column"
        ),

        "problem_type": features.get(
            "problem_type"
        ),

        "sample_count": features.get(
            "sample_count"
        ),

        "feature_count": features.get(
            "feature_count"
        ),

        "class_distribution": {},

        "class_count": 0,

        "is_balanced": None,

        "identifier_columns_excluded": (
            features.get(
                "removed_identifier_columns",
                []
            )
        ),

        "meaningful_correlations": []

    }

    # ---------------------------------
    # CLASS DISTRIBUTION
    # ---------------------------------

    categorical_summary = eda.get(
        "categorical_summary",
        {}
    )

    target_column = features.get(
        "target_column"
    )

    if (
        target_column
        and isinstance(categorical_summary, dict)
    ):

        target_summary = categorical_summary.get(
            target_column,
            {}
        )

        if isinstance(target_summary, dict):

            class_distribution = target_summary.get(
                "top_values",
                {}
            )

            if isinstance(class_distribution, dict):

                valid_distribution = {}

                for label, count in class_distribution.items():

                    try:

                        valid_distribution[str(label)] = int(
                            count
                        )

                    except (TypeError, ValueError):

                        continue

                if valid_distribution:

                    statistical_facts[
                        "class_distribution"
                    ] = valid_distribution

                    counts = list(
                        valid_distribution.values()
                    )

                    statistical_facts[
                        "class_count"
                    ] = len(counts)

                    statistical_facts[
                        "is_balanced"
                    ] = (
                        len(set(counts)) == 1
                    )

    # ---------------------------------
    # IDENTIFIER COLUMNS
    # ---------------------------------

    excluded_columns = {

        str(column).strip().lower()

        for column in features.get(
            "removed_identifier_columns",
            []
        )

    }

    # ---------------------------------
    # CORRELATION MATRIX
    # ---------------------------------

    correlation_matrix = eda.get(
        "correlation_matrix",
        {}
    )

    seen_pairs = set()

    if isinstance(correlation_matrix, dict):

        for column_a, correlations in correlation_matrix.items():

            if not isinstance(correlations, dict):
                continue

            if str(column_a).strip().lower() in excluded_columns:
                continue

            for column_b, coefficient in correlations.items():

                if str(column_b).strip().lower() in excluded_columns:
                    continue

                if column_a == column_b:
                    continue

                pair = tuple(
                    sorted([
                        str(column_a),
                        str(column_b)
                    ])
                )

                if pair in seen_pairs:
                    continue

                seen_pairs.add(pair)

                try:

                    coefficient = float(coefficient)

                except (TypeError, ValueError):

                    continue

                statistical_facts[
                    "meaningful_correlations"
                ].append({

                    "feature_1": pair[0],

                    "feature_2": pair[1],

                    "coefficient": round(
                        coefficient,
                        6
                    )

                })

    statistical_facts[
        "meaningful_correlations"
    ].sort(
        key=lambda item: abs(
            item["coefficient"]
        ),
        reverse=True
    )

    return statistical_facts


# =========================================
# AI ASSISTANT - STREAMING CHAT
# =========================================

@router.post("/assistant/chat", dependencies=[Depends(get_current_user)])
def assistant_chat(request: AssistantChatRequest):

    db = None

    try:

        # ---------------------------------
        # VALIDATE TASK
        # ---------------------------------

        allowed_tasks = {

            "general",

            "reasoning",

            "planning",

            "coding",

            "debugging",

            "explanation",

            "fast"

        }

        task = request.task.lower().strip()

        if task not in allowed_tasks:

            raise HTTPException(
                status_code=400,
                detail="Unsupported AI assistant task."
            )

        if not request.message.strip():

            raise HTTPException(
                status_code=400,
                detail="Message cannot be empty."
            )

        # ---------------------------------
        # PROJECT CONTEXT
        # ---------------------------------

        project_context = ""

        if request.job_id:

            db = SessionLocal()

            project = (
                db.query(ProjectRecord)
                .filter(
                    ProjectRecord.job_id == request.job_id
                )
                .first()
            )

            if project is None:

                raise HTTPException(
                    status_code=404,
                    detail="Selected project was not found."
                )

            results = project.results or {}

            automl = results.get(
                "automl"
            ) or {}

            evaluation = results.get(
                "evaluation"
            ) or {}

            dataset = results.get(
                "dataset"
            ) or {}

            preprocessing = results.get(
                "preprocessing"
            ) or {}

            eda = results.get(
                "eda"
            ) or {}

            features = results.get(
                "features"
            ) or {}

            # ---------------------------------
            # MODEL COMPARISON
            # ---------------------------------

            comparison = automl.get(
                "model_comparison",
                []
            )

            if not isinstance(comparison, list):
                comparison = []

            # ---------------------------------
            # SAVED MODELS
            # ---------------------------------

            saved_models = automl.get(
                "saved_models",
                []
            )

            if not isinstance(saved_models, list):
                saved_models = []

            # ---------------------------------
            # BEST MODEL
            # ---------------------------------

            declared_best_name = automl.get(
                "best_model"
            )

            selection_metric = automl.get(
                "selection_metric"
            )

            if not selection_metric:

                selection_metric = (

                    "weighted_f1"

                    if automl.get(
                        "problem_type"
                    ) == "classification"

                    else "r2"

                )

            best_model_summary = None

            for model in saved_models:

                if not isinstance(model, dict):
                    continue

                if (
                    model.get("model_name")
                    == declared_best_name
                ):

                    best_model_summary = model
                    break

            if best_model_summary is None:

                valid_saved_models = [

                    model

                    for model in saved_models

                    if (

                        isinstance(model, dict)

                        and isinstance(
                            model.get("selection_score"),
                            (int, float)
                        )

                    )

                ]

                if valid_saved_models:

                    best_model_summary = max(

                        valid_saved_models,

                        key=lambda item: item[
                            "selection_score"
                        ]

                    )

            # ---------------------------------
            # COMPACT MODEL COMPARISON
            # ---------------------------------

            compact_comparison = []

            for item in comparison:

                if not isinstance(item, dict):
                    continue

                metrics = item.get(
                    "metrics"
                ) or {}

                if not isinstance(metrics, dict):
                    metrics = {}

                compact_comparison.append({

                    "model_name": item.get(
                        "model_name"
                    ),

                    "status": item.get(
                        "status"
                    ),

                    "metrics": {

                        key: metrics.get(key)

                        for key in [

                            "accuracy",

                            "precision_weighted",

                            "recall_weighted",

                            "f1_weighted",

                            "mae",

                            "mse",

                            "rmse",

                            "r2"

                        ]

                        if key in metrics

                    },

                    "selection_score": item.get(
                        "selection_score"
                    )

                })

            # ---------------------------------
            # BEST MODEL DETAILS
            # ---------------------------------

            compact_best_model = None

            if best_model_summary:

                metrics = (
                    best_model_summary.get(
                        "metrics"
                    ) or {}
                )

                compact_best_model = {

                    "model_name": best_model_summary.get(
                        "model_name"
                    ),

                    "problem_type": best_model_summary.get(
                        "problem_type"
                    ),

                    "selection_score": (
                        best_model_summary.get(
                            "selection_score"
                        )
                    ),

                    "metrics": {

                        key: metrics.get(key)

                        for key in [

                            "accuracy",

                            "precision_weighted",

                            "recall_weighted",

                            "f1_weighted",

                            "mae",

                            "mse",

                            "rmse",

                            "r2"

                        ]

                        if key in metrics

                    }

                }

            # ---------------------------------
            # CROSS VALIDATION
            # ---------------------------------

            cross_validation = evaluation.get(
                "cross_validation",
                {}
            )

            # ---------------------------------
            # FEATURE IMPORTANCE
            # ---------------------------------

            feature_importance = evaluation.get(
                "feature_importance",
                []
            )

            if not isinstance(feature_importance, list):
                feature_importance = []

            feature_importance = feature_importance[:10]

            # ---------------------------------
            # EDA SUMMARY
            # ---------------------------------

            eda_overview = eda.get(
                "overview",
                {}
            )

            eda_insights = eda.get(
                "insights",
                []
            )

            if not isinstance(eda_insights, list):
                eda_insights = []

            eda_insights = eda_insights[:8]

            # ---------------------------------
            # VERIFIED STATISTICAL FACTS
            # ---------------------------------

            statistical_facts = build_statistical_facts(
                eda=eda,
                features=features
            )

            # ---------------------------------
            # BUILD PROJECT CONTEXT
            # ---------------------------------

            context = {

                "project": {

                    "job_id": project.job_id,

                    "prompt": project.prompt,

                    "status": project.status,

                    "progress": project.progress,

                    "current_step": project.current_step

                },

                "dataset": {

                    "dataset_name": dataset.get(
                        "dataset_name"
                    ),

                    "source": dataset.get(
                        "source"
                    ),

                    "filename": dataset.get(
                        "filename"
                    ),

                    "inspection": dataset.get(
                        "inspection"
                    )

                },

                "preprocessing": {

                    "status": preprocessing.get(
                        "status"
                    ),

                    "report": preprocessing.get(
                        "report"
                    )

                },

                "features": features,

                "statistical_facts": statistical_facts,

                "eda": {

                    "overview": eda_overview,

                    "insights": eda_insights

                },

                "automl": {

                    "status": automl.get(
                        "status"
                    ),

                    "problem_type": automl.get(
                        "problem_type"
                    ),

                    "best_model": declared_best_name,

                    "selection_metric": selection_metric,

                    "best_model_summary": compact_best_model,

                    "model_comparison": compact_comparison,

                    "training_rows": automl.get(
                        "training_rows"
                    ),

                    "testing_rows": automl.get(
                        "testing_rows"
                    ),

                    "total_algorithms": automl.get(
                        "total_algorithms"
                    ),

                    "successful_algorithms": automl.get(
                        "successful_algorithms"
                    ),

                    "failed_algorithms": automl.get(
                        "failed_algorithms"
                    )

                },

                "evaluation": {

                    "cross_validation": cross_validation,

                    "feature_importance": feature_importance

                }

            }

            project_context = json.dumps(
                context,
                indent=2,
                default=str
            )

        # ---------------------------------
        # CONVERSATION HISTORY
        # ---------------------------------

        conversation = []

        for item in request.history[-8:]:

            role = item.get(
                "role",
                ""
            ).lower()

            content = item.get(
                "content",
                ""
            ).strip()

            if (
                role in ("user", "assistant")
                and content
            ):

                conversation.append(
                    f"{role.upper()}: {content[:2000]}"
                )

        history_text = "\n".join(conversation)

        # ---------------------------------
        # SYSTEM PROMPT
        # ---------------------------------

        system_prompt = DATA_SCIENTIST_PROMPT

        system_prompt += """

AUTHORITATIVE PROJECT DATA RULES:

1. Treat supplied project context as the source
   of truth for project-specific answers.

2. Never invent model metrics, dataset statistics,
   training results or evaluation results.

3. When discussing the best model, use the supplied
   best_model_summary.

4. For classification, distinguish:
   - Accuracy
   - Weighted precision
   - Weighted recall
   - Weighted F1
   - Selection score

5. Classification selection score is weighted F1,
   not accuracy.

6. For regression, selection score is R2.

7. Never describe selection_score as accuracy.

8. Test metrics and cross-validation metrics are
   different measurements. Never mix them.

9. If a metric is unavailable, say it is unavailable.

10. Distinguish measured evidence from general
    algorithm characteristics.

11. Do not claim a model is best across all projects
    when only one project is supplied.

12. If the selected project is incomplete or failed,
    clearly explain its current status.

13. If the user asks about a project but no project
    context is supplied, ask them to select a project.

14. Use exact numerical values from the context.

STATISTICAL REASONING REQUIREMENTS:

15. Use statistical_facts as the authoritative source
    for class distribution and meaningful correlations.

16. CLASS BALANCE:
    - If is_balanced is true, the dataset is balanced.
    - If is_balanced is false, the dataset is imbalanced.
    - If class distribution is unavailable, say so.
    - Never contradict the supplied class counts.

17. CORRELATION:
    - Use only meaningful_correlations when explaining
      feature relationships.
    - Positive coefficients indicate positive association.
    - Negative coefficients indicate negative association.
    - Correlation does not prove causation.
    - Explain strength using actual coefficients.
    - Never invent correlation values.

18. IDENTIFIER HANDLING:
    - Never treat excluded identifier columns as
      meaningful scientific features.
    - If the user asks about ID correlations, explain
      why identifier correlations can be misleading.
    - Mention that excluded identifiers were removed
      from feature engineering when relevant.

19. CONSISTENCY:
    - Check that numerical evidence supports the conclusion.
    - Never call equal class counts imbalanced.
    - Never describe an excluded ID column as a
      meaningful predictive feature.

20. If statistical facts are missing, do not guess.
"""

        # ---------------------------------
        # TASK-SPECIFIC INSTRUCTIONS
        # ---------------------------------

        if task == "planning":

            system_prompt += (
                "\n\n" + PLANNING_PROMPT
            )

        elif task in ("coding", "debugging"):

            system_prompt += (
                "\n\n" + CODING_PROMPT
            )

        elif task == "reasoning":

            system_prompt += """

REASONING MODE:

- Analyze the problem carefully.
- Consider relevant alternatives.
- Explain conclusions using available evidence.
- Identify assumptions and missing information.
"""

        elif task == "fast":

            system_prompt += """

FAST RESPONSE MODE:

- Answer directly.
- Avoid unnecessary explanations.
- Prioritize useful information.
"""

        elif task == "explanation":

            system_prompt += """

EXPLANATION MODE:

- Teach concepts step by step.
- Use simple English.
- Include practical examples.
- Explain technical terminology.
- Connect explanations to the selected project.
"""

        # ---------------------------------
        # BUILD MESSAGE
        # ---------------------------------

        message_parts = []

        if project_context:

            message_parts.append(
                """
IMPORTANT:

The following information was retrieved from
the user's actual DatascienceAI project.

Use exact stored values.

The statistical_facts section contains
precomputed statistical evidence.

Do not contradict these verified facts.

PROJECT INFORMATION:

"""
                + project_context
            )

        if history_text:

            message_parts.append(
                "PREVIOUS CONVERSATION:\n"
                + history_text
            )

        message_parts.append(
            "CURRENT USER QUESTION:\n"
            + request.message.strip()
        )

        final_message = "\n\n".join(
            message_parts
        )

        # ---------------------------------
        # CLOSE DATABASE BEFORE STREAMING
        # ---------------------------------

        if db is not None:

            db.close()

            db = None

        # ---------------------------------
        # STREAM RESPONSE
        # ---------------------------------

        def generate():

            try:

                for event in llm_manager.stream_chat_with_metadata(

                    message=final_message,

                    task=task,

                    model=request.model,

                    system_prompt=system_prompt

                ):

                    event["job_id"] = request.job_id

                    yield (
                        "data: "
                        + json.dumps(
                            event,
                            default=str
                        )
                        + "\n\n"
                    )

                yield (
                    "data: "
                    + json.dumps({

                        "type": "done",

                        "job_id": request.job_id,

                        "task": task

                    })
                    + "\n\n"
                )

            except Exception:

                logger.exception(
                    "AI Assistant streaming failed."
                )

                yield (
                    "data: "
                    + json.dumps({

                        "type": "error",

                        "message": (
                            "AI Assistant could not complete "
                            "the response. Check Ollama and try again."
                        )

                    })
                    + "\n\n"
                )

        return StreamingResponse(

            generate(),

            media_type="text/event-stream",

            headers={

                "Cache-Control": "no-cache",

                "Connection": "keep-alive",

                "X-Accel-Buffering": "no"

            }

        )

    except HTTPException:
        raise

    except Exception as error:

        logger.exception(
            "AI Assistant request failed."
        )

        raise HTTPException(
            status_code=500,
            detail="AI Assistant could not start streaming."
        ) from error

    finally:

        if db is not None:
            db.close()


# =========================================
# AI ASSISTANT - AVAILABLE MODELS
# =========================================

@router.get("/assistant/models", dependencies=[Depends(get_current_user)])
def get_assistant_models():

    try:

        installed = llm_manager.get_installed_models()

        preferences = llm_manager.preferences

        models = []

        for model_name in installed:

            recommended_tasks = [

                task

                for task, candidates in preferences.items()

                if model_name in candidates

            ]

            models.append({

                "name": model_name,

                "installed": True,

                "recommended_tasks": recommended_tasks

            })

        return {

            "status": "success",

            "total": len(models),

            "models": models,

            "default": "auto"

        }

    except Exception as error:

        logger.exception(
            "Could not retrieve AI Assistant models."
        )

        raise HTTPException(
            status_code=503,
            detail="Unable to retrieve Ollama models."
        ) from error
