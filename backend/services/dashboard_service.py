import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class ProjectDashboardService:

    def __init__(self, report_dir: Path):
        self.report_dir = Path(report_dir).resolve()

    @staticmethod
    def safe_dict(value: Any) -> dict:
        return value if isinstance(value, dict) else {}

    @staticmethod
    def safe_list(value: Any) -> list:
        return value if isinstance(value, list) else []

    def build_dashboard(self, project) -> dict:

        results = self.safe_dict(project.results)

        dataset = self.safe_dict(results.get("dataset"))
        preprocessing = self.safe_dict(results.get("preprocessing"))
        eda = self.safe_dict(results.get("eda"))
        features = self.safe_dict(results.get("features"))
        automl = self.safe_dict(results.get("automl"))
        evaluation = self.safe_dict(results.get("evaluation"))

        # Dataset information
        inspection = self.safe_dict(
            dataset.get("inspection")
        )

        dataset_overview = {
            "name": (
                dataset.get("dataset_name")
                or dataset.get("name")
                or "Dataset"
            ),
            "source": dataset.get("source"),
            "filename": dataset.get("filename"),
            "rows": dataset.get("rows", inspection.get("rows")),
            "columns": dataset.get("columns", inspection.get("columns")),
            "inspection": inspection,
        }

        # Model information
        saved_models = self.safe_list(
            automl.get("saved_models")
        )

        comparison = self.safe_list(
            automl.get("model_comparison")
        )

        best_model_name = automl.get("best_model")

        best_model = next(
            (
                model for model in saved_models
                if isinstance(model, dict)
                and model.get("model_name") == best_model_name
            ),
            None
        )

        # Feature importance
        feature_importance = (
            evaluation.get("feature_importance")
            or features.get("feature_importance")
            or []
        )

        # Visualization references
        charts = self.safe_dict(
            eda.get("charts")
        )

        chart_items = []

        for name, path in charts.items():
            if isinstance(path, str):
                chart_items.append({
                    "name": str(name).replace("_", " ").title(),
                    "file_path": path,
                })

        # Corresponding project PDF
        filename = f"datascienceai_report_{project.job_id}.pdf"
        report_path = self.report_dir / filename

        report_available = (
            report_path.is_file()
            and report_path.resolve().parent == self.report_dir
        )

        report = {
            "available": report_available,
            "filename": filename if report_available else None,
            "download_url": (
                f"/api/reports/download/{filename}"
                if report_available else None
            ),
            "file_size_bytes": (
                report_path.stat().st_size
                if report_available else None
            ),
        }

        return {
            "status": "success",

            "project": {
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
                ),
            },

            "dataset": dataset_overview,

            "preprocessing": preprocessing,

            "eda": {
                **eda,
                "charts": chart_items,
            },

            "features": features,

            "automl": {
                **automl,
                "saved_models": saved_models,
                "model_comparison": comparison,
                "best_model_details": best_model,
            },

            "evaluation": evaluation,

            "report": report,

            "summary": {
                "dataset_available": bool(dataset),
                "preprocessing_available": bool(preprocessing),
                "eda_available": bool(eda),
                "features_available": bool(features),
                "automl_available": bool(automl),
                "evaluation_available": bool(evaluation),
                "visualization_count": len(chart_items),
                "trained_model_count": len(saved_models),
                "report_available": report_available,
            },
        }


