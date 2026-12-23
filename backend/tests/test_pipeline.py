import pandas as pd
import numpy as np
import pytest
from pathlib import Path
# Backend imports
from data.preprocessing import preprocessor
from data.eda import eda_engine
from ml.features import feature_engineer
from ml.automl import automl_engine
from ml.evaluation import model_evaluator
from ml.prediction import prediction_engine
from reporting.reports import report_generator


# ==========================================================
# TEST 1: Backend Module Imports
# ==========================================================

def test_backend_imports():
    assert preprocessor is not None
    assert eda_engine is not None
    assert feature_engineer is not None
    assert automl_engine is not None
    assert model_evaluator is not None
    assert prediction_engine is not None
    assert report_generator is not None


# ==========================================================
# TEST 2: Dataset Inspection
# ==========================================================

def test_dataset_inspection():

    df = pd.DataFrame({
        "age": [20, 25, 30, 35],
        "salary": [20000, 25000, 30000, 35000],
        "city": ["Madurai", "Chennai", "Trichy", "Madurai"]
    })

    result = preprocessor.inspect_dataset(df)

    assert result is not None
    assert len(df) == 4
    assert len(df.columns) == 3


# ==========================================================
# TEST 3: Missing Value Detection
# ==========================================================

def test_missing_value_detection():

    df = pd.DataFrame({
        "age": [20, np.nan, 30, 40],
        "salary": [20000, 25000, np.nan, 40000],
        "city": ["Madurai", "Chennai", None, "Trichy"]
    })

    result = preprocessor.detect_missing_values(df)

    assert result is not None
    assert df.isnull().sum().sum() == 3


# ==========================================================
# TEST 4: Missing Value Handling
# ==========================================================
def test_missing_value_handling():
    import pandas as pd
    from data.preprocessing import preprocessor

    df = pd.DataFrame({
        "age": [20, None, 40],
        "salary": [20000, 30000, None],
        "city": ["Madurai", None, "Chennai"]
    })

    cleaned, report = preprocessor.handle_missing_values(
        df.copy()
    )

    assert isinstance(cleaned, pd.DataFrame)
    assert cleaned.isnull().sum().sum() == 0

    assert report["remaining_missing_values"] == 0
    assert "age" in report["columns_processed"]
    assert "salary" in report["columns_processed"]
    assert "city" in report["columns_processed"]


# ==========================================================
# TEST 5: Duplicate Removal
# ==========================================================

def test_duplicate_removal():
    import pandas as pd
    from data.preprocessing import preprocessor

    df = pd.DataFrame({
        "name": ["A", "B", "B", "C"],
        "age": [20, 25, 25, 30]
    })

    cleaned, report = preprocessor.remove_duplicates(
        df.copy()
    )

    assert isinstance(cleaned, pd.DataFrame)
    assert len(cleaned) == 3

    assert report["duplicates_found"] == 1
    assert report["duplicates_removed"] == 1

# ==========================================================
# TEST 6: EDA Analysis
# ==========================================================

def test_eda_analysis():
    import pandas as pd
    from data.eda import eda_engine

    df = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45],
        "salary": [20000, 25000, 30000, 35000, 40000, 45000],
        "experience": [1, 2, 3, 4, 5, 6],
        "purchased": [0, 1, 0, 1, 0, 1]
    })

    result = eda_engine.analyze(
        df,
        dataset_name="unit_test_dataset",
        target_column="purchased",
        generate_chart_files=False,
        generate_ai=False
    )

    assert result["status"] == "success"

    assert "overview" in result
    assert "statistical_summary" in result
    assert "column_analysis" in result
    assert "missing_values" in result
    assert "correlation" in result
    assert "distributions" in result
    assert "outliers" in result
    assert "target_analysis" in result
    assert "charts" in result
    assert "insights" in result

    assert result["ai_insights"]["status"] == "skipped"
    assert "report_path" in result
# ==========================================================
# TEST 7: Feature Engineering
# ==========================================================

def test_feature_engineering():

    df = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45, 50, 55],
        "attendance": [60, 65, 70, 75, 80, 85, 90, 95],
        "study_hours": [1, 2, 3, 4, 5, 6, 7, 8],
        "result": [0, 0, 0, 0, 1, 1, 1, 1]
    })

    target = feature_engineer.detect_target(
        df,
        "predict result"
    )

    assert target == "result"

    result = feature_engineer.engineer_features(
        df,
        target_name=target
    )

    assert result is not None
    assert "X" in result
    assert "y" in result
    assert not result["X"].empty


# ==========================================================
# TEST 8: Problem Type Detection
# ==========================================================

def test_problem_type_detection():
    import pandas as pd
    from ml.features import feature_engineer

    # 20 rows with two classes.
    # Unique ratio = 2 / 20 = 0.10
    classification_target = pd.Series(
        [0, 1] * 10
    )

    regression_target = pd.Series([
        12.5, 18.2, 23.7, 29.1, 34.6,
        41.3, 47.8, 53.2, 59.7, 65.4,
        71.9, 78.3, 84.6, 91.2, 97.5,
        103.8, 110.4, 116.7, 123.1, 130.5
    ])

    classification_result = (
        feature_engineer.detect_problem_type(
            classification_target
        )
    )

    regression_result = (
        feature_engineer.detect_problem_type(
            regression_target
        )
    )

    assert classification_result == "classification"
    assert regression_result == "regression"

# ==========================================================
# TEST 9: Prediction Input Preparation
# ==========================================================

def test_prediction_input_preparation():

    data = {
        "age": 25,
        "salary": 30000,
        "experience": 3
    }

    result = prediction_engine.prepare_input(data)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 1
    assert list(result.columns) == [
        "age",
        "salary",
        "experience"
    ]


# ==========================================================
# TEST 10: Prediction History
# ==========================================================

def test_prediction_history():

   result = prediction_engine.get_history(
   user_email="test_user@example.com"
)

   assert isinstance(result, list)


# ==========================================================
# TEST 11: Report Dataset Summary
# ==========================================================

def test_report_dataset_summary():

    df = pd.DataFrame({
        "age": [20, 25, 30, 35],
        "salary": [20000, 25000, 30000, 35000]
    })

    result = report_generator.generate_dataset_summary(df)

    assert result is not None
    assert isinstance(result, dict)


# ==========================================================
# TEST 12: Invalid Dataset Validation
# ==========================================================

def test_empty_dataset_validation():

    df = pd.DataFrame()

    with pytest.raises(ValueError):
        preprocessor.inspect_dataset(df)
        # ============================================================
# PHASE 10 - STEP 3: DATASET COLLECTION TESTS
# ============================================================

def test_dataset_discovery(monkeypatch):
    from data.collection import dataset_collection

    sample_datasets = [
        {
            "name": "Iris Dataset",
            "source": "Hugging Face",
            "relevance_score": 90
        },
        {
            "name": "Flower Dataset",
            "source": "UCI",
            "relevance_score": 80
        }
    ]

    monkeypatch.setattr(
        dataset_collection,
        "generate_queries",
        lambda prompt: ["iris dataset"]
    )

    monkeypatch.setattr(
        dataset_collection,
        "search_huggingface",
        lambda queries: sample_datasets[:1]
    )

    monkeypatch.setattr(
        dataset_collection,
        "search_kaggle",
        lambda queries: []
    )

    monkeypatch.setattr(
        dataset_collection,
        "search_uci",
        lambda queries: sample_datasets[1:]
    )

    monkeypatch.setattr(
        dataset_collection,
        "search_github",
        lambda queries: []
    )

    monkeypatch.setattr(
        dataset_collection,
        "remove_duplicates",
        lambda items: items
    )

    monkeypatch.setattr(
        dataset_collection,
        "identify_domain",
        lambda prompt: "iris"
    )

    result = dataset_collection.discover_datasets(
        "Find an iris dataset"
    )

    assert result["status"] == "success"
    assert result["total_datasets_found"] == 2
    assert len(result["datasets"]) == 2
    assert result["requested_domain"] == "iris"


def test_empty_dataset_discovery():
    from data.collection import dataset_collection

    result = dataset_collection.discover_datasets("")

    assert result["status"] == "error"


def test_domain_dataset_validation():
    import pandas as pd
    from data.collection import dataset_collection

    iris_df = pd.DataFrame({
        "sepal_length": [5.1, 4.9, 6.2],
        "petal_length": [1.4, 1.4, 4.5],
        "species": ["setosa", "setosa", "versicolor"]
    })

    invalid_df = pd.DataFrame({
        "age": [20, 25, 30],
        "salary": [20000, 30000, 40000]
    })

    assert dataset_collection.validate_domain_dataset(
        iris_df, "iris"
    ) is True

    assert dataset_collection.validate_domain_dataset(
        invalid_df, "iris"
    ) is False

    assert dataset_collection.validate_domain_dataset(
        invalid_df, None
    ) is True


def test_dataset_inspection_details():
    import pandas as pd
    from data.collection import dataset_collection

    df = pd.DataFrame({
        "name": ["A", "B", "B", "C"],
        "age": [20, 25, 25, 30],
        "salary": [20000, None, None, 40000]
    })

    result = dataset_collection.inspect_dataset(df)

    assert result["rows"] == 4
    assert result["columns"] == 3

    assert result["missing_values"] == 2
    assert result["duplicate_rows"] == 1

    assert result["integrity_status"] == "valid"
    assert "name" in result["column_names"]


def test_duplicate_dataset_detection(tmp_path, monkeypatch):
    from data.collection import dataset_collection

    current_file = tmp_path / "current.csv"
    duplicate_file = tmp_path / "duplicate.csv"

    content = "name,age\nA,20\nB,25\n"

    current_file.write_text(content, encoding="utf-8")
    duplicate_file.write_text(content, encoding="utf-8")

    monkeypatch.setattr(
        dataset_collection,
        "storage",
        tmp_path
    )

    result = dataset_collection.find_duplicate_dataset(
        current_file
    )

    assert result["is_duplicate"] is True
    assert result["duplicate_count"] == 1
    assert len(result["sha256"]) == 64


def test_dataset_metadata_extraction(tmp_path):
    import pandas as pd
    from data.collection import dataset_collection

    dataset_path = tmp_path / "metadata_test.csv"

    df = pd.DataFrame({
        "age": [20, 25, 30],
        "salary": [20000, 30000, 40000]
    })

    df.to_csv(dataset_path, index=False)

    result = dataset_collection.extract_metadata(
        dataset_path,
        source="Test"
    )

    assert result["dataset_name"] == "metadata_test"
    assert result["source"] == "Test"
    assert result["file_format"] == "CSV"

    assert result["rows"] == 3
    assert result["columns"] == 2

    assert result["integrity_status"] == "valid"


def test_automatic_dataset_download(tmp_path, monkeypatch):
    import pandas as pd
    from data.collection import dataset_collection

    dataset_path = tmp_path / "iris_test.csv"

    df = pd.DataFrame({
        "sepal_length": [5.1, 4.9, 6.2],
        "petal_length": [1.4, 1.4, 4.5],
        "species": ["setosa", "setosa", "versicolor"]
    })

    df.to_csv(dataset_path, index=False)

    candidate = {
        "name": "Iris Dataset",
        "source": "Hugging Face",
        "ranking_score": 95
    }

    monkeypatch.setattr(
        dataset_collection,
        "get_user_storage",
        lambda email: tmp_path
    )

    monkeypatch.setattr(
        dataset_collection,
        "discover_datasets",
        lambda prompt: {
            "datasets": [candidate],
            "source_summary": {
                "huggingface": 1,
                "kaggle": 0,
                "uci": 0,
                "github": 0
            }
        }
    )

    monkeypatch.setattr(
        dataset_collection,
        "rank_datasets",
        lambda datasets, prompt: datasets
    )

    monkeypatch.setattr(
        dataset_collection,
        "identify_domain",
        lambda prompt: "iris"
    )

    monkeypatch.setattr(
        dataset_collection,
        "download_huggingface_dataset",
        lambda name, storage_dir=None: {
            "status": "success",
            "local_path": str(dataset_path)
        }
    )

    monkeypatch.setattr(
        dataset_collection,
        "extract_metadata",
        lambda file_path, source=None: {
            "dataset_name": "iris_test",
            "source": source
        }
    )

    result = dataset_collection.select_and_download(
        "Find an iris dataset",
        user_email="test@example.com"
    )

    assert result["status"] == "success"
    assert result["name"] == "Iris Dataset"
    assert result["source"] == "Hugging Face"
    assert result["rows"] == 3
    assert result["columns"] == 3

    assert result["lifecycle"]["discovered"] is True
    assert result["lifecycle"]["downloaded"] is True
    assert result["lifecycle"]["validated"] is True

    assert result["final_source"] == "Hugging Face"
    # ============================================================
# PHASE 10 - STEP 4: PREPROCESSING TESTS
# ============================================================

import numpy as np
import pandas as pd

from data.preprocessing import preprocessor


def test_correct_data_types():
    df = pd.DataFrame({
        "age": ["20", "25", "30", "35", "40"],
        "city": ["Madurai", "Chennai", "Trichy", "Salem", "Erode"]
    })

    cleaned, report = preprocessor.correct_data_types(df)

    assert pd.api.types.is_numeric_dtype(cleaned["age"])
    assert cleaned["city"].dtype == object
    assert "age" in report


def test_detect_outliers():
    df = pd.DataFrame({
        "salary": [100, 110, 120, 130, 10000]
    })

    result = preprocessor.detect_outliers(df)

    assert "salary" in result
    assert result["salary"]["outlier_count"] >= 1


def test_handle_outliers():
    df = pd.DataFrame({
        "salary": [100, 110, 120, 130, 10000]
    })

    cleaned, report = preprocessor.handle_outliers(df)

    assert cleaned["salary"].max() < 10000
    assert report["salary"]["outliers_handled"] >= 1


def test_handle_outliers_none():
    df = pd.DataFrame({
        "salary": [100, 110, 120, 130, 10000]
    })

    cleaned, report = preprocessor.handle_outliers(
        df,
        method="none"
    )

    assert cleaned.equals(df)
    assert report == {}


def test_invalid_outlier_method():
    df = pd.DataFrame({
        "salary": [100, 200, 300, 400]
    })

    try:
        preprocessor.handle_outliers(df, method="invalid")
        assert False, "Expected ValueError"
    except ValueError:
        assert True


def test_categorical_encoding():
    df = pd.DataFrame({
        "city": ["Madurai", "Chennai", "Madurai"],
        "age": [20, 25, 30]
    })

    encoded, report = preprocessor.encode_categorical(df)

    assert "city" in report["original_categorical_columns"]
    assert "age" in encoded.columns
    assert len(encoded.columns) > len(df.columns)


def test_standard_scaling():
    df = pd.DataFrame({
        "age": [10, 20, 30, 40, 50]
    })

    scaled, report = preprocessor.scale_numerical(
        df,
        method="standard"
    )

    assert abs(scaled["age"].mean()) < 1e-8
    assert "age" in report["scaled_columns"]


def test_minmax_scaling():
    df = pd.DataFrame({
        "age": [10, 20, 30, 40, 50]
    })

    scaled, report = preprocessor.scale_numerical(
        df,
        method="minmax"
    )

    assert scaled["age"].min() == 0
    assert scaled["age"].max() == 1
    assert report["method"] == "minmax"


def test_invalid_scaling_method():
    df = pd.DataFrame({
        "age": [10, 20, 30]
    })

    try:
        preprocessor.scale_numerical(df, method="invalid")
        assert False, "Expected ValueError"
    except ValueError:
        assert True


def test_datetime_processing():
    df = pd.DataFrame({
        "date": [
            "2026-01-01",
            "2026-02-01",
            "2026-03-01"
        ],
        "sales": [100, 150, 200]
    })

    cleaned, report = preprocessor.process_datetime(df)

    assert "date" not in cleaned.columns
    assert "date_year" in cleaned.columns
    assert "date_month" in cleaned.columns
    assert "date_day" in cleaned.columns
    assert "date_dayofweek" in cleaned.columns
    assert report["date"]["converted"] is True

def test_remove_low_information_columns():
    df = pd.DataFrame({
        "age": list(range(10)),
        "constant": [1] * 10,
        "rare": [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    })

    cleaned, removed = (
        preprocessor.remove_low_information_columns(
            df,
            threshold=0.25
        )
    )

    assert "constant" not in cleaned.columns
    assert "rare" not in cleaned.columns
    assert "age" in cleaned.columns
    assert len(removed) == 2


def test_protected_columns():
    df = pd.DataFrame({
        "target": [1] * 10,
        "age": list(range(10))
    })

    cleaned, removed = (
        preprocessor.remove_low_information_columns(
            df,
            protected_columns=["target"]
        )
    )

    assert "target" in cleaned.columns
    assert len(removed) == 0


def test_quality_report():
    original = pd.DataFrame({
        "age": [20, 25, None],
        "salary": [1000, 2000, 3000]
    })

    processed = original.fillna(0)

    report = preprocessor.generate_quality_report(
        original,
        processed
    )

    assert report["original_shape"]["rows"] == 3
    assert report["processed_shape"]["columns"] == 2
    assert report["missing_values_before"] == 1
    assert report["missing_values_after"] == 0


def test_ml_pipeline_creation():
    X_train = pd.DataFrame({
        "age": [20, 25, 30, 35],
        "salary": [1000, 2000, 3000, 4000],
        "city": ["Madurai", "Chennai", "Madurai", "Salem"]
    })

    pipeline = preprocessor.build_ml_pipeline(X_train)

    assert pipeline is not None
    assert len(preprocessor.feature_columns) == 3
    assert "age" in preprocessor.numeric_columns
    assert "city" in preprocessor.categorical_columns


def test_training_data_transformation():
    X_train = pd.DataFrame({
        "age": [20, 25, 30, 35],
        "city": ["Madurai", "Chennai", "Madurai", "Salem"]
    })

    transformed = preprocessor.fit_transform_training_data(X_train)

    assert transformed.shape[0] == 4
    assert transformed.shape[1] >= 2


def test_test_data_transformation():
    X_train = pd.DataFrame({
        "age": [20, 25, 30, 35],
        "city": ["Madurai", "Chennai", "Madurai", "Salem"]
    })

    X_test = pd.DataFrame({
        "age": [40, 45],
        "city": ["Trichy", "Madurai"]
    })

    preprocessor.fit_transform_training_data(X_train)

    transformed = preprocessor.transform_test_data(X_test)

    assert transformed.shape[0] == 2


def test_test_data_missing_feature():
    X_train = pd.DataFrame({
        "age": [20, 25, 30, 35],
        "salary": [1000, 2000, 3000, 4000]
    })

    X_test = pd.DataFrame({
        "age": [40, 45]
    })

    preprocessor.fit_transform_training_data(X_train)

    try:
        preprocessor.transform_test_data(X_test)
        assert False, "Expected ValueError"
    except ValueError as error:
        assert "Missing test features" in str(error)


def test_data_leakage_prevention():
    X_train = pd.DataFrame({
        "age": [10, 20, 30, 40]
    })

    X_test = pd.DataFrame({
        "age": [1000]
    })

    preprocessor.fit_transform_training_data(X_train)

    scaler = (
        preprocessor.ml_pipeline
        .named_transformers_["numeric"]
        .named_steps["scaler"]
    )

    # Scaler must learn only from training data.
    assert scaler.mean_[0] == 25

    transformed = preprocessor.transform_test_data(X_test)

    # Test data should be transformed using training statistics.
    assert transformed[0][0] > 10


def test_clean_dataset():
    df = pd.DataFrame({
        "Student Name": ["A", "B", "B", None],
        "Age": ["20", "25", "25", None],
        "Marks": [80, 90, 90, None]
    })

    cleaned = preprocessor.clean_dataset(df)

    assert "student_name" in cleaned.columns
    assert "age" in cleaned.columns
    assert cleaned.duplicated().sum() == 0
    assert pd.api.types.is_numeric_dtype(cleaned["age"])


def test_complete_preprocessing_workflow(tmp_path, monkeypatch):
    import data.preprocessing as preprocessing_module

    monkeypatch.setattr(
        preprocessing_module,
        "PROCESSED_DIR",
        tmp_path
    )

    df = pd.DataFrame({
        "age": [20, 25, 30, 35, 40],
        "salary": [1000, 2000, 3000, 4000, 5000],
        "city": ["Madurai", "Chennai", "Salem", "Trichy", "Madurai"]
    })

    result = preprocessor.preprocess(
        df,
        "phase10_test.csv"
    )

    assert result["status"] == "success"
    assert result["rows"] == 5
    assert result["columns"] == 3
    assert result["report"]["quality"] is not None

    saved_file = tmp_path / "phase10_test_cleaned.csv"

    assert saved_file.exists()

    saved_df = pd.read_csv(saved_file)

    assert len(saved_df) == 5
    # ============================================================
# PHASE 10 - STEP 5: EDA TESTING
# ============================================================

import json
import numpy as np
import pandas as pd

import data.eda as eda_module
from data.eda import eda_engine


def test_eda_dataset_inspection():
    df = pd.DataFrame({
        "age": [20, 25, 30],
        "city": ["Madurai", "Chennai", "Salem"]
    })

    result = eda_engine.inspect_dataset(df)

    assert result["rows"] == 3
    assert result["columns"] == 2
    assert "age" in result["numeric_columns"]
    assert "city" in result["categorical_columns"]


def test_eda_statistical_summary():
    df = pd.DataFrame({
        "age": [10, 20, 30, 40, 50],
        "city": ["A", "B", "A", "B", "A"]
    })

    result = eda_engine.statistical_summary(df)

    assert result["numerical"]["age"]["mean"] == 30
    assert result["numerical"]["age"]["median"] == 30
    assert result["numerical"]["age"]["minimum"] == 10
    assert result["numerical"]["age"]["maximum"] == 50

    assert result["categorical"]["city"]["unique_values"] == 2


def test_eda_column_type_analysis():
    df = pd.DataFrame({
        "age": [20, 30, 40],
        "city": ["A", "B", "C"],
        "date": pd.to_datetime([
            "2026-01-01",
            "2026-02-01",
            "2026-03-01"
        ])
    })

    result = eda_engine.analyze_column_types(df)

    assert "age" in result["numerical"]
    assert "city" in result["categorical"]
    assert "date" in result["datetime"]


def test_eda_missing_value_analysis():
    df = pd.DataFrame({
        "age": [20, None, 40, None],
        "salary": [1000, 2000, 3000, 4000]
    })

    result = eda_engine.analyze_missing_values(df)

    assert result["age"]["missing_count"] == 2
    assert result["age"]["missing_percentage"] == 50
    assert result["salary"]["status"] == "complete"


def test_eda_correlation_analysis():
    df = pd.DataFrame({
        "age": [1, 2, 3, 4, 5],
        "salary": [10, 20, 30, 40, 50]
    })

    result = eda_engine.analyze_correlations(df)

    assert result["method"] == "pearson"
    assert len(result["strong_correlations"]) == 1
    assert result["strong_correlations"][0]["relationship"] == "positive"


def test_eda_insufficient_correlation_columns():
    df = pd.DataFrame({
        "age": [20, 30, 40],
        "city": ["A", "B", "C"]
    })

    result = eda_engine.analyze_correlations(df)

    assert result["matrix"] == {}
    assert "required" in result["message"]


def test_eda_distribution_analysis():
    df = pd.DataFrame({
        "age": [10, 20, 30, 40, 50]
    })

    result = eda_engine.analyze_distributions(df)

    assert "age" in result
    assert result["age"]["distribution"]["mean"] == 30
    assert result["age"]["distribution"]["median"] == 30
    assert len(result["age"]["histogram"]["counts"]) > 0


def test_eda_outlier_analysis():
    df = pd.DataFrame({
        "salary": [100, 110, 120, 130, 10000]
    })

    result = eda_engine.analyze_outliers(df)

    assert "salary" in result
    assert result["salary"]["outlier_count"] >= 1
    assert 10000.0 in result["salary"]["outlier_values"]


def test_eda_regression_target():
    df = pd.DataFrame({
        "age": list(range(1, 21)),
        "price": [float(x * 100) for x in range(1, 21)]
    })

    result = eda_engine.analyze_target(df, "price")

    assert result["available"] is True
    assert result["task_type"] == "regression"
    assert result["statistics"]["mean"] == 1050


def test_eda_classification_target():
    df = pd.DataFrame({
        "age": list(range(20)),
        "target": [0, 1] * 10
    })

    result = eda_engine.analyze_target(df, "target")

    assert result["available"] is True
    assert result["task_type"] == "classification"
    assert result["class_distribution"]["0"] == 10
    assert result["class_distribution"]["1"] == 10


def test_eda_target_not_supplied():
    df = pd.DataFrame({
        "age": [20, 30, 40]
    })

    result = eda_engine.analyze_target(df)

    assert result["available"] is False


def test_eda_invalid_target():
    df = pd.DataFrame({
        "age": [20, 30, 40]
    })

    try:
        eda_engine.analyze_target(df, "unknown")
        assert False, "Expected ValueError"
    except ValueError:
        assert True


def test_eda_all_missing_target():
    df = pd.DataFrame({
        "target": [None, None, None]
    })

    result = eda_engine.analyze_target(df, "target")

    assert result["available"] is True
    assert "error" in result


def test_eda_rule_based_insights():
    report = {
        "overview": {
            "rows": 100,
            "columns": 3
        },
        "missing_values": {
            "age": {
                "missing_count": 5,
                "missing_percentage": 5
            }
        },
        "correlation": {
            "strong_correlations": [
                {
                    "column_1": "age",
                    "column_2": "salary",
                    "relationship": "positive",
                    "correlation": 0.95
                }
            ]
        },
        "outliers": {
            "salary": {
                "outlier_count": 2
            }
        },
        "column_analysis": {
            "numerical": {
                "constant": {
                    "unique_values": 1
                }
            }
        }
    }

    insights = eda_engine.generate_rule_based_insights(report)

    types = [item["type"] for item in insights]

    assert "dataset_overview" in types
    assert "missing_values" in types
    assert "strong_correlation" in types
    assert "outliers" in types
    assert "constant_column" in types


def test_eda_ai_insights_fallback(monkeypatch):
    class MockResponse:
        def raise_for_status(self):
            raise RuntimeError("Ollama unavailable")

    class MockRequests:
        @staticmethod
        def post(*args, **kwargs):
            return MockResponse()

    monkeypatch.setattr(
        eda_module,
        "requests",
        MockRequests()
    )

    report = {
    "overview": {
        "rows": 10,
        "columns": 2
    },
    "statistical_summary": {
        "numerical": {},
        "categorical": {}
    },
    "column_analysis": {
        "numerical": {}
    },
    "missing_values": {},
    "correlation": {
        "strong_correlations": []
    },
    "outliers": {},
    "target_analysis": {
        "available": False
    }
}
    result = eda_engine.generate_ai_insights(report)

    assert result["status"] == "fallback"
    assert result["provider"] == "rule_based_fallback"

def test_eda_ai_insights_success(monkeypatch):

    class MockResponse:

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "response": "Age and salary show a positive relationship."
            }

    class MockRequests:

        @staticmethod
        def post(*args, **kwargs):
            return MockResponse()

    monkeypatch.setattr(
        eda_module,
        "requests",
        MockRequests()
    )

    report = {
        "overview": {
            "rows": 10,
            "columns": 2
        },
        "statistical_summary": {
            "numerical": {},
            "categorical": {}
        },
        "column_analysis": {
            "numerical": {}
        },
        "missing_values": {},
        "correlation": {
            "strong_correlations": []
        },
        "outliers": {},
        "target_analysis": {
            "available": False
        }
    }

    result = eda_engine.generate_ai_insights(report)

    assert result["status"] == "success"
    assert result["provider"] == "ollama"
    assert "positive relationship" in result["insights"]

def test_eda_chart_generation(tmp_path):
    df = pd.DataFrame({
        "age": [20, 25, 30, 35, 40],
        "salary": [1000, 2000, 3000, 4000, 5000],
        "city": ["A", "B", "A", "C", "B"]
    })

    monkeypatch = None

    original_chart_dir = eda_engine.chart_dir

    try:
        eda_engine.chart_dir = tmp_path

        charts = eda_engine.generate_charts(
            df,
            "test_dataset"
        )

        assert len(charts) > 0

        for path in charts.values():
            assert pd.notna(path)
            assert __import__("pathlib").Path(path).exists()

    finally:
        eda_engine.chart_dir = original_chart_dir


def test_eda_report_saving(tmp_path):
    original_report_dir = eda_engine.report_dir

    try:
        eda_engine.report_dir = tmp_path

        report = {
            "status": "success",
            "overview": {
                "rows": 10,
                "columns": 2
            }
        }

        path = eda_engine.save_report(
            report,
            "test_dataset"
        )

        assert __import__("pathlib").Path(path).exists()

        with open(path, "r", encoding="utf-8") as file:
            saved = json.load(file)

        assert saved["status"] == "success"

    finally:
        eda_engine.report_dir = original_report_dir


def test_complete_eda_workflow(tmp_path):
    df = pd.DataFrame({
        "age": list(range(1, 21)),
        "salary": [x * 1000 for x in range(1, 21)],
        "city": ["Madurai", "Chennai"] * 10,
        "target": [0, 1] * 10
    })

    original_chart_dir = eda_engine.chart_dir
    original_report_dir = eda_engine.report_dir

    try:
        eda_engine.chart_dir = tmp_path / "charts"
        eda_engine.report_dir = tmp_path / "reports"

        eda_engine.chart_dir.mkdir(parents=True)
        eda_engine.report_dir.mkdir(parents=True)

        result = eda_engine.analyze(
            df,
            dataset_name="phase10_eda_test",
            target_column="target",
            generate_chart_files=True,
            generate_ai=False
        )

        assert result["status"] == "success"
        assert result["overview"]["rows"] == 20
        assert result["target_analysis"]["task_type"] == "classification"
        assert result["ai_insights"]["status"] == "skipped"
        assert len(result["charts"]) > 0

        assert __import__("pathlib").Path(
            result["report_path"]
        ).exists()

    finally:
        eda_engine.chart_dir = original_chart_dir
        eda_engine.report_dir = original_report_dir


def test_eda_empty_dataset():
    try:
        eda_engine.analyze(pd.DataFrame())
        assert False, "Expected ValueError"
    except ValueError:
        assert True


def test_eda_duplicate_columns():
    df = pd.DataFrame(
        [[1, 2], [3, 4]],
        columns=["age", "age"]
    )

    try:
        eda_engine.analyze(df)
        assert False, "Expected ValueError"
    except ValueError as error:
        assert "duplicate column" in str(error).lower()
        # ============================================================
# PHASE 10 - STEP 6: FEATURE ENGINEERING TESTS
# ============================================================

from ml.features import feature_engineer


def test_feature_target_detection():
    df = pd.DataFrame({
        "age": [20, 30, 40],
        "species": ["A", "B", "A"]
    })

    result = feature_engineer.detect_target(df)

    assert result == "species"


def test_feature_target_detection_from_prompt():
    df = pd.DataFrame({
        "age": [20, 30, 40],
        "Sale Price": [100, 200, 300]
    })

    result = feature_engineer.detect_target(
        df,
        "Predict Sale Price using age"
    )

    assert result == "Sale Price"


def test_feature_target_detection_failure():
    df = pd.DataFrame({
        "age": [20, 30, 40],
        "height": [150, 160, 170]
    })

    with pytest.raises(ValueError):
        feature_engineer.detect_target(df)


def test_problem_type_classification():
    target = pd.Series([0, 1] * 10)

    result = feature_engineer.detect_problem_type(target)

    assert result == "classification"


def test_problem_type_regression():
    target = pd.Series(range(1, 31))

    result = feature_engineer.detect_problem_type(target)

    assert result == "regression"


def test_problem_type_empty_target():
    target = pd.Series([None, None, None])

    with pytest.raises(ValueError):
        feature_engineer.detect_problem_type(target)


def test_feature_type_detection():
    df = pd.DataFrame({
        "age": [20, 30, 40],
        "city": ["Madurai", "Chennai", "Salem"],
        "active": [True, False, True],
        "date": pd.to_datetime([
            "2026-01-01",
            "2026-02-01",
            "2026-03-01"
        ])
    })

    result = feature_engineer.detect_feature_types(df)

    assert "age" in result["numerical"]
    assert "city" in result["categorical"]
    assert "active" in result["categorical"]
    assert "date" in result["datetime"]


def test_identifier_detection():
    df = pd.DataFrame({
        "id": [1, 2, 3],
        "customer_id": [10, 20, 30],
        "serial_number": [100, 200, 300],
        "age": [20, 30, 40]
    })

    result = feature_engineer.detect_identifier_columns(df)

    assert "id" in result
    assert "customer_id" in result
    assert "serial_number" in result
    assert "age" not in result


def test_constant_feature_removal():
    df = pd.DataFrame({
        "age": [20, 30, 40, 50],
        "constant": [1, 1, 1, 1],
        "city": ["A", "B", "A", "B"]
    })

    cleaned, removed = feature_engineer.remove_constant_features(df)

    assert "constant" not in cleaned.columns
    assert "constant" in removed
    assert "age" in cleaned.columns


def test_datetime_feature_engineering():
    df = pd.DataFrame({
        "order_date": pd.to_datetime([
            "2026-01-10",
            "2026-02-15",
            "2026-03-20"
        ]),
        "sales": [100, 200, 300]
    })

    result, report = feature_engineer.engineer_datetime_features(df)

    assert "order_date" not in result.columns
    assert "order_date_year" in result.columns
    assert "order_date_month" in result.columns
    assert "order_date_day" in result.columns
    assert "order_date_dayofweek" in result.columns
    assert "order_date_month_sin" in result.columns
    assert "order_date_month_cos" in result.columns

    assert report["order_date"]["converted"] is True


def test_numerical_feature_engineering():
    df = pd.DataFrame({
        "age": [10, 20, 30, 40, 50],
        "income": [1, 2, 3, 4, 10000]
    })

    result, report = feature_engineer.engineer_numerical_features(df)

    assert "age" in result.columns
    assert "income" in result.columns
    assert "income_log1p" in result.columns
    assert report["income"]["log_transformation"] == "income_log1p"


def test_categorical_feature_analysis():
    df = pd.DataFrame({
        "city": ["Madurai", "Chennai", "Madurai", None],
        "department": ["A", "B", "C", "D"]
    })

    result = feature_engineer.analyze_categorical_features(df)

    assert result["city"]["unique_values"] == 2
    assert result["city"]["missing_values"] == 1
    assert result["city"]["high_cardinality"] is False


def test_high_cardinality_detection():
    df = pd.DataFrame({
        "category": [f"category_{i}" for i in range(150)]
    })

    result = feature_engineer.analyze_categorical_features(df)

    assert result["category"]["high_cardinality"] is True


def test_interaction_feature_generation():
    df = pd.DataFrame({
        "age": [10, 20, 30],
        "salary": [100, 200, 300],
        "experience": [1, 2, 3]
    })

    result, interactions = feature_engineer.generate_interactions(df)

    assert len(interactions) > 0
    assert "age_x_salary" in result.columns
    assert result["age_x_salary"].tolist() == [1000, 4000, 9000]


def test_leakage_candidate_detection():
    df = pd.DataFrame({
        "age": [20, 30, 40],
        "final_score": [80, 90, 95],
        "exam_result": [1, 0, 1],
        "target": [1, 0, 1]
    })

    result = feature_engineer.detect_leakage_candidates(
        df,
        "target"
    )

    assert "final_score" in result
    assert "exam_result" in result
    assert "target" not in result


def test_correlated_feature_removal():
    df = pd.DataFrame({
        "age": list(range(1, 21)),
        "age_duplicate": list(range(1, 21)),
        "salary": [x * 100 for x in range(1, 21)]
    })

    cleaned, removed = feature_engineer.remove_correlated_features(df)

    assert "age_duplicate" in removed
    assert "age_duplicate" not in cleaned.columns


def test_multicollinearity_detection():
    df = pd.DataFrame({
        "age": list(range(1, 21)),
        "age_copy": list(range(1, 21)),
        "salary": [x * 100 for x in range(1, 21)]
    })

    result = feature_engineer.detect_multicollinearity(df)

    assert len(result) > 0

    assert any(
        item["feature_1"] == "age"
        and item["feature_2"] == "age_copy"
        for item in result
    )


def test_prepare_features_for_selection():
    df = pd.DataFrame({
        "age": [20, 30, None, 40],
        "city": ["A", "B", None, "A"]
    })

    result = feature_engineer.prepare_for_selection(df)

    assert result.isna().sum().sum() == 0
    assert result.shape == df.shape
    assert result["age"].iloc[2] == 30


def test_feature_importance_ranking():
    np.random.seed(42)

    X = pd.DataFrame({
        "important_feature": np.tile([0, 1], 50),
        "noise": np.random.normal(size=100)
    })

    y = X["important_feature"].copy()

    result = feature_engineer.rank_feature_importance(
        X,
        y,
        "classification"
    )

    assert isinstance(result, dict)
    assert len(result) == 2
    assert "important_feature" in result


def test_feature_importance_small_dataset():
    X = pd.DataFrame({
        "age": [20, 30, 40]
    })

    y = pd.Series([0, 1, 0])

    result = feature_engineer.rank_feature_importance(
        X,
        y,
        "classification"
    )

    assert result == {}


def test_low_variance_feature_removal():
    df = pd.DataFrame({
        "age": [10, 20, 30, 40, 50],
        "constant": [1, 1, 1, 1, 1]
    })

    cleaned, removed = feature_engineer.remove_low_variance_features(df)

    assert "constant" in removed
    assert "constant" not in cleaned.columns
    assert "age" in cleaned.columns


def test_feature_selection():
    np.random.seed(42)

    X = pd.DataFrame({
        "important": np.tile([0, 1], 50),
        "noise": np.random.normal(size=100)
    })

    y = X["important"].copy()

    selected, removed, importance = feature_engineer.select_features(
        X,
        y,
        "classification",
        min_features=1
    )

    assert not selected.empty
    assert "important" in selected.columns
    assert isinstance(importance, dict)


def test_feature_selection_empty_dataset():
    X = pd.DataFrame()
    y = pd.Series(dtype=float)

    with pytest.raises(ValueError):
        feature_engineer.select_features(
            X,
            y,
            "regression"
        )


def test_complete_feature_engineering_workflow():
    np.random.seed(42)

    df = pd.DataFrame({
        "customer_id": range(1, 101),
        "age": np.random.randint(18, 60, 100),
        "income": np.random.randint(10000, 100000, 100),
        "city": np.random.choice(
            ["Madurai", "Chennai", "Salem"],
            100
        ),
        "order_date": pd.date_range(
            "2025-01-01",
            periods=100
        ),
        "constant": [1] * 100,
        "target": np.tile([0, 1], 50)
    })

    result = feature_engineer.engineer_features(
        df,
        target_name="target",
        generate_interactions=True,
        remove_correlated=True,
        select_important=True,
        min_features=1
    )

    X = result["X"]
    y = result["y"]
    report = result["report"]

    assert not X.empty
    assert len(y) == 100
    assert report["status"] == "success"

    assert "customer_id" in report["removed_identifier_columns"]
    assert "constant" in report["removed_constant_columns"]

    assert report["final_feature_count"] == X.shape[1]
    assert report["target_column"] == "target"

    assert set(feature_engineer.selected_features) == set(X.columns)


def test_feature_engineering_missing_target():
    df = pd.DataFrame({
        "age": [20, 30, 40],
        "salary": [1000, 2000, 3000]
    })

    with pytest.raises(ValueError):
        feature_engineer.engineer_features(
            df,
            "target"
        )


def test_feature_engineering_empty_dataset():
    with pytest.raises(ValueError):
        feature_engineer.engineer_features(
            pd.DataFrame(),
            "target"
        )
        # ============================================================
# PHASE 10 - STEP 7
# AUTOML AND MODEL EVALUATION TESTS
# ============================================================

import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.pipeline import Pipeline

from ml.automl import automl_engine
from ml.evaluation import model_evaluator


# ============================================================
# AUTOML TESTS
# ============================================================

def test_automl_detect_classification():
    y = pd.Series(["A", "B"] * 20)
    assert automl_engine.detect_problem_type(y) == "classification"


def test_automl_detect_regression():
    y = pd.Series(range(100))
    assert automl_engine.detect_problem_type(y) == "regression"


def test_automl_detect_empty_target():
    with pytest.raises(ValueError):
        automl_engine.detect_problem_type(pd.Series([], dtype=float))


def test_automl_classification_algorithms():
    algorithms = automl_engine.get_algorithms("classification", 100)

    assert len(algorithms) >= 5
    assert "Random Forest" in algorithms
    assert "Logistic Regression" in algorithms


def test_automl_regression_algorithms():
    algorithms = automl_engine.get_algorithms("regression", 100)

    assert len(algorithms) >= 5
    assert "Random Forest" in algorithms
    assert "Linear Regression" in algorithms


def test_automl_invalid_algorithm_type():
    with pytest.raises(ValueError):
        automl_engine.get_algorithms("invalid")


def test_automl_small_dataset_neighbors():
    algorithms = automl_engine.get_algorithms("classification", 2)

    knn = algorithms["K-Nearest Neighbors"]

    assert knn.n_neighbors == 1


def test_automl_dataset_split_classification():
    X = pd.DataFrame({
        "feature": range(40)
    })

    y = pd.Series(["A", "B"] * 20)

    X_train, X_test, y_train, y_test = (
        automl_engine.split_dataset(
            X, y, "classification"
        )
    )

    assert len(X_train) + len(X_test) == 40
    assert len(X_test) == 8
    assert len(y_train) == len(X_train)


def test_automl_dataset_split_regression():
    X = pd.DataFrame({
        "feature": range(50)
    })

    y = pd.Series(range(50))

    X_train, X_test, y_train, y_test = (
        automl_engine.split_dataset(
            X, y, "regression"
        )
    )

    assert len(X_train) == 40
    assert len(X_test) == 10


def test_automl_pipeline_mixed_features():
    X = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45],
        "city": ["A", "B", "A", "C", "B", "C"]
    })

    model = LogisticRegression()

    pipeline = automl_engine.build_pipeline(X, model)

    assert isinstance(pipeline, Pipeline)
    assert "preprocessing" in pipeline.named_steps
    assert "model" in pipeline.named_steps


def test_automl_pipeline_training():
    X = pd.DataFrame({
        "age": range(20),
        "score": range(20, 40)
    })

    y = pd.Series([0, 1] * 10)

    pipeline = automl_engine.build_pipeline(
        X,
        LogisticRegression()
    )

    pipeline.fit(X, y)

    predictions = pipeline.predict(X)

    assert len(predictions) == len(y)


def test_automl_pipeline_no_features():
    X = pd.DataFrame(index=range(5))

    with pytest.raises(ValueError):
        automl_engine.build_pipeline(
            X,
            LogisticRegression()
        )


def test_automl_classification_cross_validation():
    y = pd.Series(["A", "B"] * 10)

    cv, folds = automl_engine.get_cross_validation(
        "classification",
        y
    )

    assert cv is not None
    assert folds == 5


def test_automl_regression_cross_validation():
    y = pd.Series(range(20))

    cv, folds = automl_engine.get_cross_validation(
        "regression",
        y
    )

    assert cv is not None
    assert folds == 5


def test_automl_insufficient_class_cross_validation():
    y = pd.Series(["A", "A", "A", "B"])

    cv, folds = automl_engine.get_cross_validation(
        "classification",
        y
    )

    assert cv is None
    assert folds == 0


def test_automl_rank_models():
    results = [
        {
            "model_name": "Model A",
            "status": "success",
            "selection_score": 0.75
        },
        {
            "model_name": "Model B",
            "status": "success",
            "selection_score": 0.95
        },
        {
            "model_name": "Model C",
            "status": "failed",
            "selection_score": 0.99
        }
    ]

    ranked = automl_engine.rank_models(results)

    assert len(ranked) == 2
    assert ranked[0]["model_name"] == "Model B"


def test_automl_safe_filename():
    result = automl_engine.safe_filename(
        "My Dataset @ 2026.csv"
    )

    assert " " not in result
    assert "@" not in result
    assert result


def test_automl_prediction_without_model():
    original = automl_engine.best_model

    try:
        automl_engine.best_model = None

        with pytest.raises(RuntimeError):
            automl_engine.predict(
                pd.DataFrame({"x": [1, 2]})
            )

    finally:
        automl_engine.best_model = original


def test_automl_prediction_with_model():
    original = automl_engine.best_model

    try:
        model = LinearRegression()

        X = pd.DataFrame({
            "x": range(10)
        })

        y = pd.Series(range(10))

        model.fit(X, y)

        automl_engine.best_model = model

        predictions = automl_engine.predict(
            pd.DataFrame({"x": [10, 11]})
        )

        assert len(predictions) == 2

    finally:
        automl_engine.best_model = original


# ============================================================
# MODEL EVALUATION TESTS
# ============================================================

def test_evaluation_validate_valid_classification():
    X = pd.DataFrame({
        "feature": range(10)
    })

    y = pd.Series([0, 1] * 5)

    model = LogisticRegression()

    clean_X, clean_y = model_evaluator.validate_inputs(
        model, X, y, "classification"
    )

    assert len(clean_X) == 10
    assert len(clean_y) == 10


def test_evaluation_validate_empty_features():
    with pytest.raises(ValueError):
        model_evaluator.validate_inputs(
            LogisticRegression(),
            pd.DataFrame(),
            pd.Series(dtype=int),
            "classification"
        )


def test_evaluation_validate_missing_target():
    X = pd.DataFrame({"x": [1, 2, 3]})
    y = pd.Series([0, None, 1])

    with pytest.raises(ValueError):
        model_evaluator.validate_inputs(
            LogisticRegression(), X, y, "classification"
        )


def test_evaluation_validate_invalid_problem_type():
    with pytest.raises(ValueError):
        model_evaluator.validate_inputs(
            LogisticRegression(),
            pd.DataFrame({"x": [1, 2]}),
            pd.Series([0, 1]),
            "invalid"
        )


def test_evaluation_classification_metrics():
    y_true = [0, 1, 0, 1, 1, 0]
    predictions = [0, 1, 0, 0, 1, 0]

    metrics = model_evaluator.evaluate_classification(
        y_true,
        predictions
    )

    assert "accuracy" in metrics
    assert "precision_weighted" in metrics
    assert "recall_weighted" in metrics
    assert "f1_weighted" in metrics
    assert "confusion_matrix" in metrics

    assert metrics["accuracy"] == pytest.approx(5 / 6)


def test_evaluation_regression_metrics():
    actual = [10, 20, 30, 40]
    predicted = [12, 18, 32, 38]

    metrics = model_evaluator.evaluate_regression(
        actual,
        predicted
    )

    assert metrics["mae"] == pytest.approx(2.0)
    assert metrics["mse"] == pytest.approx(4.0)
    assert metrics["rmse"] == pytest.approx(2.0)
    assert "r2" in metrics


def test_evaluation_confusion_matrix():
    actual = [0, 1, 0, 1]
    predicted = [0, 1, 1, 1]

    result = model_evaluator.analyze_confusion_matrix(
        actual,
        predicted
    )

    assert result["total_predictions"] == 4
    assert result["correct_predictions"] == 3
    assert result["incorrect_predictions"] == 1
    assert len(result["matrix"]) == 2


def test_evaluation_classification_cross_validation():
    X = pd.DataFrame({
        "x": range(30)
    })

    y = pd.Series([0, 1] * 15)

    model = Pipeline([
        ("model", LogisticRegression())
    ])

    result = model_evaluator.cross_validate_model(
        model,
        X,
        y,
        "classification",
        folds=3
    )

    assert result["folds"] == 3
    assert "accuracy" in result["metrics"]
    assert "f1_weighted" in result["metrics"]


def test_evaluation_regression_cross_validation():
    X = pd.DataFrame({
        "x": np.arange(30)
    })

    y = pd.Series(np.arange(30) * 2.0)

    model = Pipeline([
        ("model", LinearRegression())
    ])

    result = model_evaluator.cross_validate_model(
        model,
        X,
        y,
        "regression",
        folds=3
    )

    assert result["folds"] == 3
    assert "mean_absolute_error" in result["metrics"]
    assert "mean_squared_error" in result["metrics"]


def test_evaluation_insufficient_cross_validation():
    X = pd.DataFrame({"x": [1, 2, 3, 4]})
    y = pd.Series([0, 0, 0, 1])

    with pytest.raises(ValueError):
        model_evaluator.cross_validate_model(
            LogisticRegression(),
            X,
            y,
            "classification",
            folds=5
        )


def test_evaluation_invalid_cross_validation_type():
    with pytest.raises(ValueError):
        model_evaluator.cross_validate_model(
            LinearRegression(),
            pd.DataFrame({"x": range(5)}),
            pd.Series(range(5)),
            "invalid"
        )


def test_evaluation_compare_classification_models():
    results = [
        {
            "model_name": "Model A",
            "status": "success",
            "metrics": {"f1_weighted": 0.80}
        },
        {
            "model_name": "Model B",
            "status": "success",
            "metrics": {"f1_weighted": 0.95}
        },
        {
            "model_name": "Model C",
            "status": "failed",
            "metrics": {"f1_weighted": 0.99}
        }
    ]

    ranked = model_evaluator.compare_models(
        results,
        "classification"
    )

    assert len(ranked) == 2
    assert ranked[0]["model_name"] == "Model B"
    assert ranked[0]["rank"] == 1


def test_evaluation_compare_regression_models():
    results = [
        {
            "model_name": "Model A",
            "status": "success",
            "metrics": {"r2": 0.70}
        },
        {
            "model_name": "Model B",
            "status": "success",
            "metrics": {"r2": 0.90}
        }
    ]

    ranked = model_evaluator.compare_models(
        results,
        "regression"
    )

    assert ranked[0]["model_name"] == "Model B"


def test_evaluation_select_best_model():
    results = [
        {
            "model_name": "Model A",
            "status": "success",
            "metrics": {"f1_weighted": 0.75}
        },
        {
            "model_name": "Model B",
            "status": "success",
            "metrics": {"f1_weighted": 0.95}
        }
    ]

    best = model_evaluator.select_best_model(
        results,
        "classification"
    )

    assert best["model_name"] == "Model B"
    assert best["selection_metric"] == "f1_weighted"


def test_evaluation_no_successful_model():
    with pytest.raises(ValueError):
        model_evaluator.select_best_model(
            [
                {
                    "model_name": "Model A",
                    "status": "failed"
                }
            ],
            "classification"
        )


def test_evaluation_invalid_comparison_type():
    with pytest.raises(ValueError):
        model_evaluator.compare_models([], "invalid")


def test_evaluation_feature_importance():
    X = pd.DataFrame({
        "important": np.arange(40),
        "noise": np.random.default_rng(42).normal(size=40)
    })

    y = pd.Series(
        (X["important"] > 20).astype(int)
    )

    model = Pipeline([
        ("model", LogisticRegression())
    ])

    model.fit(X, y)

    result = model_evaluator.get_feature_importance(
        model,
        X,
        y,
        "classification",
        top_n=2
    )

    assert len(result) <= 2
    assert all("feature" in item for item in result)
    assert all("importance" in item for item in result)


def test_evaluation_safe_filename():
    result = model_evaluator.safe_filename(
        "My Model @ 2026.csv"
    )

    assert " " not in result
    assert "@" not in result
    assert result

# ============================================================
# PHASE 10 - STEP 7
# COMPLETE AUTOML WORKFLOW TESTS
# ============================================================

def test_automl_complete_classification_training(
    tmp_path,
    monkeypatch
):
    import ml.automl as automl_module
    from pathlib import Path
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier

    model_dir = tmp_path / "models"
    model_dir.mkdir()

    monkeypatch.setattr(
        automl_module,
        "MODEL_DIR",
        model_dir
    )

    monkeypatch.setattr(
        automl_engine,
        "get_algorithms",
        lambda problem_type, training_rows=100: {
            "Logistic Regression": LogisticRegression(
                max_iter=1000
            ),
            "Decision Tree": DecisionTreeClassifier(
                random_state=42
            )
        }
    )

    X = pd.DataFrame({
        "feature_1": np.arange(60),
        "feature_2": np.arange(60) * 2
    })

    y = pd.Series([0, 1] * 30)

    result = automl_engine.train(
        X,
        y,
        problem_type="classification",
        dataset_name="classification_test",
        optimize=False,
        user_email="test_user@example.com"
    )

    assert result["status"] == "success"
    assert result["problem_type"] == "classification"
    assert result["successful_algorithms"] == 2

    assert result["best_model"] in [
        "Logistic Regression",
        "Decision Tree"
    ]

    assert (
        result["training_rows"]
        + result["testing_rows"]
        == 60
    )

    model_path = Path(result["best_model_path"])
    report_path = Path(result["report_path"])

    assert model_path.exists()
    assert report_path.exists()

    assert model_dir.resolve() in model_path.resolve().parents
    assert model_dir.resolve() in report_path.resolve().parents


def test_automl_complete_regression_training(
    tmp_path,
    monkeypatch
):
    import ml.automl as automl_module
    from pathlib import Path
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeRegressor

    model_dir = tmp_path / "models"
    model_dir.mkdir()

    monkeypatch.setattr(
        automl_module,
        "MODEL_DIR",
        model_dir
    )

    monkeypatch.setattr(
        automl_engine,
        "get_algorithms",
        lambda problem_type, training_rows=100: {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(
                random_state=42
            )
        }
    )

    X = pd.DataFrame({
        "feature_1": np.arange(60, dtype=float),
        "feature_2": np.arange(60, dtype=float) * 2
    })

    y = pd.Series(
        np.arange(60, dtype=float) * 3 + 5
    )

    result = automl_engine.train(
        X,
        y,
        problem_type="regression",
        dataset_name="regression_test",
        optimize=False,
        user_email="test_user@example.com"
    )

    assert result["status"] == "success"
    assert result["problem_type"] == "regression"
    assert result["successful_algorithms"] == 2

    assert result["best_model"] in [
        "Linear Regression",
        "Decision Tree"
    ]

    model_path = Path(result["best_model_path"])
    report_path = Path(result["report_path"])

    assert model_path.exists()
    assert report_path.exists()

    assert model_dir.resolve() in model_path.resolve().parents
    assert model_dir.resolve() in report_path.resolve().parents

def test_automl_complete_regression_training(tmp_path, monkeypatch):
    import ml.automl as automl_module
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeRegressor

    model_dir = tmp_path / "models"
    model_dir.mkdir()

    monkeypatch.setattr(automl_module, "MODEL_DIR", model_dir)

    monkeypatch.setattr(
        automl_engine,
        "get_algorithms",
        lambda problem_type, training_rows=100: {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(random_state=42)
        }
    )

    X = pd.DataFrame({
        "feature_1": np.arange(60, dtype=float),
        "feature_2": np.arange(60, dtype=float) * 2
    })

    y = pd.Series(
        np.arange(60, dtype=float) * 3 + 5
    )

    result = automl_engine.train(
        X,
        y,
        problem_type="regression",
        dataset_name="regression_test",
        optimize=False,
        user_email="test_user@example.com"
    )

    assert result["status"] == "success"
    assert result["problem_type"] == "regression"
    assert result["successful_algorithms"] == 2
    assert result["best_model"] in [
        "Linear Regression",
        "Decision Tree"
    ]


def test_automl_automatic_problem_detection(tmp_path, monkeypatch):
    import ml.automl as automl_module
    from sklearn.linear_model import LogisticRegression

    model_dir = tmp_path / "models"
    model_dir.mkdir()

    monkeypatch.setattr(automl_module, "MODEL_DIR", model_dir)

    monkeypatch.setattr(
        automl_engine,
        "get_algorithms",
        lambda problem_type, training_rows=100: {
            "Logistic Regression": LogisticRegression(max_iter=1000)
        }
    )

    X = pd.DataFrame({
        "feature": np.arange(40)
    })

    y = pd.Series(["A", "B"] * 20)

    result = automl_engine.train(
        X,
        y,
        dataset_name="automatic_detection",
        optimize=False,
        user_email="test_user@example.com"
    )

    assert result["status"] == "success"
    assert result["problem_type"] == "classification"


def test_automl_rejects_small_dataset():
    X = pd.DataFrame({
        "feature": range(5)
    })

    y = pd.Series(range(5))

    with pytest.raises(ValueError, match="At least 10 rows"):
        automl_engine.train(
            X,
            y,
            optimize=False,
            user_email="test_user@example.com"
        )


def test_automl_rejects_mismatched_rows():
    X = pd.DataFrame({
        "feature": range(20)
    })

    y = pd.Series(range(19))

    with pytest.raises(ValueError, match="lengths do not match"):
        automl_engine.train(
            X,
            y,
            optimize=False,
            user_email="test_user@example.com"
        )


def test_automl_rejects_all_constant_features():
    X = pd.DataFrame({
        "constant": [10] * 20
    })

    y = pd.Series([0, 1] * 10)

    with pytest.raises(ValueError, match="All features are constant"):
        automl_engine.train(
            X,
            y,
            problem_type="classification",
            optimize=False,
            user_email="test_user@example.com"
        )


def test_automl_load_saved_model(tmp_path, monkeypatch):
    import ml.automl as automl_module
    from sklearn.linear_model import LogisticRegression

    model_dir = tmp_path / "models"
    model_dir.mkdir()

    monkeypatch.setattr(automl_module, "MODEL_DIR", model_dir)

    monkeypatch.setattr(
        automl_engine,
        "get_algorithms",
        lambda problem_type, training_rows=100: {
            "Logistic Regression": LogisticRegression(max_iter=1000)
        }
    )

    X = pd.DataFrame({
        "feature": np.arange(40)
    })

    y = pd.Series([0, 1] * 20)

    user_email = "test_user@example.com"

    result = automl_engine.train(
        X,
        y,
        problem_type="classification",
        optimize=False,
        user_email=user_email
    )

    loaded_model = automl_engine.load_model(
        result["best_model_path"],
        user_email=user_email
    )

    assert hasattr(loaded_model, "predict")

    predictions = loaded_model.predict(X.iloc[:5])

    assert len(predictions) == 5


def test_automl_rejects_model_outside_storage(tmp_path):
    outside_model = tmp_path / "outside.joblib"

    with pytest.raises(
        (ValueError, PermissionError),
        match="inside|outside|Access denied"
    ):
        automl_engine.load_model(
            outside_model,
            user_email="test_user@example.com"
        )


def test_automl_missing_model_file():
    import ml.automl as automl_module

    user_email = "test_user@example.com"

    missing_model = (
        automl_module.MODEL_DIR
        / "users"
        / __import__("hashlib").sha256(
            user_email.strip().casefold().encode("utf-8")
        ).hexdigest()
        / "missing_model.joblib"
    )

    with pytest.raises((ValueError, FileNotFoundError)):
        automl_engine.load_model(
            missing_model,
            user_email=user_email
        )


def automl_module_path():
    import ml.automl as automl_module

    return automl_module.MODEL_DIR.parent
# ============================================================
# COMPLETE MODEL EVALUATION WORKFLOW
# ============================================================

def test_complete_classification_evaluation(tmp_path, monkeypatch):
    import ml.evaluation as evaluation_module
    from sklearn.linear_model import LogisticRegression

    report_dir = tmp_path / "reports"
    chart_dir = tmp_path / "charts"

    report_dir.mkdir()
    chart_dir.mkdir()

    monkeypatch.setattr(
        evaluation_module,
        "REPORT_DIR",
        report_dir
    )

    monkeypatch.setattr(
        evaluation_module,
        "CHART_DIR",
        chart_dir
    )

    X = pd.DataFrame({
        "feature": np.arange(40)
    })

    y = pd.Series([0, 1] * 20)

    model = LogisticRegression(max_iter=1000)
    model.fit(X.iloc[:30], y.iloc[:30])

    result = model_evaluator.evaluate(
        model,
        X.iloc[30:],
        y.iloc[30:],
        problem_type="classification",
        dataset_name="classification_evaluation",
        model_name="Logistic Regression",
        generate_charts=False,
        calculate_feature_importance=False
    )

    assert result["summary"]["status"] == "success"
    assert result["problem_type"] == "classification"
    assert "accuracy" in result["metrics"]
    assert "confusion_matrix_analysis" in result
    assert "report_path" in result
    assert Path(result["report_path"]).exists()


def test_complete_regression_evaluation(tmp_path, monkeypatch):
    import ml.evaluation as evaluation_module
    from sklearn.linear_model import LinearRegression

    report_dir = tmp_path / "reports"
    chart_dir = tmp_path / "charts"

    report_dir.mkdir()
    chart_dir.mkdir()

    monkeypatch.setattr(
        evaluation_module,
        "REPORT_DIR",
        report_dir
    )

    monkeypatch.setattr(
        evaluation_module,
        "CHART_DIR",
        chart_dir
    )

    X = pd.DataFrame({
        "feature": np.arange(40, dtype=float)
    })

    y = pd.Series(
        np.arange(40, dtype=float) * 2 + 5
    )

    model = LinearRegression()
    model.fit(X.iloc[:30], y.iloc[:30])

    result = model_evaluator.evaluate(
        model,
        X.iloc[30:],
        y.iloc[30:],
        problem_type="regression",
        dataset_name="regression_evaluation",
        model_name="Linear Regression",
        generate_charts=False,
        calculate_feature_importance=False
    )

    assert result["summary"]["status"] == "success"
    assert result["problem_type"] == "regression"
    assert "mae" in result["metrics"]
    assert "rmse" in result["metrics"]
    assert "report_path" in result
    assert Path(result["report_path"]).exists()


def test_evaluation_requires_training_data_for_cv(tmp_path, monkeypatch):
    import ml.evaluation as evaluation_module
    from sklearn.linear_model import LogisticRegression

    report_dir = tmp_path / "reports"
    chart_dir = tmp_path / "charts"

    report_dir.mkdir()
    chart_dir.mkdir()

    monkeypatch.setattr(
        evaluation_module,
        "REPORT_DIR",
        report_dir
    )

    monkeypatch.setattr(
        evaluation_module,
        "CHART_DIR",
        chart_dir
    )

    X = pd.DataFrame({
        "feature": np.arange(20)
    })

    y = pd.Series([0, 1] * 10)

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    with pytest.raises(ValueError, match="training_X and training_y are required"):
        model_evaluator.evaluate(
            model,
            X,
            y,
            problem_type="classification",
            run_cross_validation=True,
            generate_charts=False,
            calculate_feature_importance=False
        )
        # ============================================================
# PHASE 10 - STEP 7
# ADVANCED MODEL EVALUATION TESTS
# ============================================================

def test_roc_binary_classification(tmp_path, monkeypatch):
    import ml.evaluation as ev
    from sklearn.linear_model import LogisticRegression

    monkeypatch.setattr(ev, "CHART_DIR", tmp_path)

    X = pd.DataFrame({"feature": np.arange(40)})
    y = pd.Series([0, 1] * 20)

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    result = model_evaluator.generate_roc_analysis(
        model, X, y, "roc_binary"
    )

    assert result["status"] == "success"
    assert result["type"] == "binary"
    assert 0 <= result["auc"] <= 1
    assert Path(result["chart_path"]).exists()


def test_precision_recall_binary_classification(tmp_path, monkeypatch):
    import ml.evaluation as ev
    from sklearn.linear_model import LogisticRegression

    monkeypatch.setattr(ev, "CHART_DIR", tmp_path)

    X = pd.DataFrame({"feature": np.arange(40)})
    y = pd.Series([0, 1] * 20)

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    result = model_evaluator.generate_precision_recall_analysis(
        model, X, y, "pr_binary"
    )

    assert result["status"] == "success"
    assert result["type"] == "binary"
    assert 0 <= result["average_precision"] <= 1
    assert Path(result["chart_path"]).exists()


def test_roc_multiclass_classification(tmp_path, monkeypatch):
    import ml.evaluation as ev
    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression

    monkeypatch.setattr(ev, "CHART_DIR", tmp_path)

    iris = load_iris()

    X = pd.DataFrame(iris.data)
    y = pd.Series(iris.target)

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    result = model_evaluator.generate_roc_analysis(
        model, X, y, "roc_multiclass"
    )

    assert result["status"] == "success"
    assert result["type"] == "multiclass"
    assert len(result["class_auc"]) == 3
    assert 0 <= result["mean_auc"] <= 1
    assert Path(result["chart_path"]).exists()


def test_precision_recall_multiclass_classification(tmp_path, monkeypatch):
    import ml.evaluation as ev
    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression

    monkeypatch.setattr(ev, "CHART_DIR", tmp_path)

    iris = load_iris()

    X = pd.DataFrame(iris.data)
    y = pd.Series(iris.target)

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    result = model_evaluator.generate_precision_recall_analysis(
        model, X, y, "pr_multiclass"
    )

    assert result["status"] == "success"
    assert result["type"] == "multiclass"
    assert len(result["classes"]) == 3
    assert Path(result["chart_path"]).exists()


def test_roc_unavailable_without_probability_or_decision_scores():
    from sklearn.linear_model import LinearRegression

    X = pd.DataFrame({"feature": range(10)})
    y = pd.Series(range(10))

    model = LinearRegression()
    model.fit(X, y)

    result = model_evaluator.generate_roc_analysis(
        model, X, y
    )

    assert result["status"] == "unavailable"


def test_precision_recall_unavailable_without_predict_proba():
    from sklearn.svm import LinearSVC

    X = pd.DataFrame({"feature": np.arange(20)})
    y = pd.Series([0, 1] * 10)

    model = LinearSVC()
    model.fit(X, y)

    result = model_evaluator.generate_precision_recall_analysis(
        model, X, y
    )

    assert result["status"] == "unavailable"


def test_classification_cross_validation():
    from sklearn.linear_model import LogisticRegression

    X = pd.DataFrame({"feature": np.arange(40)})
    y = pd.Series([0, 1] * 20)

    model = LogisticRegression(max_iter=1000)

    result = model_evaluator.cross_validate_model(
        model,
        X,
        y,
        "classification",
        folds=5
    )

    assert result["folds"] == 5
    assert "accuracy" in result["metrics"]
    assert "precision_weighted" in result["metrics"]
    assert "recall_weighted" in result["metrics"]
    assert "f1_weighted" in result["metrics"]

    for metric in result["metrics"].values():
        assert len(metric["individual_scores"]) == 5


def test_regression_cross_validation():
    from sklearn.linear_model import LinearRegression

    X = pd.DataFrame({"feature": np.arange(40, dtype=float)})
    y = pd.Series(np.arange(40, dtype=float) * 3 + 5)

    model = LinearRegression()

    result = model_evaluator.cross_validate_model(
        model,
        X,
        y,
        "regression",
        folds=5
    )

    assert result["folds"] == 5
    assert "mean_absolute_error" in result["metrics"]
    assert "mean_squared_error" in result["metrics"]
    assert "root_mean_squared_error" in result["metrics"]
    assert "r2" in result["metrics"]


def test_cross_validation_rejects_insufficient_class_samples():
    from sklearn.linear_model import LogisticRegression

    X = pd.DataFrame({"feature": range(10)})
    y = pd.Series([0] * 9 + [1])

    model = LogisticRegression()

    with pytest.raises(ValueError, match="at least two samples"):
        model_evaluator.cross_validate_model(
            model, X, y, "classification"
        )


def test_cross_validation_rejects_invalid_problem_type():
    from sklearn.linear_model import LinearRegression

    X = pd.DataFrame({"feature": range(10)})
    y = pd.Series(range(10))

    with pytest.raises(ValueError, match="Unsupported problem type"):
        model_evaluator.cross_validate_model(
            LinearRegression(),
            X,
            y,
            "clustering"
        )


def test_classification_model_comparison_and_ranking():
    results = [
        {
            "status": "success",
            "model_name": "Model A",
            "metrics": {"f1_weighted": 0.80}
        },
        {
            "status": "success",
            "model_name": "Model B",
            "metrics": {"f1_weighted": 0.95}
        },
        {
            "status": "failed",
            "model_name": "Model C",
            "metrics": {}
        }
    ]

    ranked = model_evaluator.compare_models(
        results,
        "classification"
    )

    assert len(ranked) == 2
    assert ranked[0]["model_name"] == "Model B"
    assert ranked[0]["rank"] == 1
    assert ranked[1]["rank"] == 2


def test_regression_best_model_selection():
    results = [
        {
            "status": "success",
            "model_name": "Linear Regression",
            "metrics": {"r2": 0.75}
        },
        {
            "status": "success",
            "model_name": "Random Forest",
            "metrics": {"r2": 0.93}
        }
    ]

    result = model_evaluator.select_best_model(
        results,
        "regression"
    )

    assert result["model_name"] == "Random Forest"
    assert result["selection_score"] == 0.93
    assert result["selection_metric"] == "r2"


def test_best_model_selection_rejects_no_successful_models():
    results = [
        {
            "status": "failed",
            "model_name": "Failed Model",
            "metrics": {}
        }
    ]

    with pytest.raises(
        ValueError,
        match="No successful models"
    ):
        model_evaluator.select_best_model(
            results,
            "classification"
        )
        # ============================================================
# PHASE 10 - STEP 7
# FINAL FEATURE IMPORTANCE AND REPORT TESTS
# ============================================================

def test_classification_feature_importance():
    from sklearn.ensemble import RandomForestClassifier

    X = pd.DataFrame({
        "important_feature": np.arange(60),
        "second_feature": np.random.default_rng(42).normal(size=60),
        "third_feature": np.random.default_rng(43).normal(size=60)
    })

    y = pd.Series([0, 1] * 30)

    model = RandomForestClassifier(
        n_estimators=30,
        random_state=42
    )
    model.fit(X, y)

    result = model_evaluator.get_feature_importance(
        model, X, y, "classification", top_n=2
    )

    assert len(result) == 2
    assert all("feature" in item for item in result)
    assert all("importance" in item for item in result)
    assert all("standard_deviation" in item for item in result)


def test_regression_feature_importance():
    from sklearn.ensemble import RandomForestRegressor

    X = pd.DataFrame({
        "important_feature": np.arange(60, dtype=float),
        "second_feature": np.random.default_rng(42).normal(size=60)
    })

    y = pd.Series(
        X["important_feature"] * 4 + 10
    )

    model = RandomForestRegressor(
        n_estimators=30,
        random_state=42
    )
    model.fit(X, y)

    result = model_evaluator.get_feature_importance(
        model, X, y, "regression"
    )

    assert len(result) == 2
    assert result[0]["importance"] >= result[1]["importance"]


def test_feature_importance_top_n_limit():
    from sklearn.ensemble import RandomForestClassifier

    X = pd.DataFrame({
        "a": np.arange(40),
        "b": np.arange(40) ** 2,
        "c": np.random.default_rng(42).normal(size=40),
        "d": np.random.default_rng(43).normal(size=40)
    })

    y = pd.Series([0, 1] * 20)

    model = RandomForestClassifier(
        n_estimators=20,
        random_state=42
    )
    model.fit(X, y)

    result = model_evaluator.get_feature_importance(
        model, X, y, "classification", top_n=1
    )

    assert len(result) == 1


def test_feature_importance_results_are_stored():
    from sklearn.linear_model import LogisticRegression

    X = pd.DataFrame({
        "feature": np.arange(40)
    })

    y = pd.Series([0, 1] * 20)

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    model_evaluator.results = {}

    result = model_evaluator.get_feature_importance(
        model, X, y, "classification"
    )

    assert model_evaluator.results["feature_importance"] == result


def test_evaluation_report_json_integrity(tmp_path, monkeypatch):
    import json
    import ml.evaluation as ev

    report_dir = tmp_path / "reports"
    report_dir.mkdir()

    monkeypatch.setattr(ev, "REPORT_DIR", report_dir)

    model_evaluator.evaluation_id = "test123456"
    model_evaluator.results = {
        "metrics": {
            "accuracy": 0.95,
            "precision": 0.94
        },
        "problem_type": "classification"
    }

    path = model_evaluator.save_report(
        "test_dataset",
        "test_model"
    )

    report_file = Path(path)

    assert report_file.exists()

    with open(report_file, encoding="utf-8") as file:
        report = json.load(file)

    assert report["problem_type"] == "classification"
    assert report["metrics"]["accuracy"] == 0.95


def test_evaluation_report_uses_safe_filename(tmp_path, monkeypatch):
    import ml.evaluation as ev

    report_dir = tmp_path / "reports"
    report_dir.mkdir()

    monkeypatch.setattr(ev, "REPORT_DIR", report_dir)

    model_evaluator.evaluation_id = "safe123456"
    model_evaluator.results = {"status": "success"}

    path = model_evaluator.save_report(
        "../../unsafe dataset",
        "../../unsafe model"
    )

    assert Path(path).parent == report_dir
    assert Path(path).exists()


def test_evaluation_with_cross_validation_enabled(tmp_path, monkeypatch):
    import ml.evaluation as ev
    from sklearn.linear_model import LogisticRegression

    report_dir = tmp_path / "reports"
    chart_dir = tmp_path / "charts"

    report_dir.mkdir()
    chart_dir.mkdir()

    monkeypatch.setattr(ev, "REPORT_DIR", report_dir)
    monkeypatch.setattr(ev, "CHART_DIR", chart_dir)

    X = pd.DataFrame({
        "feature": np.arange(60)
    })
    y = pd.Series([0, 1] * 30)

    model = LogisticRegression(max_iter=1000)
    model.fit(X.iloc[:40], y.iloc[:40])

    result = model_evaluator.evaluate(
        model,
        X.iloc[40:],
        y.iloc[40:],
        "classification",
        training_X=X.iloc[:40],
        training_y=y.iloc[:40],
        run_cross_validation=True,
        generate_charts=False,
        calculate_feature_importance=False
    )

    assert "cross_validation" in result
    assert result["cross_validation"]["folds"] >= 2
    assert result["summary"]["status"] == "success"


def test_evaluation_with_feature_importance_enabled(tmp_path, monkeypatch):
    import ml.evaluation as ev
    from sklearn.ensemble import RandomForestClassifier

    report_dir = tmp_path / "reports"
    chart_dir = tmp_path / "charts"

    report_dir.mkdir()
    chart_dir.mkdir()

    monkeypatch.setattr(ev, "REPORT_DIR", report_dir)
    monkeypatch.setattr(ev, "CHART_DIR", chart_dir)

    X = pd.DataFrame({
        "feature_1": np.arange(40),
        "feature_2": np.arange(40) ** 2
    })
    y = pd.Series([0, 1] * 20)

    model = RandomForestClassifier(
        n_estimators=20,
        random_state=42
    )
    model.fit(X.iloc[:30], y.iloc[:30])

    result = model_evaluator.evaluate(
        model,
        X.iloc[30:],
        y.iloc[30:],
        "classification",
        generate_charts=False,
        calculate_feature_importance=True
    )

    assert "feature_importance" in result
    assert isinstance(result["feature_importance"], list)
    assert len(result["feature_importance"]) > 0


def test_evaluation_report_contains_metadata(tmp_path, monkeypatch):
    import json
    import ml.evaluation as ev
    from sklearn.linear_model import LinearRegression

    report_dir = tmp_path / "reports"
    chart_dir = tmp_path / "charts"

    report_dir.mkdir()
    chart_dir.mkdir()

    monkeypatch.setattr(ev, "REPORT_DIR", report_dir)
    monkeypatch.setattr(ev, "CHART_DIR", chart_dir)

    X = pd.DataFrame({
        "feature": np.arange(30, dtype=float)
    })
    y = pd.Series(
        np.arange(30, dtype=float) * 2 + 5
    )

    model = LinearRegression()
    model.fit(X.iloc[:20], y.iloc[:20])

    result = model_evaluator.evaluate(
        model,
        X.iloc[20:],
        y.iloc[20:],
        "regression",
        dataset_name="metadata_dataset",
        model_name="Linear Regression",
        generate_charts=False,
        calculate_feature_importance=False
    )

    with open(result["report_path"], encoding="utf-8") as file:
        report = json.load(file)

    assert report["problem_type"] == "regression"
    assert report["dataset_name"] == "metadata_dataset"
    assert report["model_name"] == "Linear Regression"
    assert "evaluation_id" in report
    assert "evaluated_at" in report
    assert "metrics" in report
    assert "summary" in report


def test_evaluation_invalid_problem_type():
    from sklearn.linear_model import LinearRegression

    X = pd.DataFrame({
        "feature": np.arange(20, dtype=float)
    })
    y = pd.Series(
        np.arange(20, dtype=float)
    )

    model = LinearRegression()
    model.fit(X, y)

    with pytest.raises(ValueError):
        model_evaluator.evaluate(
            model,
            X,
            y,
            "invalid_problem",
            generate_charts=False,
            calculate_feature_importance=False
        )
        # ============================================================
# PHASE 10 - STEP 8: PREDICTION SYSTEM TESTING
# ============================================================

import json
import numpy as np
import pandas as pd
import pytest
import joblib

from sklearn.linear_model import LogisticRegression, LinearRegression

import ml.prediction as prediction_module
from ml.prediction import PredictionEngine


def create_prediction_test_environment(tmp_path, monkeypatch):

    import hashlib

    user_email = "test_user@example.com"

    user_hash = hashlib.sha256(
        user_email.strip().casefold().encode("utf-8")
    ).hexdigest()

    model_dir = (
        tmp_path / "models" / "users" / user_hash
    )

    prediction_dir = (
        tmp_path / "predictions"
    )

    model_dir.mkdir(parents=True)
    prediction_dir.mkdir(parents=True)

    monkeypatch.setattr(
        prediction_module,
        "MODEL_DIR",
        tmp_path / "models"
    )

    monkeypatch.setattr(
        prediction_module,
        "PREDICTION_DIR",
        prediction_dir
    )

    engine = PredictionEngine()

    # Classification model
    X_class = pd.DataFrame({
        "age": [20, 22, 25, 30, 35, 40, 45, 50],
        "salary": [
            20000, 22000, 25000, 30000,
            35000, 40000, 45000, 50000
        ]
    })

    y_class = [0, 0, 0, 0, 1, 1, 1, 1]

    classification_model = LogisticRegression()
    classification_model.fit(X_class, y_class)

    classification_path = (
        model_dir / "classification_model.joblib"
    )

    joblib.dump(
        classification_model,
        classification_path
    )

    # Regression model
    X_reg = pd.DataFrame({
        "area": [500, 600, 700, 800, 900, 1000],
        "bedrooms": [1, 1, 2, 2, 3, 3]
    })

    y_reg = [
        100000, 120000, 150000,
        170000, 200000, 220000
    ]

    regression_model = LinearRegression()
    regression_model.fit(X_reg, y_reg)

    regression_path = (
        model_dir / "regression_model.joblib"
    )

    joblib.dump(
        regression_model,
        regression_path
    )

    return {
        "engine": engine,
        "user_email": user_email,
        "model_dir": model_dir,
        "prediction_dir": prediction_dir,
        "classification_path": classification_path,
        "regression_path": regression_path,
        "classification_model": classification_model,
        "regression_model": regression_model
    }

def test_prediction_prepare_input_dictionary():

    engine = PredictionEngine()

    result = engine.prepare_input({
        "age": 25,
        "salary": 30000
    })

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 1
    assert list(result.columns) == ["age", "salary"]


def test_prediction_prepare_input_dataframe():

    engine = PredictionEngine()

    dataframe = pd.DataFrame({
        "age": [20, 25],
        "salary": [20000, 30000]
    })

    result = engine.prepare_input(dataframe)

    assert len(result) == 2
    assert result.equals(dataframe)


def test_prediction_prepare_batch_input():

    engine = PredictionEngine()

    result = engine.prepare_batch_input([
        {"age": 20, "salary": 20000},
        {"age": 30, "salary": 30000}
    ])

    assert len(result) == 2


def test_prediction_rejects_empty_input():

    engine = PredictionEngine()

    with pytest.raises(ValueError):
        engine.prepare_input([])


def test_prediction_rejects_invalid_input():

    engine = PredictionEngine()

    with pytest.raises(ValueError):
        engine.prepare_input("invalid input")


def test_prediction_rejects_non_dictionary_list():

    engine = PredictionEngine()

    with pytest.raises(ValueError):
        engine.prepare_input([1, 2, 3])


def test_prediction_rejects_empty_rows():

    engine = PredictionEngine()

    with pytest.raises(ValueError):
        engine.prepare_input([
            {"age": None, "salary": None}
        ])


def test_prediction_rejects_duplicate_columns():

    engine = PredictionEngine()

    dataframe = pd.DataFrame(
        [[20, 30000]],
        columns=["age", "age"]
    )

    with pytest.raises(ValueError):
        engine.prepare_input(dataframe)


def test_prediction_input_maximum_rows():

    engine = PredictionEngine()
    engine.max_input_rows = 2

    dataframe = pd.DataFrame({
        "age": [20, 25, 30]
    })

    with pytest.raises(ValueError):
        engine.prepare_input(dataframe)


def test_prediction_input_validation():

    engine = PredictionEngine()

    model = LogisticRegression()

    X = pd.DataFrame({
        "age": [20, 25, 30, 35],
        "salary": [20000, 25000, 30000, 35000]
    })

    model.fit(X, [0, 0, 1, 1])

    dataframe = pd.DataFrame({
        "age": [25],
        "salary": [30000]
    })

    result = engine.validate_input(model, dataframe)

    assert list(result.columns) == ["age", "salary"]
    assert len(result) == 1


def test_prediction_missing_features():

    engine = PredictionEngine()

    model = LogisticRegression()

    X = pd.DataFrame({
        "age": [20, 25, 30, 35],
        "salary": [20000, 25000, 30000, 35000]
    })

    model.fit(X, [0, 0, 1, 1])

    invalid_input = pd.DataFrame({
        "age": [25]
    })

    with pytest.raises(
        ValueError,
        match="Missing required features"
    ):
        engine.validate_input(model, invalid_input)


def test_prediction_ignores_extra_features():

    engine = PredictionEngine()

    model = LogisticRegression()

    X = pd.DataFrame({
        "age": [20, 25, 30, 35],
        "salary": [20000, 25000, 30000, 35000]
    })

    model.fit(X, [0, 0, 1, 1])

    dataframe = pd.DataFrame({
        "age": [25],
        "salary": [25000],
        "extra": [100]
    })

    result = engine.validate_input(model, dataframe)

    assert list(result.columns) == ["age", "salary"]
    assert "extra" not in result.columns


def test_prediction_rejects_infinite_values():

    engine = PredictionEngine()

    model = LogisticRegression()

    X = pd.DataFrame({
        "age": [20, 25, 30, 35],
        "salary": [20000, 25000, 30000, 35000]
    })

    model.fit(X, [0, 0, 1, 1])

    dataframe = pd.DataFrame({
        "age": [np.inf],
        "salary": [25000]
    })

    with pytest.raises(ValueError, match="infinite"):
        engine.validate_input(model, dataframe)


# ========================================================
# MODEL PATH VALIDATION
# ========================================================

def test_prediction_model_path_validation(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    engine = environment["engine"]

    result = engine.validate_model_path(
        environment["classification_path"],
        user_email=environment["user_email"]
    )

    assert result == environment["classification_path"].resolve()


def test_prediction_rejects_external_model_path(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    engine = environment["engine"]

    external_path = tmp_path / "external.joblib"
    external_path.touch()

    with pytest.raises(
        PermissionError,
        match="Access denied"
    ):

        engine.validate_model_path(
            external_path,
            user_email=environment["user_email"]
        )


def test_prediction_rejects_unsupported_model_format(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    engine = environment["engine"]

    invalid_path = (
        environment["model_dir"] / "model.txt"
    )

    invalid_path.touch()

    with pytest.raises(ValueError, match="Unsupported"):

        engine.validate_model_path(
            invalid_path,
            user_email=environment["user_email"]
        )


# ========================================================
# MODEL LOADING
# ========================================================

def test_prediction_load_saved_model(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    model = environment["engine"].load_model(
        environment["classification_path"],
        user_email=environment["user_email"]
    )

    assert hasattr(model, "predict")
    assert hasattr(model, "feature_names_in_")


# ========================================================
# SINGLE CLASSIFICATION PREDICTION
# ========================================================

def test_prediction_single_classification(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    result = environment["engine"].predict_single(
        environment["classification_path"],
        {
            "age": 25,
            "salary": 30000
        },
        user_email=environment["user_email"]
    )

    assert result["status"] == "success"
    assert result["problem_type"] == "classification"
    assert result["total_predictions"] == 1
    assert len(result["results"]) == 1
    assert result["history_saved"] is True

    prediction = result["results"][0]

    assert "prediction" in prediction
    assert "confidence" in prediction
    assert "probability_0" in prediction
    assert "probability_1" in prediction


# ========================================================
# SINGLE REGRESSION PREDICTION
# ========================================================

def test_prediction_single_regression(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    result = environment["engine"].predict_single(
        environment["regression_path"],
        {
            "area": 750,
            "bedrooms": 2
        },
        user_email=environment["user_email"]
    )

    assert result["status"] == "success"
    assert result["problem_type"] == "regression"
    assert result["total_predictions"] == 1

    prediction = result["results"][0]

    assert isinstance(prediction["prediction"], float)
    assert prediction["confidence"] is None


# ========================================================
# BATCH CLASSIFICATION PREDICTION
# ========================================================

def test_prediction_batch_classification(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    result = environment["engine"].predict_batch(
        environment["classification_path"],
        [
            {"age": 25, "salary": 30000},
            {"age": 45, "salary": 45000},
            {"age": 35, "salary": 35000}
        ],
        user_email=environment["user_email"]
    )

    assert result["status"] == "success"
    assert result["prediction_type"] == "batch"
    assert result["problem_type"] == "classification"
    assert result["total_predictions"] == 3


# ========================================================
# BATCH REGRESSION PREDICTION
# ========================================================

def test_prediction_batch_regression(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    result = environment["engine"].predict_batch(
        environment["regression_path"],
        [
            {"area": 600, "bedrooms": 1},
            {"area": 800, "bedrooms": 2},
            {"area": 1000, "bedrooms": 3}
        ],
        user_email=environment["user_email"]
    )

    assert result["status"] == "success"
    assert result["problem_type"] == "regression"
    assert result["total_predictions"] == 3


# ========================================================
# PREDICTION VALIDATION
# ========================================================

def test_prediction_single_rejects_multiple_rows(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    with pytest.raises(ValueError, match="exactly one"):

        environment["engine"].predict_single(
            environment["classification_path"],
            [
                {"age": 25, "salary": 30000},
                {"age": 35, "salary": 35000}
            ],
            user_email=environment["user_email"]
        )


def test_prediction_invalid_prediction_type(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    with pytest.raises(ValueError, match="Prediction type"):

        environment["engine"].generate_predictions(
            environment["classification_path"],
            {"age": 25, "salary": 30000},
            prediction_type="invalid",
            user_email=environment["user_email"]
        )


# ========================================================
# PREDICTION HISTORY
# ========================================================

def test_prediction_history_saved(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    engine = environment["engine"]
    email = environment["user_email"]

    result = engine.predict_single(
        environment["classification_path"],
        {"age": 25, "salary": 30000},
        user_email=email
    )

    history = engine.get_history(
        user_email=email
    )

    assert len(history) == 1
    assert history[0]["prediction_id"] == result["prediction_id"]


def test_prediction_history_summary(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    engine = environment["engine"]
    email = environment["user_email"]

    engine.predict_single(
        environment["classification_path"],
        {"age": 25, "salary": 30000},
        user_email=email
    )

    engine.predict_batch(
        environment["classification_path"],
        [
            {"age": 25, "salary": 30000},
            {"age": 35, "salary": 35000}
        ],
        user_email=email
    )

    summary = engine.get_history_summary(
        user_email=email
    )

    assert summary["total_prediction_runs"] == 2
    assert summary["total_predictions"] == 3
    assert summary["single_predictions"] == 1
    assert summary["batch_predictions"] == 1


def test_prediction_history_retrieval(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    engine = environment["engine"]
    email = environment["user_email"]

    result = engine.predict_single(
        environment["classification_path"],
        {"age": 25, "salary": 30000},
        user_email=email
    )

    record = engine.get_prediction_by_id(
        result["prediction_id"],
        user_email=email
    )

    assert record is not None
    assert record["prediction_id"] == result["prediction_id"]


def test_prediction_history_missing_id(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    record = environment["engine"].get_prediction_by_id(
        "unknown-prediction-id",
        user_email=environment["user_email"]
    )

    assert record is None


# ========================================================
# CSV EXPORT
# ========================================================

def test_prediction_csv_export(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    result = environment["engine"].predict_single(
        environment["classification_path"],
        {"age": 25, "salary": 30000},
        user_email=environment["user_email"]
    )

    export_path = result["download_file"]

    assert export_path.endswith(".csv")
    assert __import__("pathlib").Path(export_path).exists()

    exported = pd.read_csv(export_path)

    assert len(exported) == 1
    assert "prediction" in exported.columns


# ========================================================
# JSON EXPORT
# ========================================================

def test_prediction_json_export(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    result = environment["engine"].generate_predictions(
        environment["classification_path"],
        {"age": 25, "salary": 30000},
        prediction_type="single",
        export_format="json",
        user_email=environment["user_email"]
    )

    export_path = result["download_file"]

    assert export_path.endswith(".json")

    with open(export_path, "r", encoding="utf-8") as file:
        exported = json.load(file)

    assert isinstance(exported, list)
    assert len(exported) == 1
    assert "prediction" in exported[0]


# ========================================================
# EXPORT VALIDATION
# ========================================================

def test_prediction_rejects_invalid_export_format(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    with pytest.raises(ValueError, match="Export format"):

        environment["engine"].export_predictions(
            [{"prediction": 1}],
            "12345678-1234-5678-1234-567812345678",
            "xml",
            user_email=environment["user_email"]
        )


def test_prediction_rejects_empty_export(
    tmp_path,
    monkeypatch
):

    environment = create_prediction_test_environment(
        tmp_path,
        monkeypatch
    )

    with pytest.raises(ValueError, match="empty"):

        environment["engine"].export_predictions(
            [],
            "12345678-1234-5678-1234-567812345678",
            "csv",
            user_email=environment["user_email"]
        )


# ========================================================
# CONFIDENCE CALCULATION
# ========================================================

def test_prediction_confidence_calculation():

    engine = PredictionEngine()

    model = LogisticRegression()

    X = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45],
        "salary": [
            20000, 25000, 30000,
            35000, 40000, 45000
        ]
    })

    model.fit(X, [0, 0, 0, 1, 1, 1])

    result = pd.DataFrame({
        "prediction": model.predict(X)
    })

    output = engine.calculate_confidence(
        model,
        X,
        result
    )

    assert "confidence" in output.columns
    assert "probability_0" in output.columns
    assert "probability_1" in output.columns
    assert output["confidence"].notna().all()

    assert (
        (output["confidence"] >= 0) &
        (output["confidence"] <= 1)
    ).all()


def test_prediction_confidence_without_probability_model():

    engine = PredictionEngine()

    class SimpleModel:

        def predict(self, dataframe):
            return np.array([1] * len(dataframe))

    model = SimpleModel()

    dataframe = pd.DataFrame({
        "age": [20, 25]
    })

    result = pd.DataFrame({
        "prediction": [1, 1]
    })

    output = engine.calculate_confidence(
        model,
        dataframe,
        result
    )

    assert "confidence" in output.columns
    assert output["confidence"].isna().all()


# ========================================================
# INPUT PREPROCESSING
# ========================================================

def test_prediction_preprocess_input():

    engine = PredictionEngine()

    model = LogisticRegression()

    X = pd.DataFrame({
        "age": [20, 25, 30, 35],
        "salary": [20000, 25000, 30000, 35000]
    })

    model.fit(X, [0, 0, 1, 1])

    dataframe = pd.DataFrame({
        "age": [25],
        "salary": [25000],
        "extra": [100]
    })

    result = engine.preprocess_input(
        model,
        dataframe
    )

    assert list(result.columns) == ["age", "salary"]
    assert "extra" not in result.columns
    # ============================================================
# PHASE 10 - STEP 9: REPORTING AND DOWNLOAD TESTING
# ============================================================

import json
import pandas as pd
import pytest

import reporting.reports as reports_module
from reporting.reports import (
    PDFReportGenerator,
    report_generator
)


def create_report_test_environment(tmp_path, monkeypatch):

    report_dir = tmp_path / "reports"
    chart_dir = tmp_path / "charts"
    prediction_dir = tmp_path / "predictions"

    report_dir.mkdir()
    chart_dir.mkdir()
    prediction_dir.mkdir()

    monkeypatch.setattr(
        reports_module,
        "REPORT_DIR",
        report_dir
    )

    monkeypatch.setattr(
        reports_module,
        "CHART_DIR",
        chart_dir
    )

    monkeypatch.setattr(
        reports_module,
        "PREDICTION_DIR",
        prediction_dir
    )

    generator = PDFReportGenerator()

    generator.output_dir = report_dir
    generator.chart_dir = chart_dir

    return {
        "generator": generator,
        "report_dir": report_dir,
        "chart_dir": chart_dir,
        "prediction_dir": prediction_dir
    }


def create_report_test_dataframe():

    return pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45],
        "salary": [20000, 25000, 30000, 35000, 40000, 45000],
        "department": [
            "IT", "HR", "IT", "Sales", "HR", "Sales"
        ],
        "performance": [60, 65, 70, 75, 80, 85]
    })


def test_report_dataframe_validation():

    generator = PDFReportGenerator()

    dataframe = create_report_test_dataframe()

    result = generator.validate_dataframe(dataframe)

    assert isinstance(result, pd.DataFrame)
    assert result.equals(dataframe)


def test_report_rejects_non_dataframe():

    generator = PDFReportGenerator()

    with pytest.raises(ValueError, match="pandas DataFrame"):
        generator.validate_dataframe([1, 2, 3])


def test_report_rejects_empty_dataframe():

    generator = PDFReportGenerator()

    with pytest.raises(ValueError, match="empty"):
        generator.validate_dataframe(pd.DataFrame())


def test_report_rejects_duplicate_columns():

    generator = PDFReportGenerator()

    dataframe = pd.DataFrame(
        [[1, 2], [3, 4]],
        columns=["age", "age"]
    )

    with pytest.raises(ValueError, match="duplicate"):
        generator.validate_dataframe(dataframe)


def test_report_safe_filename():

    generator = PDFReportGenerator()

    result = generator.safe_filename(
        "Student Performance Dataset!"
    )

    assert result == "Student_Performance_Dataset"


def test_report_safe_filename_empty_value():

    generator = PDFReportGenerator()

    assert generator.safe_filename("!!!") == "report"


def test_report_generate_pdf(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    generator = environment["generator"]

    result = generator.generate_report({
        "project_name": "Testing Project",
        "prompt": "Analyze student performance",
        "dataset": {
            "rows": 100,
            "columns": 5
        }
    })

    assert result["status"] == "success"
    assert result["filename"].endswith(".pdf")
    assert result["file_size_bytes"] > 0

    assert (
        environment["report_dir"] /
        result["filename"]
    ).exists()


def test_report_pdf_custom_filename(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    result = environment["generator"].generate_report(
        {"project_name": "Test"},
        filename="custom_report"
    )

    assert result["filename"] == "custom_report.pdf"
    assert (environment["report_dir"] / "custom_report.pdf").exists()


def test_report_pdf_rejects_invalid_data():

    generator = PDFReportGenerator()

    with pytest.raises(ValueError, match="dictionary"):
        generator.generate_report("invalid report")


def test_report_pdf_rejects_invalid_filename(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    with pytest.raises(ValueError, match="filename"):
        environment["generator"].generate_report(
            {},
            filename="invalid name.pdf"
        )


def test_report_json_export(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    generator = environment["generator"]

    result = generator.export_json(
        {
            "project": "Testing",
            "accuracy": 0.95
        },
        "test_report.json"
    )

    assert result["status"] == "success"
    assert result["filename"] == "test_report.json"

    with open(
        result["file_path"],
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    assert data["project"] == "Testing"
    assert data["accuracy"] == 0.95


def test_report_json_export_handles_non_finite_values(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    result = environment["generator"].export_json(
        {
            "accuracy": float("nan"),
            "score": float("inf")
        },
        "safe_report.json"
    )

    with open(
        result["file_path"],
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    assert result["status"] == "success"
    assert data["accuracy"] is None
    assert data["score"] is None


def test_report_json_invalid_filename(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    with pytest.raises(ValueError, match="filename"):
        environment["generator"].export_json(
            {"test": True},
            "invalid name.json"
        )


def test_report_csv_export_dataframe(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    dataframe = create_report_test_dataframe()

    result = environment["generator"].export_csv(
        dataframe,
        "dataset_statistics.csv"
    )

    assert result["status"] == "success"
    assert result["rows"] == 6

    exported = pd.read_csv(result["file_path"])

    assert len(exported) == 6
    assert "age" in exported.columns


def test_report_csv_export_list(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    result = environment["generator"].export_csv(
        [
            {"name": "Alice", "score": 90},
            {"name": "Bob", "score": 85}
        ],
        "students.csv"
    )

    assert result["status"] == "success"
    assert result["rows"] == 2


def test_report_csv_export_dictionary(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    result = environment["generator"].export_csv(
        {"name": "Alice", "score": 90},
        "student.csv"
    )

    assert result["rows"] == 1


def test_report_csv_rejects_invalid_data(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    with pytest.raises(ValueError, match="CSV export"):
        environment["generator"].export_csv(
            "invalid data"
        )


def test_report_csv_rejects_invalid_filename(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    with pytest.raises(ValueError, match="filename"):
        environment["generator"].export_csv(
            {"name": "Alice"},
            "invalid name.csv"
        )


def test_report_read_json(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    generator = environment["generator"]

    generator.export_json(
        {"project": "Test Project"},
        "read_test.json"
    )

    result = generator.read_json_report(
        "read_test.json"
    )

    assert result["project"] == "Test Project"


def test_report_read_json_rejects_non_json():

    generator = PDFReportGenerator()

    with pytest.raises(ValueError, match="JSON"):
        generator.read_json_report("report.pdf")


def test_report_read_json_missing_file(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    with pytest.raises(FileNotFoundError):
        environment["generator"].read_json_report(
            "missing.json"
        )


def test_report_list_reports(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    generator = environment["generator"]

    generator.export_json(
        {"test": 1},
        "first.json"
    )

    generator.export_csv(
        {"test": 1},
        "second.csv"
    )

    generator.generate_report(
        {"project_name": "Test"},
        "third.pdf"
    )

    reports = generator.list_reports()

    filenames = [
        item["filename"]
        for item in reports
    ]

    assert "first.json" in filenames
    assert "second.csv" in filenames
    assert "third.pdf" in filenames

    assert len(reports) == 3


def test_report_storage_path_allowed(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    file_path = environment["report_dir"] / "test.json"
    file_path.write_text("{}", encoding="utf-8")

    result = environment["generator"].resolve_storage_path(
        file_path
    )

    assert result == file_path.resolve()


def test_report_storage_path_rejects_external_path(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    external_file = tmp_path / "outside.json"

    with pytest.raises(ValueError, match="outside"):
        environment["generator"].resolve_storage_path(
            external_file
        )


def test_report_generate_dataset_summary():

    generator = PDFReportGenerator()

    dataframe = create_report_test_dataframe()

    result = generator.generate_dataset_summary(dataframe)

    assert isinstance(result, dict)
    assert result


def test_report_generate_eda_report():

    generator = PDFReportGenerator()

    dataframe = create_report_test_dataframe()

    result = generator.generate_eda_report(
        dataframe,
        target_column="performance"
    )

    assert result["overview"]["rows"] == 6
    assert result["overview"]["columns"] == 4

    assert "numerical_summary" in result
    assert "categorical_summary" in result
    assert "correlation_matrix" in result

    assert (
        result["target_analysis"]["target_column"]
        == "performance"
    )


def test_report_generate_model_performance():

    generator = PDFReportGenerator()

    result = generator.generate_model_performance_report(
        {
            "problem_type": "classification",
            "model_name": "Logistic Regression",
            "metrics": {
                "accuracy": 0.95,
                "f1_weighted": 0.94
            }
        },
        "Logistic Regression"
    )

    assert result["model_name"] == "Logistic Regression"
    assert result["problem_type"] == "classification"
    assert result["metrics"]["accuracy"] == 0.95


def test_report_model_performance_rejects_invalid_input():

    generator = PDFReportGenerator()

    with pytest.raises(ValueError, match="dictionary"):
        generator.generate_model_performance_report(
            "invalid"
        )


def test_report_complete_pipeline(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    generator = environment["generator"]

    dataframe = create_report_test_dataframe()

    result = generator.generate_complete_report(
        dataframe=dataframe,
        dataset_name="Student Performance",
        project_name="Student Analysis",
        prompt="Analyze student performance",
        target_column="performance",
        automl_results={
            "model_results": []
        },
        evaluation_results={
            "model_name": "Linear Regression",
            "problem_type": "regression",
            "metrics": {
                "r2": 0.95,
                "mae": 2.5
            }
        },
        feature_importance={
            "age": 0.5,
            "salary": 0.3
        },
        predictions=None,
        export_formats=["csv"],
        generate_charts=False
    )

    assert result["status"] == "success"
    assert result["report_id"]

    assert result["files"]["pdf"]["status"] == "success"
    assert result["files"]["json"]["status"] == "success"
    assert result["files"]["csv"]["status"] == "success"

    assert result["report"]["dataset"]["total_rows"] == 6

    assert (
        result["report"]["evaluation"]["problem_type"]
        == "regression"
    )

    assert (
        result["report"]["feature_importance"]["age"]
        == 0.5
    )


def test_report_complete_pipeline_without_optional_csv(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    result = environment["generator"].generate_complete_report(
        dataframe=create_report_test_dataframe(),
        dataset_name="basic_dataset",
        generate_charts=False
    )

    assert result["status"] == "success"
    assert result["files"]["pdf"]["status"] == "success"
    assert result["files"]["json"]["status"] == "success"
    assert result["files"]["csv"] is None


def test_report_complete_pipeline_rejects_invalid_dataframe(
    tmp_path,
    monkeypatch
):

    environment = create_report_test_environment(
        tmp_path,
        monkeypatch
    )

    with pytest.raises(ValueError, match="DataFrame"):
        environment["generator"].generate_complete_report(
            dataframe="invalid"
        )