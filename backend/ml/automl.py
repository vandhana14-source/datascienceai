import json
import logging
import re
import uuid
import time
import warnings

from pathlib import Path
from datetime import datetime, timezone

import joblib
import hashlib
import numpy as np
import pandas as pd
from core.config import settings

from sklearn.base import clone

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.model_selection import (
    train_test_split,
    cross_validate,
    StratifiedKFold,
    KFold,
    RandomizedSearchCV
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix,
    classification_report
)

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestRegressor
)

from sklearn.svm import (
    SVC,
    SVR
)

from sklearn.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor
)

from sklearn.naive_bayes import (
    GaussianNB
)


logger = logging.getLogger(__name__)

warnings.filterwarnings(
    "ignore",
    category=UserWarning
)


# =====================================================
# STORAGE CONFIGURATION
# =====================================================

MODEL_DIR = settings.STORAGE_DIR / "models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================================
# AUTOML ENGINE
# =====================================================

class AutoMLEngine:

    def __init__(self):

        self.best_model = None

        self.best_model_name = None

        self.results = []

        self.saved_models = []

        self.training_history = []

        self.best_model_summary = None

        self.problem_type = None

        self.run_id = None
            # =================================================
    # USER-SPECIFIC MODEL STORAGE
    # =================================================

    def get_user_model_dir(self, user_email=None):

        if not user_email:
            raise ValueError(
                "Authenticated user email is required for model storage."
            )

        email = user_email.strip().lower()

        if not email:
            raise ValueError(
                "Invalid user email."
            )

        user_hash = hashlib.sha256(
            email.encode("utf-8")
        ).hexdigest()

        user_model_dir = (
            MODEL_DIR / "users" / user_hash
        ).resolve()

        if not user_model_dir.is_relative_to(
            MODEL_DIR.resolve()
        ):
            raise ValueError(
                "Invalid model storage directory."
            )

        user_model_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        return user_model_dir

    # =================================================
    # 1. AUTOMATIC TASK DETECTION
    # =================================================

    def detect_problem_type(self, y):

        y = pd.Series(y).dropna()

        if y.empty:

            raise ValueError(
                "Target column is empty."
            )

        if (
            pd.api.types.is_object_dtype(y)
            or isinstance(y.dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(y)
        ):

            return "classification"

        if not pd.api.types.is_numeric_dtype(y):

            return "classification"

        unique_values = y.nunique()

        unique_ratio = unique_values / len(y)

        if unique_values <= 10 and unique_ratio <= 0.20:

            return "classification"

        if unique_values <= 20 and unique_ratio <= 0.05:

            return "classification"

        return "regression"

    # =================================================
    # 2. AVAILABLE ALGORITHMS
    # =================================================

    def get_algorithms(
        self,
        problem_type,
        training_rows=100
    ):

        neighbors = min(
            5,
            max(1, training_rows - 1)
        )

        if problem_type == "classification":

            return {

                "Logistic Regression":

                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42
                    ),

                "Decision Tree":

                    DecisionTreeClassifier(
                        random_state=42,
                        class_weight="balanced"
                    ),

                "Random Forest":

                    RandomForestClassifier(
                        n_estimators=150,
                        random_state=42,
                        n_jobs=-1,
                        class_weight="balanced"
                    ),

                "Extra Trees":

                    ExtraTreesClassifier(
                        n_estimators=150,
                        random_state=42,
                        n_jobs=-1,
                        class_weight="balanced"
                    ),

                "Support Vector Machine":

                    SVC(
                        probability=True,
                        class_weight="balanced",
                        random_state=42
                    ),

                "K-Nearest Neighbors":

                    KNeighborsClassifier(
                        n_neighbors=neighbors
                    ),

                "Gaussian Naive Bayes":

                    GaussianNB(),

                "Gradient Boosting":

                    HistGradientBoostingClassifier(
                        max_iter=100,
                        random_state=42
                    )

            }

        elif problem_type == "regression":

            return {

                "Linear Regression":

                    LinearRegression(),

                "Ridge Regression":

                    Ridge(),

                "Lasso Regression":

                    Lasso(
                        max_iter=3000
                    ),

                "Elastic Net":

                    ElasticNet(
                        max_iter=3000
                    ),

                "Decision Tree":

                    DecisionTreeRegressor(
                        random_state=42
                    ),

                "Random Forest":

                    RandomForestRegressor(
                        n_estimators=150,
                        random_state=42,
                        n_jobs=-1
                    ),

                "Extra Trees":

                    ExtraTreesRegressor(
                        n_estimators=150,
                        random_state=42,
                        n_jobs=-1
                    ),

                "Support Vector Regression":

                    SVR(),

                "K-Nearest Neighbors":

                    KNeighborsRegressor(
                        n_neighbors=neighbors
                    ),

                "Gradient Boosting":

                    HistGradientBoostingRegressor(
                        max_iter=100,
                        random_state=42
                    )

            }

        raise ValueError(
            f"Unsupported problem type: {problem_type}"
        )

    # =================================================
    # 3. TRAIN / TEST SPLIT
    # =================================================

    def split_dataset(
        self,
        X,
        y,
        problem_type,
        test_size=0.20
    ):

        stratify = None

        if problem_type == "classification":

            counts = y.value_counts()

            if counts.min() >= 2:

                stratify = y

        try:

            return train_test_split(

                X,
                y,

                test_size=test_size,

                random_state=42,

                stratify=stratify

            )

        except ValueError as error:

            logger.warning(
                "Stratified split unavailable: %s",
                error
            )

            return train_test_split(

                X,
                y,

                test_size=test_size,

                random_state=42

            )

    # =================================================
    # 4. DATA PREPROCESSING PIPELINE
    # =================================================

    def build_pipeline(
        self,
        X,
        model
    ):

        numerical_columns = (

            X.select_dtypes(
                include=["number"]
            ).columns.tolist()

        )

        categorical_columns = [

            column

            for column in X.columns

            if column not in numerical_columns

        ]

        transformers = []

        # Numerical preprocessing.

        if numerical_columns:

            numerical_pipeline = Pipeline([

                (
                    "imputer",

                    SimpleImputer(
                        strategy="median"
                    )

                ),

                (
                    "scaler",

                    StandardScaler()
                )

            ])

            transformers.append((

                "numerical",

                numerical_pipeline,

                numerical_columns

            ))

        # Categorical preprocessing.

        if categorical_columns:

            categorical_pipeline = Pipeline([

                (
                    "imputer",

                    SimpleImputer(
                        strategy="most_frequent"
                    )

                ),

                (
                    "encoder",

                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    )

                )

            ])

            transformers.append((

                "categorical",

                categorical_pipeline,

                categorical_columns

            ))

        if not transformers:

            raise ValueError(
                "No usable input columns found."
            )

        preprocessor = ColumnTransformer(

            transformers=transformers,

            sparse_threshold=0

        )

        return Pipeline([

            (
                "preprocessing",

                preprocessor

            ),

            (
                "model",

                clone(model)

            )

        ])

    # =================================================
    # 5. CROSS VALIDATION
    # =================================================

    def get_cross_validation(
        self,
        problem_type,
        y_train
    ):

        if problem_type == "classification":

            minimum_class_count = int(
                y_train.value_counts().min()
            )

            folds = min(
                5,
                minimum_class_count
            )

            if folds < 2:

                return None, 0

            cv = StratifiedKFold(

                n_splits=folds,

                shuffle=True,

                random_state=42

            )

            return cv, folds

        folds = min(
            5,
            len(y_train)
        )

        if folds < 2:

            return None, 0

        cv = KFold(

            n_splits=folds,

            shuffle=True,

            random_state=42

        )

        return cv, folds

    # =================================================
    # 6. HYPERPARAMETER SEARCH CONFIGURATION
    # =================================================

    def get_parameter_distributions(
        self,
        model_name,
        problem_type
    ):

        distributions = {

            "Logistic Regression": {

                "model__C": [
                    0.01,
                    0.1,
                    1.0,
                    10.0
                ]

            },

            "Ridge Regression": {

                "model__alpha": [
                    0.01,
                    0.1,
                    1.0,
                    10.0,
                    100.0
                ]

            },

            "Lasso Regression": {

                "model__alpha": [
                    0.001,
                    0.01,
                    0.1,
                    1.0
                ]

            },

            "Elastic Net": {

                "model__alpha": [
                    0.001,
                    0.01,
                    0.1,
                    1.0
                ],

                "model__l1_ratio": [
                    0.2,
                    0.5,
                    0.8
                ]

            },

            "Decision Tree": {

                "model__max_depth": [
                    None,
                    3,
                    5,
                    10
                ],

                "model__min_samples_split": [
                    2,
                    5,
                    10
                ]

            },

            "Random Forest": {

                "model__n_estimators": [
                    100,
                    150,
                    200
                ],

                "model__max_depth": [
                    None,
                    5,
                    10,
                    15
                ],

                "model__min_samples_split": [
                    2,
                    5
                ]

            },

            "Extra Trees": {

                "model__n_estimators": [
                    100,
                    150,
                    200
                ],

                "model__max_depth": [
                    None,
                    5,
                    10,
                    15
                ]

            },

            "Support Vector Machine": {

                "model__C": [
                    0.1,
                    1,
                    10
                ],

                "model__kernel": [
                    "rbf",
                    "linear"
                ]

            },

            "Support Vector Regression": {

                "model__C": [
                    0.1,
                    1,
                    10
                ],

                "model__kernel": [
                    "rbf",
                    "linear"
                ]

            },

            "K-Nearest Neighbors": {

                "model__n_neighbors": [
                    2,
                    3,
                    5,
                    7
                ]

            }

        }

        return distributions.get(
            model_name,
            {}
        )

    # =================================================
    # 7. HYPERPARAMETER OPTIMIZATION
    # =================================================

    def optimize_hyperparameters(
        self,
        pipeline,
        parameters,
        X_train,
        y_train,
        problem_type,
        cv
    ):

        if not parameters or cv is None:

            return pipeline, {}

        if problem_type == "classification":

            scoring = "f1_weighted"

        else:

            scoring = "neg_root_mean_squared_error"

        search = RandomizedSearchCV(

            estimator=pipeline,

            param_distributions=parameters,

            n_iter=min(
                8,
                max(
                    1,
                    np.prod([
                        len(values)
                        for values in parameters.values()
                    ])
                )
            ),

            scoring=scoring,

            cv=cv,

            random_state=42,

            n_jobs=-1,

            refit=True,

            error_score="raise"

        )

        search.fit(
            X_train,
            y_train
        )

        return (
            search.best_estimator_,
            search.best_params_
        )

    # =================================================
    # 8. CLASSIFICATION EVALUATION
    # =================================================

    def evaluate_classification(
        self,
        y_true,
        predictions
    ):

        return {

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

            "confusion_matrix": confusion_matrix(
                y_true,
                predictions
            ).tolist(),

            "classification_report": classification_report(
                y_true,
                predictions,
                output_dict=True,
                zero_division=0
            )

        }

    # =================================================
    # 9. REGRESSION EVALUATION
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
            )

        }

    # =================================================
    # 10. MODEL COMPARISON AND RANKING
    # =================================================

    def rank_models(self, results):

        successful = [

            result

            for result in results

            if result["status"] == "success"

        ]

        return sorted(

            successful,

            key=lambda result: result[
                "selection_score"
            ],

            reverse=True

        )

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
    # MODEL TRAINING
    # =================================================

    def train(
        self,
        X,
        y,
        problem_type=None,
        dataset_name="dataset",
        test_size=0.20,
        optimize=True,
        user_email=None
    ):

        start_time = time.time()
        user_model_dir = self.get_user_model_dir(
            user_email
        )

        # Reset state.

        self.best_model = None

        self.best_model_name = None

        self.results = []

        self.saved_models = []

        self.training_history = []

        self.best_model_summary = None

        self.run_id = uuid.uuid4().hex[:10]

        # Validate input.

        if not isinstance(X, pd.DataFrame):

            X = pd.DataFrame(X)

        if not isinstance(y, pd.Series):

            y = pd.Series(
                y,
                index=X.index
            )

        if X.empty:

            raise ValueError(
                "Feature dataset is empty."
            )

        if len(X) != len(y):

            raise ValueError(
                "Feature and target lengths do not match."
            )

        if not X.index.equals(y.index):

            raise ValueError(
                "Feature and target indexes must match."
            )

        # Remove invalid target rows.

        valid_rows = y.notna()

        X = X.loc[valid_rows].copy()

        y = y.loc[valid_rows].copy()

        if len(X) < 10:

            raise ValueError(
                "At least 10 rows are required."
            )

        # Detect task automatically.

        if problem_type is None:

            problem_type = self.detect_problem_type(y)

        if problem_type not in (
            "classification",
            "regression"
        ):

            raise ValueError(
                "Unsupported problem type."
            )

        self.problem_type = problem_type

        # Validate target.

        if problem_type == "classification":

            if y.nunique() < 2:

                raise ValueError(
                    "Classification needs at least two classes."
                )

        else:

            y = pd.to_numeric(
                y,
                errors="coerce"
            )

            valid_rows = y.notna()

            X = X.loc[valid_rows].copy()

            y = y.loc[valid_rows].copy()

            if y.nunique() < 2 or len(X) < 10:

                raise ValueError(
                    "Invalid regression target."
                )

        # Clean numerical features.

        X = X.replace(
            [np.inf, -np.inf],
            np.nan
        )

        # Remove completely empty features.

        X = X.dropna(
            axis=1,
            how="all"
        )

        if X.empty:

            raise ValueError(
                "No usable features remain."
            )

        # Remove constant columns.

        constant_columns = [

            column

            for column in X.columns

            if X[column].nunique(dropna=False) <= 1

        ]

        X = X.drop(
            columns=constant_columns
        )

        if X.empty:

            raise ValueError(
                "All features are constant."
            )

        # =============================================
        # TRAIN TEST SPLIT
        # =============================================

        (
            X_train,
            X_test,
            y_train,
            y_test

        ) = self.split_dataset(

            X,
            y,
            problem_type,
            test_size

        )

        # =============================================
        # CROSS VALIDATION
        # =============================================

        cv, folds = self.get_cross_validation(

            problem_type,
            y_train

        )

        # =============================================
        # GET ALGORITHMS
        # =============================================

        algorithms = self.get_algorithms(

            problem_type,

            training_rows=len(X_train)

        )

        safe_name = self.safe_filename(
            dataset_name
        )

        trained_models = []

        # =============================================
        # TRAIN EACH ALGORITHM
        # =============================================

        for model_name, algorithm in algorithms.items():

            model_start = time.time()

            logger.info(
                "Training %s",
                model_name
            )

            try:

                pipeline = self.build_pipeline(

                    X_train,
                    algorithm

                )

                # Cross-validation.

                cv_scores = []

                if cv is not None:

                    scoring = (

                        "f1_weighted"

                        if problem_type == "classification"

                        else "neg_root_mean_squared_error"

                    )

                    cv_result = cross_validate(

                        pipeline,

                        X_train,

                        y_train,

                        cv=cv,

                        scoring=scoring,

                        return_train_score=False,

                        n_jobs=1,

                        error_score="raise"

                    )

                    cv_scores = [

                        float(value)

                        for value in cv_result[
                            "test_score"
                        ]

                    ]

                # Hyperparameter optimization.

                best_parameters = {}

                if optimize and cv is not None:

                    parameters = (
                        self.get_parameter_distributions(
                            model_name,
                            problem_type
                        )
                    )

                    if parameters:

                        pipeline, best_parameters = (
                            self.optimize_hyperparameters(

                                pipeline,

                                parameters,

                                X_train,

                                y_train,

                                problem_type,

                                cv

                            )
                        )

                # Train model.

                pipeline.fit(
                    X_train,
                    y_train
                )

                # Test prediction.

                predictions = pipeline.predict(
                    X_test
                )

                # Evaluate.

                if problem_type == "classification":

                    metrics = (
                        self.evaluate_classification(
                            y_test,
                            predictions
                        )
                    )

                    selection_score = (
                        metrics["f1_weighted"]
                    )

                    cv_metric_name = "f1_weighted"

                else:

                    metrics = (
                        self.evaluate_regression(
                            y_test,
                            predictions
                        )
                    )

                    selection_score = metrics["r2"]

                    cv_metric_name = (
                        "negative_rmse"
                    )

                cv_mean = (

                    float(np.mean(cv_scores))

                    if cv_scores

                    else None

                )

                cv_std = (

                    float(np.std(cv_scores))

                    if cv_scores

                    else None

                )

                # =====================================
                # SAVE MODEL
                # =====================================

                filename = (

                    f"{safe_name}_"
                    f"{self.run_id}_"
                    f"{self.safe_filename(model_name)}.joblib"

                )

                model_path = user_model_dir / filename

                joblib.dump(
                    pipeline,
                    model_path
                )

                # =====================================
                # RESULT
                # =====================================

                result = {

                    "model_name": model_name,

                    "status": "success",

                    "metrics": metrics,

                    "selection_score": float(
                        selection_score
                    ),

                    "cross_validation": {

                        "folds": folds,

                        "metric": cv_metric_name,

                        "scores": cv_scores,

                        "mean": cv_mean,

                        "standard_deviation": cv_std

                    },

                    "best_parameters": best_parameters,

                    "training_time_seconds": round(
                        time.time() - model_start,
                        4
                    ),

                    "model_filename": filename

                }

                self.results.append(
                    result
                )

                self.saved_models.append({

                    "model_name": model_name,

                    "model_filename": filename,

                    "model_path": str(model_path),

                    "problem_type": problem_type,

                    "metrics": metrics,

                    "selection_score": float(
                        selection_score
                    )

                })

                trained_models.append({

                    "name": model_name,

                    "pipeline": pipeline,

                    "score": float(
                        selection_score
                    ),

                    "path": str(model_path),

                    "filename": filename

                })

                self.training_history.append({

                    "model_name": model_name,

                    "status": "success",

                    "timestamp": datetime.now(
                        timezone.utc
                    ).isoformat()

                })

            except Exception as error:

                logger.exception(
                    "Training failed for %s",
                    model_name
                )

                self.results.append({

                    "model_name": model_name,

                    "status": "failed",

                    "error": str(error)

                })

                self.training_history.append({

                    "model_name": model_name,

                    "status": "failed",

                    "error": str(error)

                })

        # =============================================
        # CHECK RESULTS
        # =============================================

        if not trained_models:

            raise RuntimeError(
                "All machine learning algorithms failed."
            )

        # =============================================
        # MODEL RANKING
        # =============================================

        ranked_models = self.rank_models(
            self.results
        )

        if not ranked_models:

            raise RuntimeError(
                "No successfully trained models available."
            )

        # =============================================
        # BEST MODEL SELECTION
        # =============================================

        best_result = ranked_models[0]

        best_model_name = best_result[
            "model_name"
        ]

        best = next(

            model

            for model in trained_models

            if model["name"] == best_model_name

        )

        self.best_model = best["pipeline"]

        self.best_model_name = best["name"]

        self.best_model_summary = {

            "model_name": best["name"],

            "model_path": best["path"],

            "selection_score": best["score"],

            "metrics": best_result["metrics"]

        }

         # =============================================
        # SAVE BEST MODEL COPY
        # =============================================

        best_model_path = (

            user_model_dir /

            f"{safe_name}_{self.run_id}_BEST.joblib"

        )

        joblib.dump(

            self.best_model,

            best_model_path

        )

        # =============================================
        # SAVE AUTOML REPORT
        # =============================================

        report_path = (

            user_model_dir /

            f"{safe_name}_{self.run_id}_automl_report.json"

        )

        total_time = time.time() - start_time

        report = {

            "run_id": self.run_id,

            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "dataset_name": dataset_name,

            "problem_type": problem_type,

            "selection_metric": (

                "weighted_f1"

                if problem_type == "classification"

                else "r2"

            ),

            "training_rows": int(
                len(X_train)
            ),

            "testing_rows": int(
                len(X_test)
            ),

            "total_algorithms": len(
                algorithms
            ),

            "successful_algorithms": len(
                trained_models
            ),

            "failed_algorithms": (

                len(algorithms)
                - len(trained_models)

            ),

            "cross_validation_folds": folds,

            "constant_columns_removed": constant_columns,

            "best_model": self.best_model_name,

            "best_model_path": str(
                best_model_path
            ),

            "best_model_metrics": best_result[
                "metrics"
            ],

            "best_parameters": best_result[
                "best_parameters"
            ],

            "training_time_seconds": round(
                total_time,
                4
            ),

            "ranked_models": ranked_models,

            "results": self.results,

            "saved_models": self.saved_models,

            "training_history": self.training_history

        }

        with open(

            report_path,

            "w",

            encoding="utf-8"

        ) as file:

            json.dump(

                report,

                file,

                indent=4,

                default=str

            )

        # =============================================
        # RETURN RESULTS
        # =============================================

        return {

            "status": "success",

            "run_id": self.run_id,

            "problem_type": problem_type,

            "best_model": self.best_model_name,

            "best_model_path": str(
                best_model_path
            ),

            "model_path": str(
                best_model_path
            ),

            "report_path": str(
                report_path
            ),

            "training_rows": len(X_train),

            "testing_rows": len(X_test),

            "total_algorithms": len(
                algorithms
            ),

            "successful_algorithms": len(
                trained_models
            ),

            "failed_algorithms": (

                len(algorithms)
                - len(trained_models)

            ),

            "cross_validation_folds": folds,

            "model_comparison": ranked_models,

            "saved_models": self.saved_models,

            "training_history": self.training_history,

            "best_model_summary": self.best_model_summary,

            "training_time_seconds": round(
                total_time,
                4
            )

        }
     # =================================================
    # 11. LOAD SAVED MODEL - USER-SPECIFIC SECURITY
    # =================================================

    def load_model(
        self,
        model_path,
        user_email=None
    ):

        if not user_email:

            raise ValueError(
                "Authenticated user email is required to load a model."
            )

        user_model_dir = self.get_user_model_dir(
            user_email
        ).resolve()

        path = Path(model_path).resolve()

        # =============================================
        # VERIFY MODEL OWNERSHIP
        # =============================================

        if not path.is_relative_to(
            user_model_dir
        ):

            raise PermissionError(
                "Access denied. You cannot load another user's model."
            )

        # =============================================
        # VERIFY MODEL EXISTS
        # =============================================

        if not path.is_file():

            raise FileNotFoundError(
                f"Model not found: {path}"
            )

        # =============================================
        # LOAD MODEL
        # =============================================

        model = joblib.load(path)

        return model

    # =================================================
    # 12. PREDICTION USING BEST MODEL
    # =================================================

    def predict(self, X):

        if self.best_model is None:

            raise RuntimeError(
                "No trained best model is available."
            )

        if not isinstance(X, pd.DataFrame):

            X = pd.DataFrame(X)

        return self.best_model.predict(X)


# =====================================================
# GLOBAL INSTANCE
# =====================================================

automl_engine = AutoMLEngine()