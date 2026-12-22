import { useCallback, useEffect, useMemo, useState } from "react";

import {
  BrainCircuit,
  Database,
  Download,
  RefreshCw,
  CheckCircle2,
  AlertCircle,
  LoaderCircle,
  BarChart3,
  FileJson,
  X,
  Trophy,
  Cpu,
  Search,
  TrendingUp,
  Layers3,
  Target,
} from "lucide-react";

import {
  getModels,
  getModelDownloadURL,
  type TrainedModel,
  type ModelComparison,
} from "../services/api";

type ModelFilter =
  | "all"
  | "classification"
  | "regression";

function formatMetric(
  value?: number,
  percentage = false
): string {
  if (
    value === undefined ||
    value === null ||
    !Number.isFinite(Number(value))
  ) {
    return "N/A";
  }

  const number = Number(value);

  return percentage
    ? `${(number * 100).toFixed(2)}%`
    : number.toFixed(4);
}

function getModelScore(model: TrainedModel): number {
  const metrics = model.metrics;

  if (model.problem_type === "classification") {
    return Number(metrics?.f1_weighted ?? metrics?.accuracy ?? 0);
  }

  return Number(metrics?.r2 ?? -Infinity);
}

function getModelAccuracy(model: TrainedModel): number {
  return Number(model.metrics?.accuracy ?? 0);
}

function Models() {
  const [models, setModels] = useState<TrainedModel[]>([]);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [selectedModel, setSelectedModel] =
    useState<TrainedModel | null>(null);

  const [filter, setFilter] =
    useState<ModelFilter>("all");

  const [search, setSearch] = useState("");

  const [downloading, setDownloading] = useState("");

  const loadModels = useCallback(async () => {
    setLoading(true);
    setError("");

    try {
      const response = await getModels();

      const receivedModels = Array.isArray(response.models)
        ? response.models
        : [];

      // Prevent duplicate records from creating duplicate UI cards.
      const uniqueModels = Array.from(
        new Map(
          receivedModels.map((model) => [
            model.model_filename,
            model,
          ])
        ).values()
      );

      setModels(uniqueModels);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not load trained models."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadModels();
  }, [loadModels]);

  const downloadModel = async (filename: string) => {
    if (!filename) {
      setError("Model filename is unavailable.");
      return;
    }

    setDownloading(filename);
    setError("");

    try {
      const link = document.createElement("a");

      link.href = getModelDownloadURL(filename);
      link.download = filename;

      document.body.appendChild(link);
      link.click();
      link.remove();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Model download failed."
      );
    } finally {
      setDownloading("");
    }
  };

  // Summary statistics.

  const totalModels = models.length;

  const classificationCount = models.filter(
    (model) =>
      model.problem_type === "classification"
  ).length;

  const regressionCount = models.filter(
    (model) =>
      model.problem_type === "regression"
  ).length;

  const bestClassificationModel = models
    .filter(
      (model) =>
        model.problem_type === "classification"
    )
    .sort(
      (a, b) =>
        getModelScore(b) - getModelScore(a)
    )[0];

  const bestRegressionModel = models
    .filter(
      (model) =>
        model.problem_type === "regression"
    )
    .sort(
      (a, b) =>
        getModelScore(b) - getModelScore(a)
    )[0];

  // Search and filtering.

  const filteredModels = useMemo(() => {
    return models.filter((model) => {
      const matchesFilter =
        filter === "all" ||
        model.problem_type === filter;

      const query = search.trim().toLowerCase();

      const matchesSearch =
        !query ||
        model.model_name.toLowerCase().includes(query) ||
        model.project_name.toLowerCase().includes(query) ||
        model.model_filename.toLowerCase().includes(query);

      return matchesFilter && matchesSearch;
    });
  }, [models, filter, search]);

  const getComparison = (
    model: TrainedModel
  ): ModelComparison[] => {
    return Array.isArray(model.model_comparison)
      ? model.model_comparison
      : [];
  };

  return (
    <div className="models-page">

      {/* HEADER */}

      <div className="models-header">

        <div>
          <span className="models-eyebrow">
            MACHINE LEARNING
          </span>

          <h1>Model Management</h1>

          <p>
            Explore, evaluate, compare and download
            your trained machine learning models.
          </p>
        </div>

        <button
          className="models-refresh"
          onClick={loadModels}
          disabled={loading}
        >
          {loading ? (
            <LoaderCircle
              size={17}
              className="models-spin"
            />
          ) : (
            <RefreshCw size={17} />
          )}

          Refresh
        </button>

      </div>

      {/* SUMMARY */}

      <div className="models-summary">

        <div className="models-stat-card">

          <div className="models-stat-icon purple">
            <BrainCircuit size={23} />
          </div>

          <span>Total Trained Models</span>

          <h2>{totalModels}</h2>

        </div>

        <div className="models-stat-card">

          <div className="models-stat-icon blue">
            <BarChart3 size={23} />
          </div>

          <span>Classification Models</span>

          <h2>{classificationCount}</h2>

        </div>

        <div className="models-stat-card">

          <div className="models-stat-icon green">
            <Database size={23} />
          </div>

          <span>Regression Models</span>

          <h2>{regressionCount}</h2>

        </div>

      </div>

      {/* BEST MODELS */}

      {!loading && models.length > 0 && (
        <div className="models-best-grid">

          {bestClassificationModel && (
            <div className="models-best-card">

              <div className="models-best-icon">
                <Trophy size={23} />
              </div>

              <div>
                <span>Best Classification Model</span>

                <h3>
                  {bestClassificationModel.model_name}
                </h3>

                <p>
                  Accuracy:{" "}
                  {formatMetric(
                    bestClassificationModel.metrics.accuracy,
                    true
                  )}
                </p>
              </div>

            </div>
          )}

          {bestRegressionModel && (
            <div className="models-best-card">

              <div className="models-best-icon">
                <TrendingUp size={23} />
              </div>

              <div>
                <span>Best Regression Model</span>

                <h3>
                  {bestRegressionModel.model_name}
                </h3>

                <p>
                  R² Score:{" "}
                  {formatMetric(
                    bestRegressionModel.metrics.r2
                  )}
                </p>
              </div>

            </div>
          )}

        </div>
      )}

      {/* ERROR */}

      {error && (
        <div className="models-error">

          <AlertCircle size={19} />

          <span>{error}</span>

          <button
            onClick={() => setError("")}
            aria-label="Dismiss error"
          >
            <X size={16} />
          </button>

        </div>
      )}

      {/* FILTERS */}

      <section className="models-toolbar">

        <div className="models-search">

          <Search size={18} />

          <input
            type="text"
            placeholder="Search models or projects..."
            value={search}
            onChange={(event) =>
              setSearch(event.target.value)
            }
          />

        </div>

        <div className="models-filter-buttons">

          <button
            className={filter === "all" ? "active" : ""}
            onClick={() => setFilter("all")}
          >
            All ({totalModels})
          </button>

          <button
            className={
              filter === "classification" ? "active" : ""
            }
            onClick={() => setFilter("classification")}
          >
            Classification ({classificationCount})
          </button>

          <button
            className={
              filter === "regression" ? "active" : ""
            }
            onClick={() => setFilter("regression")}
          >
            Regression ({regressionCount})
          </button>

        </div>

      </section>

      {/* LOADING */}

      {loading ? (

        <div className="models-empty">

          <LoaderCircle
            size={35}
            className="models-spin"
          />

          <p>Loading trained models...</p>

        </div>

      ) : models.length === 0 ? (

        <div className="models-empty">

          <BrainCircuit size={45} />

          <h3>No trained models found</h3>

          <p>
            Run an automated machine learning workflow
            to train your first model.
          </p>

        </div>

      ) : filteredModels.length === 0 ? (

        <div className="models-empty">

          <Search size={40} />

          <h3>No matching models</h3>

          <p>
            Try changing your search or model filter.
          </p>

        </div>

      ) : (

        /* MODEL CARDS */

        <div className="models-grid">

          {filteredModels.map((model) => (

            <article
              className="models-card"
              key={model.model_filename}
            >

              <div className="models-card-top">

                <div className="models-card-icon">
                  <BrainCircuit size={24} />
                </div>

                <span className="models-status">
                  <CheckCircle2 size={13} />
                  Trained
                </span>

              </div>

              <h3>{model.model_name}</h3>

              <p className="models-project-name">
                {model.project_name}
              </p>

              <div className="models-type">

                <span>
                  {model.problem_type}
                </span>

                <span>
                  {model.model_filename.endsWith(".joblib")
                    ? "JOBLIB"
                    : "MODEL"}
                </span>

              </div>

              {/* METRICS */}

              <div className="models-metrics">

                {model.problem_type === "classification" ? (

                  <>
                    <div>
                      <span>Accuracy</span>

                      <strong>
                        {formatMetric(
                          model.metrics.accuracy,
                          true
                        )}
                      </strong>
                    </div>

                    <div>
                      <span>Precision</span>

                      <strong>
                        {formatMetric(
                          model.metrics.precision_weighted,
                          true
                        )}
                      </strong>
                    </div>

                    <div>
                      <span>Recall</span>

                      <strong>
                        {formatMetric(
                          model.metrics.recall_weighted,
                          true
                        )}
                      </strong>
                    </div>

                    <div>
                      <span>F1 Score</span>

                      <strong>
                        {formatMetric(
                          model.metrics.f1_weighted,
                          true
                        )}
                      </strong>
                    </div>
                  </>

                ) : (

                  <>
                    <div>
                      <span>R² Score</span>

                      <strong>
                        {formatMetric(model.metrics.r2)}
                      </strong>
                    </div>

                    <div>
                      <span>RMSE</span>

                      <strong>
                        {formatMetric(model.metrics.rmse)}
                      </strong>
                    </div>
                  </>

                )}

              </div>

              {/* ACTIONS */}

              <div className="models-card-footer">

                <button
                  onClick={() =>
                    setSelectedModel(model)
                  }
                >
                  <FileJson size={16} />
                  Details
                </button>

                <button
                  className="models-download"
                  onClick={() =>
                    downloadModel(model.model_filename)
                  }
                  disabled={
                    downloading === model.model_filename
                  }
                >

                  {downloading === model.model_filename ? (
                    <LoaderCircle
                      size={16}
                      className="models-spin"
                    />
                  ) : (
                    <Download size={16} />
                  )}

                  Download

                </button>

              </div>

            </article>

          ))}

        </div>

      )}

      {/* MODEL DETAILS MODAL */}

      {selectedModel && (

        <div
          className="models-modal-overlay"
          onClick={() => setSelectedModel(null)}
        >

          <div
            className="models-modal"
            onClick={(event) =>
              event.stopPropagation()
            }
          >

            <div className="models-modal-header">

              <div>
                <Trophy size={22} />

                <h2>Model Details</h2>
              </div>

              <button
                onClick={() => setSelectedModel(null)}
                aria-label="Close model details"
              >
                <X size={20} />
              </button>

            </div>

            <h3>{selectedModel.model_name}</h3>

            <p className="models-project-name">
              {selectedModel.project_name}
            </p>

            {/* MODEL INFORMATION */}

            <div className="models-detail-grid">

              <div>
                <span>Problem Type</span>

                <strong>
                  {selectedModel.problem_type}
                </strong>
              </div>

              <div>
                <span>Training Rows</span>

                <strong>
                  {selectedModel.training_rows ?? "N/A"}
                </strong>
              </div>

              <div>
                <span>Testing Rows</span>

                <strong>
                  {selectedModel.testing_rows ?? "N/A"}
                </strong>
              </div>

              <div>
                <span>Model File</span>

                <strong>
                  {selectedModel.model_filename}
                </strong>
              </div>

            </div>

            {/* PERFORMANCE METRICS */}

            <h3 className="models-comparison-title">
              Performance Metrics
            </h3>

            <div className="models-detail-grid">

              {selectedModel.problem_type === "classification" ? (

                <>
                  <div>
                    <span>Accuracy</span>

                    <strong>
                      {formatMetric(
                        selectedModel.metrics.accuracy,
                        true
                      )}
                    </strong>
                  </div>

                  <div>
                    <span>Precision</span>

                    <strong>
                      {formatMetric(
                        selectedModel.metrics.precision_weighted,
                        true
                      )}
                    </strong>
                  </div>

                  <div>
                    <span>Recall</span>

                    <strong>
                      {formatMetric(
                        selectedModel.metrics.recall_weighted,
                        true
                      )}
                    </strong>
                  </div>

                  <div>
                    <span>F1 Score</span>

                    <strong>
                      {formatMetric(
                        selectedModel.metrics.f1_weighted,
                        true
                      )}
                    </strong>
                  </div>
                </>

              ) : (

                <>
                  <div>
                    <span>R² Score</span>

                    <strong>
                      {formatMetric(
                        selectedModel.metrics.r2
                      )}
                    </strong>
                  </div>

                  <div>
                    <span>RMSE</span>

                    <strong>
                      {formatMetric(
                        selectedModel.metrics.rmse
                      )}
                    </strong>
                  </div>
                </>

              )}

            </div>

            {/* MODEL COMPARISON */}

            <h3 className="models-comparison-title">
              Model Comparison
            </h3>

            <div className="models-comparison-list">

              {getComparison(selectedModel).length > 0 ? (

                getComparison(selectedModel).map(
                  (item: ModelComparison, index: number) => (

                    <div
                      className="models-comparison-item"
                      key={`${item.model_name}-${index}`}
                    >

                      <div>

                        <strong>
                          {item.model_name}
                        </strong>

                        <span
                          className={
                            item.status === "success"
                              ? "comparison-success"
                              : "comparison-failed"
                          }
                        >
                          {item.status}
                        </span>

                      </div>

                      {item.status === "success" && (

                        <span>
                          {selectedModel.problem_type === "classification"
                            ? `Accuracy: ${formatMetric(
                                item.metrics?.accuracy,
                                true
                              )} | F1: ${formatMetric(
                                item.metrics?.f1_weighted,
                                true
                              )}`
                            : `R²: ${formatMetric(
                                item.metrics?.r2
                              )}`}
                        </span>

                      )}

                    </div>

                  )

                )

              ) : (

                <p>
                  No model comparison information available.
                </p>

              )}

            </div>

            {/* DOWNLOAD */}

            <button
              className="models-modal-download"
              onClick={() =>
                downloadModel(
                  selectedModel.model_filename
                )
              }
              disabled={
                downloading === selectedModel.model_filename
              }
            >

              {downloading === selectedModel.model_filename ? (
                <LoaderCircle
                  size={18}
                  className="models-spin"
                />
              ) : (
                <Download size={18} />
              )}

              Download Trained Model

            </button>

          </div>

        </div>

      )}

    </div>
  );
}

export default Models;