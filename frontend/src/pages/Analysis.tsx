import { useCallback, useEffect, useState } from "react";

import {
  Activity,
  RefreshCw,
  Database,
  BarChart3,
  ChartNoAxesCombined,
  AlertCircle,
  CheckCircle2,
  LoaderCircle,
  FileSpreadsheet,
  Target,
  BrainCircuit,
  Table2,
} from "lucide-react";

import {
  getProjects,
  getProjectDetails,
  type Project,
} from "../services/api";

interface AnalysisData {
  dataset?: Record<string, any>;
  eda?: Record<string, any>;
  preprocessing?: Record<string, any>;
  features?: Record<string, any>;
  evaluation?: Record<string, any>;
}

function getNumber(
  object: Record<string, any>,
  keys: string[],
  fallback = 0
): number {
  for (const key of keys) {
    const value = Number(object?.[key]);

    if (Number.isFinite(value)) {
      return value;
    }
  }

  return fallback;
}

function getText(
  object: Record<string, any>,
  keys: string[],
  fallback = "Not available"
): string {
  for (const key of keys) {
    const value = object?.[key];

    if (
      value !== undefined &&
      value !== null &&
      value !== ""
    ) {
      return String(value);
    }
  }

  return fallback;
}

function getColumnName(column: any): string {
  if (typeof column === "string") {
    return column;
  }

  return (
    column?.name ||
    column?.column ||
    "Unknown column"
  );
}

function getMissingCount(missingValues: any): number {
  if (
    missingValues === null ||
    missingValues === undefined
  ) {
    return 0;
  }

  if (typeof missingValues === "number") {
    return missingValues;
  }

  if (typeof missingValues !== "object") {
    return Number(missingValues) || 0;
  }

  return Object.values(missingValues).reduce(
    (total: number, value: any) => {
      if (typeof value === "object" && value !== null) {
        return (
          total +
          (Number(value.count) || 0)
        );
      }

      return total + (Number(value) || 0);
    },
    0
  );
}

function formatNumber(value: any, decimals = 2): string {
  const number = Number(value);

  if (!Number.isFinite(number)) {
    return "N/A";
  }

  return number.toFixed(decimals);
}

function Analysis() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [selectedJob, setSelectedJob] = useState("");

  const [analysis, setAnalysis] =
    useState<AnalysisData | null>(null);

  const [loading, setLoading] = useState(true);
  const [loadingDetails, setLoadingDetails] =
    useState(false);

  const [error, setError] = useState("");

  const loadProjects = useCallback(async () => {
    setLoading(true);
    setError("");

    try {
      const response = await getProjects();

      const allProjects = Array.isArray(response.projects)
        ? response.projects
        : [];

      const completed = allProjects.filter(
        (project) =>
          ["completed", "success"].includes(
            String(project.status || "").toLowerCase()
          )
      );

      setProjects(completed);

      if (completed.length > 0) {
        const currentJob = completed.some(
          (project) => project.job_id === selectedJob
        )
          ? selectedJob
          : completed[0].job_id;

        setSelectedJob(currentJob);
      } else {
        setSelectedJob("");
        setAnalysis(null);
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not load projects."
      );
    } finally {
      setLoading(false);
    }
  }, [selectedJob]);

  const loadAnalysis = useCallback(
    async (jobId: string) => {
      if (!jobId) return;

      setLoadingDetails(true);
      setError("");
      setAnalysis(null);

      try {
        const response = await getProjectDetails(jobId);

        const results =
          response.project?.results || {};

        setAnalysis(results as AnalysisData);
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Could not load analysis results."
        );

        setAnalysis(null);
      } finally {
        setLoadingDetails(false);
      }
    },
    []
  );

  useEffect(() => {
    loadProjects();
  }, []);

  useEffect(() => {
    if (selectedJob) {
      loadAnalysis(selectedJob);
    }
  }, [selectedJob, loadAnalysis]);

  // Actual backend response sections.

  const dataset = analysis?.dataset || {};
  const inspection = dataset.inspection || {};

  const eda = analysis?.eda || {};
  const overview = eda.overview || {};

  const preprocessing = analysis?.preprocessing || {};
  const preprocessingReport =
    preprocessing.report || {};

  const features = analysis?.features || {};

  // Column information is nested inside eda.overview.

  const numericColumns = Array.isArray(
    overview.numeric_columns
  )
    ? overview.numeric_columns
    : [];

  const categoricalColumns = Array.isArray(
    overview.categorical_columns
  )
    ? overview.categorical_columns
    : [];

  // AI insights are objects containing a message.

  const insights = Array.isArray(eda.insights)
    ? eda.insights
    : [];

  // Actual missing-value structure.

  const missingCount = getMissingCount(
    eda.missing_values
  );

  const totalRows = getNumber(
    inspection,
    ["rows", "row_count"],
    getNumber(overview, ["rows"])
  );

  const totalColumns = getNumber(
    inspection,
    ["columns", "column_count"],
    getNumber(overview, ["columns"])
  );

  const duplicateRows = getNumber(
    inspection,
    ["duplicate_rows"],
    getNumber(
      preprocessingReport,
      ["duplicates_removed"]
    )
  );

  const memoryUsage = getNumber(
    overview,
    ["memory_usage_mb"]
  );

  const targetColumn = getText(
    features,
    ["target_column", "target"],
    "Not identified"
  );

  const problemType = getText(
    features,
    ["problem_type"],
    "Not identified"
  );

  const correlationMatrix =
    eda.correlation_matrix || {};

  const correlationColumns = Object.keys(
    correlationMatrix
  );

  const strongCorrelations = Array.isArray(
    eda.strong_correlations
  )
    ? eda.strong_correlations
    : [];

  const featureCount = getNumber(
    features,
    ["feature_count"]
  );

  return (
    <div className="analysis-page">

      {/* Header */}

      <div className="analysis-header">
        <div>
          <span className="analysis-eyebrow">
            DATA INTELLIGENCE
          </span>

          <h1>Exploratory Data Analysis</h1>

          <p>
            Understand your dataset through automated
            statistical analysis and AI insights.
          </p>
        </div>

        <button
          className="analysis-refresh"
          onClick={loadProjects}
          disabled={loading || loadingDetails}
        >
          {loading ? (
            <LoaderCircle
              size={17}
              className="analysis-spin"
            />
          ) : (
            <RefreshCw size={17} />
          )}

          Refresh
        </button>
      </div>

      {/* Project Selector */}

      <section className="analysis-selector">
        <div>
          <Database size={20} />
          <span>Select completed project</span>
        </div>

        <select
          value={selectedJob}
          onChange={(event) =>
            setSelectedJob(event.target.value)
          }
          disabled={loading || projects.length === 0}
        >
          {projects.length === 0 && (
            <option value="">
              No completed projects available
            </option>
          )}

          {projects.map((project) => (
            <option
              key={project.job_id}
              value={project.job_id}
            >
              {project.prompt.slice(0, 75)}
            </option>
          ))}
        </select>
      </section>

      {/* Error */}

      {error && (
        <div className="analysis-error">
          <AlertCircle size={19} />
          {error}
        </div>
      )}

      {/* Loading */}

      {loading || loadingDetails ? (
        <div className="analysis-empty">
          <LoaderCircle
            className="analysis-spin"
            size={35}
          />

          <p>Loading actual analysis results...</p>
        </div>
      ) : !analysis ? (
        <div className="analysis-empty">
          <FileSpreadsheet size={45} />

          <h3>No analysis results available</h3>

          <p>
            Complete an automated workflow from the
            Dashboard to see your EDA results here.
          </p>
        </div>
      ) : (
        <>

          {/* Summary Cards */}

          <div className="analysis-summary">

            <div className="analysis-stat-card">
              <div className="analysis-stat-icon purple">
                <Database size={22} />
              </div>

              <span>Total Rows</span>

              <h2>
                {totalRows.toLocaleString()}
              </h2>
            </div>

            <div className="analysis-stat-card">
              <div className="analysis-stat-icon blue">
                <BarChart3 size={22} />
              </div>

              <span>Total Columns</span>

              <h2>{totalColumns}</h2>
            </div>

            <div className="analysis-stat-card">
              <div className="analysis-stat-icon orange">
                <AlertCircle size={22} />
              </div>

              <span>Missing Values</span>

              <h2>
                {missingCount.toLocaleString()}
              </h2>
            </div>

            <div className="analysis-stat-card">
              <div className="analysis-stat-icon green">
                <CheckCircle2 size={22} />
              </div>

              <span>Duplicate Rows</span>

              <h2>
                {duplicateRows.toLocaleString()}
              </h2>
            </div>

          </div>

          {/* Dataset Information */}

          <section className="analysis-panel">

            <div className="analysis-panel-heading">
              <div>
                <Database size={20} />
                <h2>Dataset Information</h2>
              </div>
            </div>

            <div className="analysis-information-grid">

              <div>
                <span>Dataset Name</span>

                <strong>
                  {getText(dataset, [
                    "dataset_name",
                    "name",
                    "filename",
                  ])}
                </strong>
              </div>

              <div>
                <span>Source</span>

                <strong>
                  {getText(dataset, ["source"])}
                </strong>
              </div>

              <div>
                <span>Problem Type</span>

                <strong>
                  {problemType}
                </strong>
              </div>

              <div>
                <span>Target Column</span>

                <strong>
                  {targetColumn}
                </strong>
              </div>

              <div>
                <span>Training Features</span>

                <strong>
                  {featureCount}
                </strong>
              </div>

              <div>
                <span>Memory Usage</span>

                <strong>
                  {formatNumber(memoryUsage, 3)} MB
                </strong>
              </div>

            </div>
          </section>

          {/* Column Analysis and Data Quality */}

          <div className="analysis-columns">

            <section className="analysis-panel">

              <div className="analysis-panel-heading">
                <div>
                  <ChartNoAxesCombined size={20} />
                  <h2>Column Analysis</h2>
                </div>
              </div>

              <h3 className="analysis-subheading">
                Numeric Columns ({numericColumns.length})
              </h3>

              <div className="analysis-tags">

                {numericColumns.length > 0 ? (
                  numericColumns.map(
                    (column: any, index: number) => (
                      <span key={`${getColumnName(column)}-${index}`}>
                        {getColumnName(column)}
                      </span>
                    )
                  )
                ) : (
                  <p>
                    No numeric column information available.
                  </p>
                )}

              </div>

              <h3 className="analysis-subheading">
                Categorical Columns (
                {categoricalColumns.length})
              </h3>

              <div className="analysis-tags categorical">

                {categoricalColumns.length > 0 ? (
                  categoricalColumns.map(
                    (column: any, index: number) => (
                      <span key={`${getColumnName(column)}-${index}`}>
                        {getColumnName(column)}
                      </span>
                    )
                  )
                ) : (
                  <p>
                    No categorical column information available.
                  </p>
                )}

              </div>

            </section>

            {/* Data Quality */}

            <section className="analysis-panel">

              <div className="analysis-panel-heading">
                <div>
                  <Target size={20} />
                  <h2>Data Quality</h2>
                </div>
              </div>

              <div className="analysis-quality-item">
                <span>Missing Values</span>
                <strong>{missingCount}</strong>
              </div>

              <div className="analysis-quality-item">
                <span>Duplicate Rows</span>
                <strong>{duplicateRows}</strong>
              </div>

              <div className="analysis-quality-item">
                <span>Numeric Columns</span>
                <strong>{numericColumns.length}</strong>
              </div>

              <div className="analysis-quality-item">
                <span>Categorical Columns</span>
                <strong>{categoricalColumns.length}</strong>
              </div>

              <div className="analysis-quality-item">
                <span>Identifier Columns Removed</span>

                <strong>
                  {Array.isArray(
                    features.removed_identifier_columns
                  )
                    ? features.removed_identifier_columns.length
                    : 0}
                </strong>
              </div>

            </section>

          </div>

          {/* Preprocessing */}

          <section className="analysis-panel">

            <div className="analysis-panel-heading">
              <div>
                <CheckCircle2 size={20} />
                <h2>Data Preprocessing</h2>
              </div>
            </div>

            <div className="analysis-information-grid">

              <div>
                <span>Original Rows</span>

                <strong>
                  {getNumber(
                    preprocessingReport,
                    ["original_rows"]
                  )}
                </strong>
              </div>

              <div>
                <span>Cleaned Rows</span>

                <strong>
                  {getNumber(
                    preprocessingReport,
                    ["cleaned_rows"]
                  )}
                </strong>
              </div>

              <div>
                <span>Duplicates Removed</span>

                <strong>
                  {getNumber(
                    preprocessingReport,
                    ["duplicates_removed"]
                  )}
                </strong>
              </div>

              <div>
                <span>Total Missing Values</span>

                <strong>
                  {getNumber(
                    preprocessingReport,
                    ["total_missing_values"],
                    missingCount
                  )}
                </strong>
              </div>

            </div>

          </section>

          {/* Correlation Matrix */}

          {correlationColumns.length > 0 && (
            <section className="analysis-panel">

              <div className="analysis-panel-heading">
                <div>
                  <ChartNoAxesCombined size={20} />
                  <h2>Correlation Matrix</h2>
                </div>
              </div>

              <p className="analysis-no-insights">
                Correlation values indicate the strength
                and direction of relationships between
                numerical columns. Correlation does not
                establish causation.
              </p>

              <div className="analysis-correlation-wrapper">

                <table className="analysis-correlation-table">

                  <thead>
                    <tr>
                      <th>Feature</th>

                      {correlationColumns.map(
                        (column) => (
                          <th key={column}>
                            {column}
                          </th>
                        )
                      )}

                    </tr>
                  </thead>

                  <tbody>

                    {correlationColumns.map(
                      (row) => (
                        <tr key={row}>

                          <th>{row}</th>

                          {correlationColumns.map(
                            (column) => {
                              const value = Number(
                                correlationMatrix[row]?.[column]
                              );

                              return (
                                <td key={column}>
                                  {Number.isFinite(value)
                                    ? value.toFixed(2)
                                    : "—"}
                                </td>
                              );
                            }
                          )}

                        </tr>
                      )
                    )}

                  </tbody>

                </table>

              </div>

            </section>
          )}

          {/* Strong Correlations */}

          {strongCorrelations.length > 0 && (
            <section className="analysis-panel">

              <div className="analysis-panel-heading">
                <div>
                  <Activity size={20} />
                  <h2>Strong Correlations</h2>
                </div>
              </div>

              {strongCorrelations.map(
                (item: any, index: number) => (
                  <div
                    className="analysis-insight-item"
                    key={index}
                  >

                    <ChartNoAxesCombined size={19} />

                    <p>
                      {typeof item === "string"
                        ? item
                        : `${item.feature_1 || item.column_1 || item.feature1 || "Feature 1"} and ${item.feature_2 || item.column_2 || item.feature2 || "Feature 2"}: ${formatNumber(item.correlation ?? item.value, 4)}`}
                    </p>

                  </div>
                )
              )}

            </section>
          )}

          {/* AI Insights */}

          <section className="analysis-panel analysis-insights">

            <div className="analysis-panel-heading">
              <div>
                <BrainCircuit size={20} />
                <h2>AI Analysis Insights</h2>
              </div>
            </div>

            {insights.length > 0 ? (
              insights.map(
                (insight: any, index: number) => (
                  <div
                    className="analysis-insight-item"
                    key={index}
                  >

                    <CheckCircle2 size={19} />

                    <p>
                      {typeof insight === "string"
                        ? insight
                        : insight.message ||
                          JSON.stringify(insight)}
                    </p>

                  </div>
                )
              )
            ) : (
              <p className="analysis-no-insights">
                No AI insights were returned for this analysis.
              </p>
            )}

          </section>

          {/* Dataset Preview */}

          {Array.isArray(inspection.preview) &&
            inspection.preview.length > 0 && (

              <section className="analysis-panel">

                <div className="analysis-panel-heading">
                  <div>
                    <Table2 size={20} />
                    <h2>Dataset Preview</h2>
                  </div>
                </div>

                <div className="analysis-correlation-wrapper">

                  <table className="analysis-correlation-table">

                    <thead>
                      <tr>
                        {Object.keys(
                          inspection.preview[0]
                        ).map((column) => (
                          <th key={column}>
                            {column}
                          </th>
                        ))}
                      </tr>
                    </thead>

                    <tbody>

                      {inspection.preview.map(
                        (row: any, index: number) => (
                          <tr key={index}>

                            {Object.keys(
                              inspection.preview[0]
                            ).map((column) => (
                              <td key={column}>
                                {String(
                                  row[column] ?? "—"
                                )}
                              </td>
                            ))}

                          </tr>
                        )
                      )}

                    </tbody>

                  </table>

                </div>

              </section>
            )}

        </>
      )}

    </div>
  );
}

export default Analysis;