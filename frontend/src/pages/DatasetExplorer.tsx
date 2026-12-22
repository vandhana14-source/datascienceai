import { useState } from "react";

import {
  Database,
  Search,
  Download,
  RefreshCw,
  FileSpreadsheet,
  CheckCircle2,
  AlertCircle,
  LoaderCircle,
  Sparkles,
  Table2,
  ExternalLink,
  HardDrive,
  Rows3,
  Columns3,
  X,
} from "lucide-react";

import {
  discoverDatasets,
  collectDataset,
} from "../services/api";

interface Dataset {
  name?: string;
  title?: string;
  dataset_name?: string;
  source?: string;
  description?: string;
  url?: string;
  local_path?: string;
  filename?: string;
  rows?: number;
  columns?: number;
  status?: string;
  ranking_score?: number;
  discovered_candidates?: number;
  inspection?: {
    rows?: number;
    columns?: number;
    missing_values?: number;
    duplicate_rows?: number;
    column_names?: string[];
  };
}

interface ApiResponse {
  success?: boolean;
  status?: string;
  message?: string;
  datasets?: Dataset[];
  results?: Dataset[];
  dataset?: Dataset;
  [key: string]: unknown;
}

function getDatasetName(dataset: Dataset): string {
  return (
    dataset.dataset_name ||
    dataset.name ||
    dataset.title ||
    dataset.filename ||
    "Unnamed Dataset"
  );
}

function normalizeDatasets(response: ApiResponse | Dataset[]): Dataset[] {
  if (Array.isArray(response)) {
    return response;
  }

  if (Array.isArray(response.datasets)) {
    return response.datasets;
  }

  if (Array.isArray(response.results)) {
    return response.results;
  }

  return [];
}

function DatasetExplorer() {
  const [prompt, setPrompt] = useState("");
  const [datasets, setDatasets] = useState<Dataset[]>([]);

  const [loading, setLoading] = useState(false);
  const [collecting, setCollecting] = useState(false);

  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  const [collectedDataset, setCollectedDataset] =
    useState<Dataset | null>(null);

  const [selectedDataset, setSelectedDataset] =
    useState<Dataset | null>(null);

  const handleDiscover = async () => {
    if (prompt.trim().length < 5) {
      setError("Please enter a meaningful dataset description.");
      return;
    }

    setLoading(true);
    setError("");
    setMessage("");
    setDatasets([]);
    setCollectedDataset(null);
    setSelectedDataset(null);

    try {
      const response = await discoverDatasets(
        prompt.trim()
      );

      const normalizedResponse = response as ApiResponse | Dataset[];

      const found = normalizeDatasets(normalizedResponse);

      setDatasets(found);

      if (found.length === 0) {
        setMessage(
          !Array.isArray(normalizedResponse)
            ? normalizedResponse.message ||
                "No relevant datasets were found."
            : "No relevant datasets were found."
        );
      } else {
        setMessage(
          `Successfully discovered ${found.length} dataset(s).`
        );
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Dataset discovery failed."
      );
    } finally {
      setLoading(false);
    }
  };

  const handleCollect = async () => {
    if (prompt.trim().length < 5) {
      setError("Enter a dataset description before collecting.");
      return;
    }

    setCollecting(true);
    setError("");
    setMessage("");

    try {
      const response = await collectDataset(
        prompt.trim()
      );

      const result = response as ApiResponse;

      if (
        result.status &&
        !["success", "completed"].includes(
          result.status.toLowerCase()
        )
      ) {
        throw new Error(
          result.message || "Dataset collection failed."
        );
      }

      if (result.success === false) {
        throw new Error(
          result.message || "Dataset collection failed."
        );
      }

      const dataset =
        result.dataset ||
        (result as Dataset);

      setCollectedDataset(dataset);

      setMessage(
        result.message ||
          "Dataset collected successfully."
      );

      // Refresh discovered dataset information after collection.
      if (dataset && typeof dataset === "object") {
        setDatasets((previous) => {
          const name = getDatasetName(dataset);

          const exists = previous.some(
            (item) => getDatasetName(item) === name
          );

          return exists ? previous : [dataset, ...previous];
        });
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Dataset collection failed."
      );
    } finally {
      setCollecting(false);
    }
  };

  const clearMessages = () => {
    setError("");
    setMessage("");
  };

  return (
    <div className="dataset-page">

      {/* Header */}

      <div className="dataset-header">
        <div>
          <span className="dataset-eyebrow">
            DATA MANAGEMENT
          </span>

          <h1>Dataset Explorer</h1>

          <p>
            Discover, collect and manage datasets for
            automated data science.
          </p>
        </div>

        <div className="dataset-header-icon">
          <Database size={30} />
        </div>
      </div>

      {/* AI Discovery */}

      <section className="dataset-search-card">

        <div className="dataset-section-title">
          <Sparkles size={20} />
          <h2>AI Dataset Discovery</h2>
        </div>

        <p>
          Describe the dataset you need. AI will search
          available dataset sources for relevant data.
        </p>

        <textarea
          value={prompt}
          onChange={(event) => {
            setPrompt(event.target.value);
            clearMessages();
          }}
          placeholder="Example: Find student academic performance datasets containing marks, attendance and study hours..."
          rows={4}
          disabled={loading || collecting}
        />

        <div className="dataset-actions">

          <button
            className="dataset-primary-btn"
            onClick={handleDiscover}
            disabled={loading || collecting}
          >
            {loading ? (
              <LoaderCircle
                className="dataset-spin"
                size={18}
              />
            ) : (
              <Search size={18} />
            )}

            {loading
              ? "Discovering..."
              : "Discover Datasets"}
          </button>

          <button
            className="dataset-secondary-btn"
            onClick={handleCollect}
            disabled={
              collecting ||
              loading ||
              prompt.trim().length < 5
            }
          >
            {collecting ? (
              <LoaderCircle
                className="dataset-spin"
                size={18}
              />
            ) : (
              <Download size={18} />
            )}

            {collecting
              ? "Collecting..."
              : "Collect Dataset"}
          </button>

        </div>
      </section>

      {/* Error */}

      {error && (
        <div className="dataset-alert dataset-error">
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

      {/* Success */}

      {message && (
        <div className="dataset-alert dataset-success">
          <CheckCircle2 size={19} />

          <span>{message}</span>

          <button
            onClick={() => setMessage("")}
            aria-label="Dismiss message"
          >
            <X size={16} />
          </button>
        </div>
      )}

      {/* Collection Result */}

      {collectedDataset && (
        <section className="dataset-collected-card">

          <CheckCircle2 size={25} />

          <div className="dataset-collected-content">

            <h3>Dataset Collection Successful</h3>

            <p>
              {getDatasetName(collectedDataset)}
            </p>

            {collectedDataset.source && (
              <small>
                Source: {collectedDataset.source}
              </small>
            )}

            {collectedDataset.filename && (
              <small>
                Filename: {collectedDataset.filename}
              </small>
            )}

            {collectedDataset.local_path && (
              <small>
                Location: {collectedDataset.local_path}
              </small>
            )}

          </div>
        </section>
      )}

      {/* Dataset Results */}

      <section className="dataset-results-section">

        <div className="dataset-results-heading">

          <div>
            <h2>Discovered Datasets</h2>

            <p>
              {datasets.length} dataset(s) found
            </p>
          </div>

          <button
            className="dataset-refresh-btn"
            onClick={handleDiscover}
            disabled={
              loading ||
              collecting ||
              prompt.trim().length < 5
            }
          >
            <RefreshCw
              size={16}
              className={loading ? "dataset-spin" : ""}
            />

            Refresh
          </button>

        </div>

        {/* Loading */}

        {loading ? (
          <div className="dataset-empty">

            <LoaderCircle
              size={32}
              className="dataset-spin"
            />

            <p>
              Searching available dataset sources...
            </p>

          </div>

        ) : datasets.length === 0 ? (

          /* Empty State */

          <div className="dataset-empty">

            <FileSpreadsheet size={42} />

            <h3>No datasets to display</h3>

            <p>
              Enter a prompt above to discover relevant datasets.
            </p>

          </div>

        ) : (

          /* Dataset Cards */

          <div className="dataset-grid">

            {datasets.map((dataset, index) => {

              const name = getDatasetName(dataset);

              const rows =
                dataset.inspection?.rows ??
                dataset.rows;

              const columns =
                dataset.inspection?.columns ??
                dataset.columns;

              return (
                <article
                  className="dataset-card"
                  key={
                    dataset.url ||
                    dataset.local_path ||
                    `${name}-${index}`
                  }
                >

                  <div className="dataset-card-top">

                    <div className="dataset-file-icon">
                      <Table2 size={23} />
                    </div>

                    <span className="dataset-source">
                      {dataset.source || "External source"}
                    </span>

                  </div>

                  <h3>{name}</h3>

                  <p>
                    {dataset.description ||
                      "Dataset discovered by the AI search engine."}
                  </p>

                  <div className="dataset-card-footer">

                    {rows !== undefined && (
                      <span>
                        <Rows3 size={14} />
                        {rows} rows
                      </span>
                    )}

                    {columns !== undefined && (
                      <span>
                        <Columns3 size={14} />
                        {columns} columns
                      </span>
                    )}

                    <span>
                      {dataset.status || "Discovered"}
                    </span>

                  </div>

                  {dataset.ranking_score !== undefined && (
                    <div className="dataset-ranking">
                      Ranking score:{" "}
                      <strong>
                        {dataset.ranking_score}
                      </strong>
                    </div>
                  )}

                  <div className="dataset-card-actions">

                    <button
                      className="dataset-link"
                      onClick={() =>
                        setSelectedDataset(dataset)
                      }
                    >
                      View details
                    </button>

                    {dataset.url && (
                      <a
                        href={dataset.url}
                        target="_blank"
                        rel="noreferrer"
                        className="dataset-link"
                      >
                        View source
                        <ExternalLink size={14} />
                      </a>
                    )}

                  </div>

                </article>
              );
            })}

          </div>
        )}

      </section>

      {/* Dataset Details Modal */}

      {selectedDataset && (

        <div
          className="dataset-modal-overlay"
          onClick={() => setSelectedDataset(null)}
        >

          <div
            className="dataset-modal"
            onClick={(event) => event.stopPropagation()}
          >

            <div className="dataset-modal-header">

              <div>
                <span className="dataset-eyebrow">
                  DATASET INFORMATION
                </span>

                <h2>
                  {getDatasetName(selectedDataset)}
                </h2>
              </div>

              <button
                onClick={() => setSelectedDataset(null)}
                aria-label="Close dataset details"
              >
                <X size={20} />
              </button>

            </div>

            <div className="dataset-detail-list">

              <div>
                <Database size={17} />
                <span>Source</span>
                <strong>
                  {selectedDataset.source || "Not available"}
                </strong>
              </div>

              <div>
                <Rows3 size={17} />
                <span>Rows</span>
                <strong>
                  {selectedDataset.inspection?.rows ??
                    selectedDataset.rows ??
                    "Not available"}
                </strong>
              </div>

              <div>
                <Columns3 size={17} />
                <span>Columns</span>
                <strong>
                  {selectedDataset.inspection?.columns ??
                    selectedDataset.columns ??
                    "Not available"}
                </strong>
              </div>

              <div>
                <HardDrive size={17} />
                <span>Filename</span>
                <strong>
                  {selectedDataset.filename || "Not available"}
                </strong>
              </div>

              <div>
                <CheckCircle2 size={17} />
                <span>Status</span>
                <strong>
                  {selectedDataset.status || "Discovered"}
                </strong>
              </div>

            </div>

            {selectedDataset.description && (
              <div className="dataset-detail-description">
                <h3>Description</h3>
                <p>{selectedDataset.description}</p>
              </div>
            )}

            {selectedDataset.inspection?.column_names && (
              <div className="dataset-detail-description">
                <h3>Available Columns</h3>

                <div className="dataset-column-tags">
                  {selectedDataset.inspection.column_names.map(
                    (column) => (
                      <span key={column}>
                        {column}
                      </span>
                    )
                  )}
                </div>
              </div>
            )}

            {selectedDataset.local_path && (
              <div className="dataset-detail-description">
                <h3>Local Path</h3>
                <p>{selectedDataset.local_path}</p>
              </div>
            )}

          </div>

        </div>
      )}

    </div>
  );
}

export default DatasetExplorer;