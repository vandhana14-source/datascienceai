import { useCallback, useEffect, useState } from "react";

import {
  BrainCircuit,
  Upload,
  Download,
  RefreshCw,
  Play,
  Clock,
  CheckCircle2,
  AlertCircle,
  LoaderCircle,
  FileSpreadsheet,
  X,
  History,
  Target,
  Database,
} from "lucide-react";

import {
  getModels,
  getModelFeatures,
  generatePredictionRequest,
  getPredictionHistoryRecords,
  getPredictionCSVURL,
  type TrainedModel,
  type PredictionResult,
  type PredictionHistoryRecord,
} from "../services/api";


/* =========================================
   CSV PARSER
========================================= */

function parseCSV(text: string): Record<string, string>[] {

  const rows: string[][] = [];

  let row: string[] = [];
  let value = "";
  let insideQuotes = false;

  for (let index = 0; index < text.length; index++) {

    const character = text[index];

    if (character === '"') {

      if (insideQuotes && text[index + 1] === '"') {
        value += '"';
        index++;
      } else {
        insideQuotes = !insideQuotes;
      }

    } else if (character === "," && !insideQuotes) {

      row.push(value);
      value = "";

    } else if (
      (character === "\n" || character === "\r") &&
      !insideQuotes
    ) {

      if (character === "\r" && text[index + 1] === "\n") {
        index++;
      }

      row.push(value);

      if (row.some(cell => cell.trim() !== "")) {
        rows.push(row);
      }

      row = [];
      value = "";

    } else {

      value += character;

    }

  }

  if (insideQuotes) {
    throw new Error("CSV contains an unclosed quoted value.");
  }

  row.push(value);

  if (row.some(cell => cell.trim() !== "")) {
    rows.push(row);
  }

  if (rows.length < 2) {
    throw new Error(
      "CSV must contain a header and at least one data row."
    );
  }

  const headers = rows[0].map(header => header.trim());

  if (headers.some(header => !header)) {
    throw new Error("CSV contains an empty column name.");
  }

  if (new Set(headers).size !== headers.length) {
    throw new Error("CSV contains duplicate column names.");
  }

  return rows.slice(1).map((cells, index) => {

    if (cells.length !== headers.length) {
      throw new Error(
        `CSV row ${index + 2} has an incorrect number of columns.`
      );
    }

    const record: Record<string, string> = {};

    headers.forEach((header, columnIndex) => {
      record[header] = cells[columnIndex].trim();
    });

    return record;

  });

}


/* =========================================
   VALUE FORMATTER
========================================= */

function displayValue(value: unknown): string {

  if (value === null || value === undefined) {
    return "N/A";
  }

  if (typeof value === "number") {
    return Number.isFinite(value)
      ? value.toFixed(4)
      : "N/A";
  }

  if (typeof value === "object") {
    return JSON.stringify(value);
  }

  return String(value);

}


/* =========================================
   PREDICTIONS PAGE
========================================= */

function Predictions() {

  const [models, setModels] = useState<TrainedModel[]>([]);

  const [selectedModel, setSelectedModel] =
    useState<TrainedModel | null>(null);

  const [features, setFeatures] = useState<string[]>([]);

  const [inputValues, setInputValues] =
    useState<Record<string, string>>({});

  const [history, setHistory] =
    useState<PredictionHistoryRecord[]>([]);

  const [results, setResults] =
    useState<PredictionResult[]>([]);

  const [csvFile, setCsvFile] = useState<File | null>(null);

  const [loading, setLoading] = useState(true);

  const [featureLoading, setFeatureLoading] = useState(false);

  const [predicting, setPredicting] = useState(false);

  const [error, setError] = useState("");

  const [success, setSuccess] = useState("");

  const [activeTab, setActiveTab] =
    useState<"single" | "batch" | "history">("single");

  const [downloadFile, setDownloadFile] = useState("");


  /* =========================================
     LOAD MODELS AND HISTORY
  ========================================= */

  const loadPage = useCallback(async () => {

    setLoading(true);
    setError("");

    try {

      const [modelResponse, historyResponse] =
        await Promise.all([
          getModels(),
          getPredictionHistoryRecords()
        ]);

      const receivedModels = Array.isArray(modelResponse.models)
        ? modelResponse.models
        : [];

      // Avoid duplicate model entries.
      const uniqueModels = Array.from(
        new Map(
          receivedModels.map(model => [
            model.model_filename,
            model
          ])
        ).values()
      );

      setModels(uniqueModels);

      setHistory(
        Array.isArray(historyResponse.history)
          ? historyResponse.history
          : []
      );

    } catch (err) {

      setError(
        err instanceof Error
          ? err.message
          : "Could not load prediction information."
      );

    } finally {

      setLoading(false);

    }

  }, []);


  useEffect(() => {
    loadPage();
  }, [loadPage]);


  /* =========================================
     REFRESH HISTORY
  ========================================= */

  const refreshHistory = async () => {

    try {

      const response = await getPredictionHistoryRecords();

      setHistory(
        Array.isArray(response.history)
          ? response.history
          : []
      );

    } catch (err) {

      console.error("History refresh failed:", err);

    }

  };


  /* =========================================
     SELECT MODEL
  ========================================= */

  const selectModel = async (filename: string) => {

    const model = models.find(
      item => item.model_filename === filename
    );

    if (!model) {

      setSelectedModel(null);
      setFeatures([]);
      setInputValues({});

      return;

    }

    setSelectedModel(model);

    setFeatures([]);

    setInputValues({});

    setResults([]);

    setCsvFile(null);

    setError("");

    setSuccess("");

    setDownloadFile("");

    setFeatureLoading(true);

    try {

      const response = await getModelFeatures(filename);

      const modelFeatures = Array.isArray(response.features)
        ? response.features
        : [];

      if (modelFeatures.length === 0) {
        throw new Error(
          "No input features were returned for this model."
        );
      }

      setFeatures(modelFeatures);

      const initialValues: Record<string, string> = {};

      modelFeatures.forEach(feature => {
        initialValues[feature] = "";
      });

      setInputValues(initialValues);

    } catch (err) {

      setError(
        err instanceof Error
          ? err.message
          : "Could not retrieve model features."
      );

    } finally {

      setFeatureLoading(false);

    }

  };


  /* =========================================
     UPDATE INPUT
  ========================================= */

  const updateInput = (
    feature: string,
    value: string
  ) => {

    setInputValues(previous => ({
      ...previous,
      [feature]: value
    }));

  };


  /* =========================================
     CONVERT INPUT VALUES
  ========================================= */

  const convertInputValues = (
    values: Record<string, string>
  ): Record<string, unknown> => {

    const converted: Record<string, unknown> = {};

    features.forEach(feature => {

      const value = values[feature];

      if (
        value === undefined ||
        value.trim() === ""
      ) {

        throw new Error(
          `Please enter a value for ${feature}.`
        );

      }

      const trimmed = value.trim();

      const numeric = Number(trimmed);

      converted[feature] =
        Number.isFinite(numeric)
          ? numeric
          : trimmed;

    });

    return converted;

  };


  /* =========================================
     GENERATE SINGLE PREDICTION
  ========================================= */

  const runSinglePrediction = async () => {

    if (!selectedModel) {
      setError("Please select a trained model.");
      return;
    }

    if (features.length === 0) {
      setError("Model features are not available.");
      return;
    }

    setPredicting(true);

    setError("");

    setSuccess("");

    setResults([]);

    setDownloadFile("");

    try {

      const data = convertInputValues(inputValues);

      const response = await generatePredictionRequest(
        selectedModel.model_path,
        data
      );

      const predictionResults = Array.isArray(response.results)
        ? response.results
        : [];

      setResults(predictionResults);

      setDownloadFile(
        response.download_file
          ? response.download_file.split(/[\\/]/).pop() || ""
          : ""
      );

      setSuccess(
        `${response.total_predictions} prediction(s) generated successfully.`
      );

      await refreshHistory();

    } catch (err) {

      setError(
        err instanceof Error
          ? err.message
          : "Prediction failed."
      );

    } finally {

      setPredicting(false);

    }

  };


  /* =========================================
     GENERATE BATCH PREDICTION
  ========================================= */

  const runBatchPrediction = async () => {

    if (!selectedModel) {
      setError("Please select a trained model.");
      return;
    }

    if (!csvFile) {
      setError("Please select a CSV file.");
      return;
    }

    if (features.length === 0) {
      setError("Model features are not available.");
      return;
    }

    setPredicting(true);

    setError("");

    setSuccess("");

    setResults([]);

    setDownloadFile("");

    try {

      if (!csvFile.name.toLowerCase().endsWith(".csv")) {
        throw new Error("Please upload a valid CSV file.");
      }

      const text = await csvFile.text();

      const data = parseCSV(text);

      // Validate required model columns.
      const csvHeaders = Object.keys(data[0]);

      const missingFeatures = features.filter(
        feature => !csvHeaders.includes(feature)
      );

      if (missingFeatures.length > 0) {

        throw new Error(
          `Missing CSV columns: ${missingFeatures.join(", ")}`
        );

      }

      // Only send the columns required by the model.
      const predictionData = data.map(record => {

        const selectedFeatures: Record<string, unknown> = {};

        features.forEach(feature => {

          const value = record[feature];

          if (value === undefined || value.trim() === "") {
            throw new Error(
              `CSV contains an empty value for ${feature}.`
            );
          }

          const numeric = Number(value);

          selectedFeatures[feature] =
            Number.isFinite(numeric)
              ? numeric
              : value;

        });

        return selectedFeatures;

      });

      const response = await generatePredictionRequest(
        selectedModel.model_path,
        predictionData
      );

      const predictionResults = Array.isArray(response.results)
        ? response.results
        : [];

      setResults(predictionResults);

      setDownloadFile(
        response.download_file
          ? response.download_file.split(/[\\/]/).pop() || ""
          : ""
      );

      setSuccess(
        `${response.total_predictions} batch prediction(s) generated successfully.`
      );

      await refreshHistory();

    } catch (err) {

      setError(
        err instanceof Error
          ? err.message
          : "Batch prediction failed."
      );

    } finally {

      setPredicting(false);

    }

  };


  /* =========================================
     DOWNLOAD PREDICTION CSV
  ========================================= */

  const downloadResults = (filename: string) => {

    if (!filename) {
      setError("Prediction download filename is unavailable.");
      return;
    }

    const link = document.createElement("a");

    link.href = getPredictionCSVURL(filename);

    link.download = filename;

    document.body.appendChild(link);

    link.click();

    link.remove();

  };


  /* =========================================
     SUMMARY STATISTICS
  ========================================= */

  const totalPredictions = history.reduce(
    (total, item) =>
      total + Number(item.input_rows || 0),
    0
  );


  /* =========================================
     LOADING SCREEN
  ========================================= */

  if (loading) {

    return (

      <div className="prediction-loading">

        <LoaderCircle
          className="prediction-spin"
          size={35}
        />

        <p>Loading prediction workspace...</p>

      </div>

    );

  }


  /* =========================================
     MAIN UI
  ========================================= */

  return (

    <div className="predictions-page">

      {/* HEADER */}

      <div className="predictions-header">

        <div>

          <span className="prediction-eyebrow">
            MACHINE LEARNING
          </span>

          <h1>Predictions</h1>

          <p>
            Generate predictions using your trained
            machine learning models.
          </p>

        </div>

        <button
          className="prediction-refresh"
          onClick={loadPage}
          disabled={loading || predicting}
        >

          {loading ? (
            <LoaderCircle
              size={17}
              className="prediction-spin"
            />
          ) : (
            <RefreshCw size={17} />
          )}

          Refresh

        </button>

      </div>


      {/* SUMMARY */}

      <div className="prediction-summary">

        <div className="prediction-stat">

          <BrainCircuit size={22} />

          <div>

            <span>Available Models</span>

            <strong>{models.length}</strong>

          </div>

        </div>

        <div className="prediction-stat">

          <Target size={22} />

          <div>

            <span>Prediction Sessions</span>

            <strong>{history.length}</strong>

          </div>

        </div>

        <div className="prediction-stat">

          <Database size={22} />

          <div>

            <span>Total Predictions</span>

            <strong>{totalPredictions}</strong>

          </div>

        </div>

      </div>


      {/* ERROR */}

      {error && (

        <div className="prediction-alert error">

          <AlertCircle size={18} />

          <span>{error}</span>

          <button
            onClick={() => setError("")}
            aria-label="Dismiss error"
          >

            <X size={16} />

          </button>

        </div>

      )}


      {/* SUCCESS */}

      {success && (

        <div className="prediction-alert success">

          <CheckCircle2 size={18} />

          {success}

        </div>

      )}


      {/* WORKSPACE */}

      <div className="prediction-workspace">

        {/* TABS */}

        <div className="prediction-tabs">

          <button
            className={
              activeTab === "single" ? "active" : ""
            }
            onClick={() => setActiveTab("single")}
          >

            <Target size={17} />

            Single Prediction

          </button>

          <button
            className={
              activeTab === "batch" ? "active" : ""
            }
            onClick={() => setActiveTab("batch")}
          >

            <FileSpreadsheet size={17} />

            Batch Prediction

          </button>

          <button
            className={
              activeTab === "history" ? "active" : ""
            }
            onClick={() => setActiveTab("history")}
          >

            <History size={17} />

            History

          </button>

        </div>


        {/* =================================
            SINGLE PREDICTION
        ================================= */}

        {activeTab === "single" && (

          <div className="prediction-content">

            <h2>Generate Single Prediction</h2>

            <p>
              Select a trained model and provide its
              required feature values.
            </p>

            <label className="prediction-label">
              Select Trained Model
            </label>

            <select
              value={selectedModel?.model_filename || ""}
              onChange={event =>
                selectModel(event.target.value)
              }
              disabled={featureLoading || predicting}
            >

              <option value="">
                Choose a model
              </option>

              {models.map(model => (

                <option
                  key={model.model_filename}
                  value={model.model_filename}
                >

                  {model.model_name} — {model.problem_type}

                </option>

              ))}

            </select>


            {featureLoading && (

              <p className="prediction-loading-inline">

                <LoaderCircle
                  size={16}
                  className="prediction-spin"
                />

                Loading required features...

              </p>

            )}


            {features.length > 0 && (

              <>

                <div className="prediction-feature-grid">

                  {features.map(feature => (

                    <div
                      className="prediction-field"
                      key={feature}
                    >

                      <label>{feature}</label>

                      <input
                        type="text"
                        value={inputValues[feature] || ""}
                        onChange={event =>
                          updateInput(
                            feature,
                            event.target.value
                          )
                        }
                        placeholder={`Enter ${feature}`}
                        disabled={predicting}
                      />

                    </div>

                  ))}

                </div>


                <button
                  className="prediction-primary-button"
                  onClick={runSinglePrediction}
                  disabled={predicting || featureLoading}
                >

                  {predicting ? (

                    <LoaderCircle
                      className="prediction-spin"
                      size={18}
                    />

                  ) : (

                    <Play size={18} />

                  )}

                  Generate Prediction

                </button>

              </>

            )}

          </div>

        )}


        {/* =================================
            BATCH PREDICTION
        ================================= */}

        {activeTab === "batch" && (

          <div className="prediction-content">

            <h2>Generate Batch Predictions</h2>

            <p>
              Upload a CSV containing the input columns
              required by your model.
            </p>


            <label className="prediction-label">
              Select Trained Model
            </label>

            <select
              value={selectedModel?.model_filename || ""}
              onChange={event =>
                selectModel(event.target.value)
              }
              disabled={featureLoading || predicting}
            >

              <option value="">
                Choose a model
              </option>

              {models.map(model => (

                <option
                  key={model.model_filename}
                  value={model.model_filename}
                >

                  {model.model_name} — {model.problem_type}

                </option>

              ))}

            </select>


            {featureLoading && (

              <p className="prediction-loading-inline">

                <LoaderCircle
                  size={16}
                  className="prediction-spin"
                />

                Loading required features...

              </p>

            )}


            {features.length > 0 && (

              <div className="prediction-required-features">

                <strong>Required columns:</strong>

                <div>

                  {features.map(feature => (

                    <span key={feature}>
                      {feature}
                    </span>

                  ))}

                </div>

              </div>

            )}


            <label className="prediction-upload">

              <Upload size={30} />

              <strong>
                {csvFile
                  ? csvFile.name
                  : "Upload prediction CSV"}
              </strong>

              <span>
                Select a CSV containing your model input features.
              </span>

              <input
                type="file"
                accept=".csv,text/csv"
                onChange={event => {

                  setCsvFile(
                    event.target.files?.[0] || null
                  );

                  setError("");

                  setSuccess("");

                  setResults([]);

                  setDownloadFile("");

                }}
                disabled={predicting}
              />

            </label>


            <button
              className="prediction-primary-button"
              onClick={runBatchPrediction}
              disabled={
                predicting ||
                !csvFile ||
                !selectedModel ||
                features.length === 0
              }
            >

              {predicting ? (

                <LoaderCircle
                  className="prediction-spin"
                  size={18}
                />

              ) : (

                <Play size={18} />

              )}

              Run Batch Prediction

            </button>

          </div>

        )}


        {/* =================================
            PREDICTION HISTORY
        ================================= */}

        {activeTab === "history" && (

          <div className="prediction-content">

            <h2>Prediction History</h2>

            <p>
              Previously generated prediction sessions.
            </p>


            {history.length === 0 ? (

              <div className="prediction-no-history">

                <Clock size={35} />

                <h3>No prediction history</h3>

                <p>
                  Your completed prediction sessions
                  will appear here.
                </p>

              </div>

            ) : (

              <div className="prediction-history-list">

                {history
                  .slice()
                  .reverse()
                  .map((item, index) => (

                    <div
                      className="prediction-history-item"
                      key={
                        item.prediction_id ||
                        `${item.timestamp}-${index}`
                      }
                    >

                      <div className="prediction-history-icon">

                        <CheckCircle2 size={20} />

                      </div>

                      <div className="prediction-history-info">

                        <strong>

                          {item.prediction_type === "batch"
                            ? "Batch Prediction"
                            : "Single Prediction"}

                        </strong>

                        <span>
                          {item.input_rows} input rows
                        </span>

                        <small>
                          {item.timestamp
                            ? new Date(
                                item.timestamp
                              ).toLocaleString()
                            : "Date unavailable"}
                        </small>

                      </div>

                      <button
                        onClick={() =>
                          downloadResults(item.output_file)
                        }
                        disabled={!item.output_file}
                      >

                        <Download size={16} />

                        CSV

                      </button>

                    </div>

                  ))}

              </div>

            )}

          </div>

        )}

      </div>


      {/* =================================
          PREDICTION RESULTS
      ================================= */}

      {results.length > 0 && (

        <div className="prediction-results">

          <div className="prediction-results-header">

            <div>

              <span className="prediction-eyebrow">
                COMPLETED
              </span>

              <h2>Prediction Results</h2>

              <p>
                {results.length} prediction results generated.
              </p>

            </div>


            {downloadFile && (

              <button
                className="prediction-download-button"
                onClick={() =>
                  downloadResults(downloadFile)
                }
              >

                <Download size={17} />

                Download CSV

              </button>

            )}

          </div>


          <div className="prediction-table-wrapper">

            <table className="prediction-table">

              <thead>

                <tr>

                  {Object.keys(results[0]).map(key => (

                    <th key={key}>
                      {key}
                    </th>

                  ))}

                </tr>

              </thead>


              <tbody>

                {results.slice(0, 100).map(
                  (result, index) => (

                    <tr
                      key={`${result.prediction_id ?? "result"}-${index}`}
                    >

                      {Object.keys(results[0]).map(key => (

                        <td key={key}>
                          {displayValue(result[key])}
                        </td>

                      ))}

                    </tr>

                  )
                )}

              </tbody>

            </table>

          </div>


          {results.length > 100 && (

            <p className="prediction-table-note">

              Showing the first 100 results.
              Download the CSV to view all results.

            </p>

          )}

        </div>

      )}

    </div>

  );

}

export default Predictions;