import { useState } from "react";

import {
  FileText,
  Download,
  FileBarChart,
  CheckCircle2,
  AlertCircle,
  LoaderCircle,
  Sparkles,
  RefreshCw,
  Database,
  BarChart3,
  BrainCircuit,
  Settings2,
} from "lucide-react";

import {
  generateReport,
  downloadReport,
  type ReportResponse,
} from "../services/api";


export default function Reports() {

  const [jobId, setJobId] = useState("");

  const [report, setReport] =
    useState<ReportResponse | null>(null);

  const [generating, setGenerating] = useState(false);

  const [downloading, setDownloading] = useState(false);

  const [error, setError] = useState("");

  const [success, setSuccess] = useState("");


  /* =========================================
     GENERATE REPORT
  ========================================= */

  const handleGenerate = async () => {

    const workflowId = jobId.trim();

    if (!workflowId) {
      setError("Please enter a completed workflow ID.");
      return;
    }

    if (generating || downloading) {
      return;
    }

    setGenerating(true);

    setError("");

    setSuccess("");

    setReport(null);

    try {

      const result = await generateReport(workflowId);

      if (!result || !result.filename) {
        throw new Error(
          "Report generation completed, but no report filename was returned."
        );
      }

      setReport(result);

      setSuccess(
        "Your PDF report has been generated successfully."
      );

    } catch (err) {

      setError(
        err instanceof Error
          ? err.message
          : "Unable to generate report."
      );

    } finally {

      setGenerating(false);

    }

  };


  /* =========================================
     DOWNLOAD REPORT
  ========================================= */

  const handleDownload = async () => {

    if (!report?.filename) {
      setError("No generated report is available.");
      return;
    }

    if (downloading) {
      return;
    }

    setDownloading(true);

    setError("");

    try {

      await downloadReport(report.filename);

      setSuccess("Report download started successfully.");

    } catch (err) {

      setError(
        err instanceof Error
          ? err.message
          : "Unable to download report."
      );

    } finally {

      setDownloading(false);

    }

  };


  /* =========================================
     RESET REPORT
  ========================================= */

  const handleReset = () => {

    setJobId("");

    setReport(null);

    setError("");

    setSuccess("");

  };


  /* =========================================
     MAIN UI
  ========================================= */

  return (

    <div className="reports-page">

      {/* HEADER */}

      <div className="reports-header">

        <div>

          <div className="reports-eyebrow">

            <Sparkles size={15} />

            AUTOMATED REPORTING

          </div>

          <h1>Reports</h1>

          <p>
            Generate professional PDF reports from your
            automated data science workflows.
          </p>

        </div>

        <div className="reports-header-icon">

          <FileBarChart size={35} />

        </div>

      </div>


      {/* REPORT GENERATOR */}

      <div className="reports-generator">

        <div className="reports-card-heading">

          <div className="reports-icon">

            <FileText size={23} />

          </div>

          <div>

            <h2>Generate Analysis Report</h2>

            <p>
              Enter your completed workflow ID to generate
              a detailed PDF report.
            </p>

          </div>

        </div>


        {/* INPUT FORM */}

        <div className="reports-form">

          <label htmlFor="workflow-id">
            Workflow ID
          </label>

          <input
            id="workflow-id"
            type="text"
            placeholder="Enter your completed workflow ID"
            value={jobId}
            onChange={(event) => {

              setJobId(event.target.value);

              setError("");

              setSuccess("");

              setReport(null);

            }}
            disabled={generating || downloading}
          />

          <button
            className="reports-generate-button"
            onClick={handleGenerate}
            disabled={
              generating ||
              downloading ||
              !jobId.trim()
            }
          >

            {generating ? (

              <>
                <LoaderCircle
                  className="reports-spin"
                  size={18}
                />

                Generating Report...

              </>

            ) : (

              <>
                <FileText size={18} />

                Generate PDF Report

              </>

            )}

          </button>

        </div>


        {/* GENERATING STATUS */}

        {generating && (

          <div className="reports-error">

            <LoaderCircle
              size={19}
              className="reports-spin"
            />

            <span>
              Analysing workflow results and generating your PDF report.
              Please wait...
            </span>

          </div>

        )}


        {/* ERROR */}

        {error && (

          <div className="reports-error">

            <AlertCircle size={19} />

            <span>{error}</span>

          </div>

        )}


        {/* SUCCESS MESSAGE */}

        {success && report && (

          <div className="reports-success">

            <div className="reports-success-icon">

              <CheckCircle2 size={25} />

            </div>

            <div className="reports-success-content">

              <h3>
                Report generated successfully!
              </h3>

              <p>
                {report.filename}
              </p>

              <div className="reports-success-actions">

                <button
                  onClick={handleDownload}
                  disabled={downloading}
                  className="reports-download-button"
                >

                  {downloading ? (

                    <>
                      <LoaderCircle
                        size={17}
                        className="reports-spin"
                      />

                      Downloading...

                    </>

                  ) : (

                    <>
                      <Download size={17} />

                      Download PDF

                    </>

                  )}

                </button>


                <button
                  onClick={handleReset}
                  className="reports-reset-button"
                  disabled={downloading}
                >

                  <RefreshCw size={16} />

                  New Report

                </button>

              </div>

            </div>

          </div>

        )}

      </div>


      {/* REPORT CONTENT */}

      <div className="reports-section">

        <h2>What's included in your report?</h2>

        <p>
          Your PDF contains information collected during
          the completed workflow.
        </p>


        <div className="reports-grid">

          <ReportItem
            icon={<Database size={25} />}
            title="Dataset Overview"
            description="Dataset information, dimensions, column details and source."
          />

          <ReportItem
            icon={<BarChart3 size={25} />}
            title="Exploratory Analysis"
            description="Statistical summaries, missing values, correlations and insights."
          />

          <ReportItem
            icon={<Settings2 size={25} />}
            title="Feature Engineering"
            description="Target column, problem type, selected features and preprocessing."
          />

          <ReportItem
            icon={<BrainCircuit size={25} />}
            title="Model Performance"
            description="Trained models, best model and available evaluation metrics."
          />

        </div>

      </div>

    </div>

  );

}


/* =========================================
   REPORT INFORMATION CARD
========================================= */

interface ReportItemProps {
  icon: React.ReactNode;
  title: string;
  description: string;
}

function ReportItem({
  icon,
  title,
  description,
}: ReportItemProps) {

  return (

    <div className="reports-info-card">

      <div className="reports-info-icon">

        {icon}

      </div>

      <h3>{title}</h3>

      <p>{description}</p>

    </div>

  );

}