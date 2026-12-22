import { useCallback, useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import {
    ArrowLeft,
    RefreshCw,
    Database,
    Rows3,
    Columns3,
    BrainCircuit,
    ChartNoAxesCombined,
    FileText,
    Download,
    CheckCircle2,
    AlertCircle,
    LoaderCircle,
    Layers3,
    Target,
    Trophy,
} from "lucide-react";

import {
    getProjectDashboard,
    downloadReport,
    type ProjectDashboardResponse,
} from "../services/api";

import "../styles.css";

function MetricCard({
    title,
    value,
    subtitle,
    icon: Icon,
}: {
    title: string;
    value: string | number;
    subtitle?: string;
    icon: any;
}) {
    return (
        <div className="card p-5 rounded-xl border shadow-sm">
            <div className="flex items-center justify-between">
                <p className="text-sm opacity-70">{title}</p>
                <Icon size={22} />
            </div>

            <h2 className="text-2xl font-bold mt-3">
                {value}
            </h2>

            {subtitle && (
                <p className="text-xs opacity-60 mt-1">
                    {subtitle}
                </p>
            )}
        </div>
    );
}

export default function ProjectDashboard() {
    const { jobId } = useParams<{ jobId: string }>();
    const navigate = useNavigate();

    const [dashboard, setDashboard] =
        useState<ProjectDashboardResponse | null>(null);

    const [loading, setLoading] = useState(true);
    const [error, setError] = useState("");

    const loadDashboard = useCallback(async () => {
        if (!jobId) {
            setError("Project ID is missing.");
            setLoading(false);
            return;
        }

        try {
            setLoading(true);
            setError("");

            const result = await getProjectDashboard(jobId);

            setDashboard(result);
        } catch (err) {
            setError(
                err instanceof Error
                    ? err.message
                    : "Unable to load project dashboard."
            );
        } finally {
            setLoading(false);
        }
    }, [jobId]);

    useEffect(() => {
        void loadDashboard();
    }, [loadDashboard]);

    if (loading) {
        return (
            <div className="flex flex-col items-center justify-center min-h-[60vh] gap-3">
                <LoaderCircle className="animate-spin" size={38} />
                <p>Loading project dashboard...</p>
            </div>
        );
    }

    if (error || !dashboard) {
        return (
            <div className="p-8">
                <button
                    onClick={() => navigate("/projects")}
                    className="flex items-center gap-2 mb-6"
                >
                    <ArrowLeft size={18} />
                    Back to Projects
                </button>

                <div className="rounded-xl border p-6">
                    <AlertCircle className="mb-3" size={30} />
                    <h2 className="text-xl font-bold">
                        Dashboard unavailable
                    </h2>
                    <p className="mt-2">{error}</p>

                    <button
                        onClick={() => void loadDashboard()}
                        className="mt-4 px-4 py-2 rounded-lg border"
                    >
                        Retry
                    </button>
                </div>
            </div>
        );
    }

    const {
        project,
        dataset,
        preprocessing,
        eda,
        features,
        automl,
        evaluation,
        report,
        summary,
    } = dashboard;

    const bestModel =
        automl.best_model_details;

    const featureImportance =
        evaluation.feature_importance ||
        features.feature_importance ||
        [];

    const comparison =
        automl.model_comparison || [];

    const charts = eda.charts || [];

    const formatValue = (value: any): string => {
        if (value === null || value === undefined) {
            return "N/A";
        }

        if (typeof value === "number") {
            return Number.isInteger(value)
                ? value.toLocaleString()
                : value.toFixed(4);
        }

        return String(value);
    };

    return (
        <div className="p-4 md:p-7 space-y-7">

            {/* HEADER */}

            <div className="flex flex-wrap justify-between items-center gap-4">

                <div>
                    <button
                        onClick={() => navigate("/projects")}
                        className="flex items-center gap-2 text-sm opacity-70 mb-3"
                    >
                        <ArrowLeft size={18} />
                        Back to Projects
                    </button>

                    <h1 className="text-3xl font-bold">
                        Project Dashboard
                    </h1>

                    <p className="mt-2 opacity-70">
                        {project.prompt}
                    </p>
                </div>

                <div className="flex gap-2">

                    <button
                        onClick={() => void loadDashboard()}
                        className="flex items-center gap-2 border rounded-lg px-4 py-2"
                    >
                        <RefreshCw size={17} />
                        Refresh
                    </button>

                    {report.available && report.filename && (
                        <button
                            onClick={() =>
                                void downloadReport(report.filename!)
                            }
                            className="flex items-center gap-2 rounded-lg px-4 py-2 bg-indigo-600 text-white"
                        >
                            <Download size={17} />
                            PDF Report
                        </button>
                    )}

                </div>
            </div>

            {/* PROJECT STATUS */}

            <div className="rounded-xl border p-5 flex flex-wrap justify-between gap-3">

                <div>
                    <p className="text-sm opacity-60">
                        Project ID
                    </p>

                    <p className="font-mono text-sm mt-1 break-all">
                        {project.job_id}
                    </p>
                </div>

                <div className="flex items-center gap-2">
                    <CheckCircle2 size={20} />
                    <span className="font-semibold capitalize">
                        {project.status}
                    </span>
                </div>

            </div>

            {/* DATASET METRICS */}

            <section>
                <h2 className="text-xl font-bold mb-4">
                    Dataset Overview
                </h2>

                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">

                    <MetricCard
                        title="Dataset"
                        value={dataset.name || "Dataset"}
                        subtitle={dataset.source || "Collected dataset"}
                        icon={Database}
                    />

                    <MetricCard
                        title="Total Rows"
                        value={formatValue(dataset.rows)}
                        icon={Rows3}
                    />

                    <MetricCard
                        title="Total Columns"
                        value={formatValue(dataset.columns)}
                        icon={Columns3}
                    />

                    <MetricCard
                        title="Trained Models"
                        value={summary.trained_model_count}
                        icon={BrainCircuit}
                    />

                </div>
            </section>

            {/* PIPELINE */}

            <section className="rounded-xl border p-5">

                <h2 className="text-xl font-bold mb-5">
                    Analysis Pipeline
                </h2>

                <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">

                    {[
                        ["Dataset", summary.dataset_available],
                        ["Preprocessing", summary.preprocessing_available],
                        ["EDA", summary.eda_available],
                        ["Features", summary.features_available],
                        ["AutoML", summary.automl_available],
                        ["Evaluation", summary.evaluation_available],
                    ].map(([name, available]) => (

                        <div
                            key={String(name)}
                            className="rounded-lg border p-3 text-center"
                        >
                            <CheckCircle2
                                size={23}
                                className="mx-auto mb-2"
                            />

                            <p className="text-sm font-medium">
                                {String(name)}
                            </p>

                            <p className="text-xs opacity-60 mt-1">
                                {available ? "Completed" : "Unavailable"}
                            </p>
                        </div>

                    ))}

                </div>
            </section>

            {/* PREPROCESSING */}

            <section className="rounded-xl border p-5">

                <h2 className="text-xl font-bold mb-4 flex items-center gap-2">
                    <Layers3 size={22} />
                    Data Preprocessing
                </h2>

                <pre className="text-sm whitespace-pre-wrap overflow-auto max-h-72">
                    {JSON.stringify(preprocessing, null, 2)}
                </pre>

            </section>

            {/* EDA */}

            <section className="rounded-xl border p-5">

                <h2 className="text-xl font-bold mb-4 flex items-center gap-2">
                    <ChartNoAxesCombined size={22} />
                    Exploratory Data Analysis
                </h2>

                <p className="text-sm opacity-70 mb-4">
                    {summary.visualization_count} visualizations generated.
                </p>

                {charts.length > 0 ? (

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-5">

                        {charts.map((chart, index) => (

                            <div
                                key={`${chart.name}-${index}`}
                                className="rounded-lg border p-4"
                            >
                                <h3 className="font-semibold mb-3">
                                    {chart.name}
                                </h3>

                                <p className="text-xs opacity-60 break-all">
                                    Chart file: {chart.file_path}
                                </p>

                                <p className="text-xs mt-2 opacity-60">
                                    Image-serving API integration is required to display this chart.
                                </p>
                            </div>

                        ))}

                    </div>

                ) : (
                    <p className="opacity-60">
                        No visualization files are available.
                    </p>
                )}

            </section>

            {/* BEST MODEL */}

            <section className="rounded-xl border p-5">

                <h2 className="text-xl font-bold mb-4 flex items-center gap-2">
                    <Trophy size={22} />
                    Best Model
                </h2>

                {bestModel ? (

                    <div>
                        <h3 className="text-2xl font-bold">
                            {bestModel.model_name || automl.best_model || "Best Model"}
                        </h3>

                        <pre className="text-sm whitespace-pre-wrap overflow-auto mt-4">
                            {JSON.stringify(
                                bestModel.metrics || bestModel,
                                null,
                                2
                            )}
                        </pre>
                    </div>

                ) : (
                    <p className="opacity-60">
                        Best model details are unavailable.
                    </p>
                )}

            </section>

            {/* MODEL COMPARISON */}

            <section className="rounded-xl border p-5">

                <h2 className="text-xl font-bold mb-4">
                    Model Comparison
                </h2>

                {comparison.length > 0 ? (

                    <div className="overflow-x-auto">

                        <table className="w-full text-sm text-left">
                            <thead>
                                <tr className="border-b">
                                    <th className="p-3">Model</th>
                                    <th className="p-3">Status</th>
                                    <th className="p-3">Metrics</th>
                                    <th className="p-3">Selection Score</th>
                                </tr>
                            </thead>

                            <tbody>
                                {comparison.map((model: any, index: number) => (

                                    <tr
                                        key={`${model.model_name}-${index}`}
                                        className="border-b"
                                    >
                                        <td className="p-3 font-medium">
                                            {model.model_name}
                                        </td>

                                        <td className="p-3">
                                            {model.status}
                                        </td>

                                        <td className="p-3">
                                            {JSON.stringify(model.metrics || {})}
                                        </td>

                                        <td className="p-3">
                                            {formatValue(model.selection_score)}
                                        </td>
                                    </tr>

                                ))}
                            </tbody>
                        </table>

                    </div>

                ) : (
                    <p className="opacity-60">
                        No model comparison available.
                    </p>
                )}

            </section>

            {/* FEATURE IMPORTANCE */}

            <section className="rounded-xl border p-5">

                <h2 className="text-xl font-bold mb-4 flex items-center gap-2">
                    <Target size={22} />
                    Feature Importance
                </h2>

                {Array.isArray(featureImportance) && featureImportance.length > 0 ? (

                    <div className="space-y-3">

                        {featureImportance.map((feature: any, index: number) => {

                            const name =
                                typeof feature === "string"
                                    ? feature
                                    : feature.feature || feature.name || `Feature ${index + 1}`;

                            const importance =
                                typeof feature === "object"
                                    ? Number(feature.importance ?? feature.score ?? 0)
                                    : 0;

                            return (
                                <div key={`${name}-${index}`}>
                                    <div className="flex justify-between text-sm mb-1">
                                        <span>{name}</span>
                                        <span>{formatValue(importance)}</span>
                                    </div>

                                    <div className="h-2 rounded-full bg-gray-200 overflow-hidden">
                                        <div
                                            className="h-full bg-indigo-500 rounded-full"
                                            style={{
                                                width: `${Math.max(0, Math.min(100, importance * 100))}%`,
                                            }}
                                        />
                                    </div>
                                </div>
                            );
                        })}

                    </div>

                ) : (
                    <p className="opacity-60">
                        Feature importance data is unavailable.
                    </p>
                )}

            </section>

            {/* PDF REPORT */}

            <section className="rounded-xl border p-5">

                <h2 className="text-xl font-bold mb-3 flex items-center gap-2">
                    <FileText size={22} />
                    Project Report
                </h2>

                {report.available && report.filename ? (

                    <div className="flex flex-wrap justify-between items-center gap-3">

                        <div>
                            <p className="font-medium">
                                PDF report generated successfully.
                            </p>

                            <p className="text-sm opacity-60">
                                {report.filename}
                            </p>
                        </div>

                        <button
                            onClick={() =>
                                void downloadReport(report.filename!)
                            }
                            className="flex items-center gap-2 rounded-lg bg-indigo-600 text-white px-4 py-2"
                        >
                            <Download size={18} />
                            Download PDF
                        </button>

                    </div>

                ) : (

                    <div>
                        <p className="text-sm opacity-70">
                            PDF report has not been generated yet.
                        </p>
                    </div>

                )}

            </section>

            {/* FOOTER */}

            <div className="text-xs opacity-50 text-center py-4">
                DatascienceAI · Project-specific analysis dashboard
            </div>

        </div>
    );
}