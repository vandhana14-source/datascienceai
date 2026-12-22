import { useCallback, useEffect, useState } from "react";

import {
    FolderKanban,
    Search,
    RefreshCw,
    Trash2,
    Eye,
    Clock,
    CheckCircle2,
    XCircle,
    LoaderCircle,
    CircleDashed,
    ArrowUpRight,
    ChartNoAxesCombined,
    BrainCircuit,
    X,
    Database,
    Layers3,
    AlertCircle,
    FileCheck2,
} from "lucide-react";

import {
    getProjects,
    getProjectDetails,
    deleteProject,
    type Project,
    type ProjectDetailsResponse,
} from "../services/api";

type DataObject = Record<string, any>;

function Projects() {
    const [projects, setProjects] = useState<Project[]>([]);
    const [search, setSearch] = useState("");
    const [statusFilter, setStatusFilter] = useState("all");

    const [loading, setLoading] = useState(true);
    const [refreshing, setRefreshing] = useState(false);
    const [error, setError] = useState("");

    const [selectedProject, setSelectedProject] =
        useState<ProjectDetailsResponse["project"] | null>(null);

    const [detailsLoading, setDetailsLoading] = useState(false);
    const [deletingId, setDeletingId] = useState<string | null>(null);

    // -----------------------------------------
    // SAFE DATA HELPERS
    // -----------------------------------------

    const getObject = (value: unknown): DataObject => {
        if (
            value !== null &&
            typeof value === "object" &&
            !Array.isArray(value)
        ) {
            return value as DataObject;
        }

        return {};
    };

    const getArray = (value: unknown): any[] => {
        return Array.isArray(value) ? value : [];
    };

    const getValue = (
        object: DataObject,
        keys: string[],
        fallback: any = "Not available"
    ): any => {
        for (const key of keys) {
            const value = object[key];

            if (
                value !== undefined &&
                value !== null &&
                value !== ""
            ) {
                return value;
            }
        }

        return fallback;
    };

    const formatMetric = (value: unknown): string => {
        if (typeof value !== "number" || !Number.isFinite(value)) {
            return "Not available";
        }

        if (value >= 0 && value <= 1) {
            return `${(value * 100).toFixed(2)}%`;
        }

        return Number.isInteger(value)
            ? value.toString()
            : value.toFixed(3);
    };

    const formatDate = (
        date: string | null | undefined
    ): string => {
        if (!date) return "Date unavailable";

        const parsed = new Date(date);

        if (Number.isNaN(parsed.getTime())) {
            return "Date unavailable";
        }

        return parsed.toLocaleString();
    };

    // -----------------------------------------
    // LOAD PROJECTS
    // -----------------------------------------

    const loadProjects = useCallback(
        async (showRefresh = false, showLoading = false) => {
            try {
                if (showRefresh) setRefreshing(true);
                if (showLoading) setLoading(true);

                const response = await getProjects();

                const receivedProjects = Array.isArray(response.projects)
                    ? response.projects
                    : [];

                // Prevent duplicate React keys.
                // Keep the latest occurrence of each job ID.
                const uniqueProjects = Array.from(
                    new Map(
                        receivedProjects
                            .filter((project: Project) => Boolean(project.job_id))
                            .map((project: Project) => [
                                project.job_id,
                                project,
                            ])
                    ).values()
                );

                setProjects(uniqueProjects);
                setError("");
            } catch (err) {
                setError(
                    err instanceof Error
                        ? err.message
                        : "Unable to load projects."
                );
            } finally {
                setLoading(false);
                setRefreshing(false);
            }
        },
        []
    );

    useEffect(() => {
        void loadProjects(false, true);
    }, [loadProjects]);

    // -----------------------------------------
    // AUTOMATIC REFRESH
    // -----------------------------------------

    const hasActiveProjects = projects.some((project) => {
        const status = project.status?.toLowerCase();

        return status === "running" || status === "queued";
    });

    useEffect(() => {
        if (!hasActiveProjects) return;

        const interval = window.setInterval(() => {
            void loadProjects();
        }, 4000);

        return () => window.clearInterval(interval);
    }, [hasActiveProjects, loadProjects]);

    // -----------------------------------------
    // SEARCH AND FILTER
    // -----------------------------------------

    const filteredProjects = projects.filter((project) => {
        const query = search.trim().toLowerCase();

        const matchesSearch =
            (project.prompt || "").toLowerCase().includes(query) ||
            (project.job_id || "").toLowerCase().includes(query);

        const matchesStatus =
            statusFilter === "all" ||
            project.status?.toLowerCase() === statusFilter;

        return matchesSearch && matchesStatus;
    });

    // -----------------------------------------
    // STATISTICS
    // -----------------------------------------

    const completed = projects.filter(
        (project) => project.status?.toLowerCase() === "completed"
    ).length;

    const running = projects.filter(
        (project) => project.status?.toLowerCase() === "running"
    ).length;

    const failed = projects.filter(
        (project) => project.status?.toLowerCase() === "failed"
    ).length;

    const queued = projects.filter(
        (project) => project.status?.toLowerCase() === "queued"
    ).length;

    // -----------------------------------------
    // STATUS
    // -----------------------------------------

    const getStatus = (status: string) => {
        switch (status?.toLowerCase()) {
            case "completed":
                return {
                    label: "Completed",
                    className: "project-status completed",
                    icon: <CheckCircle2 size={15} />,
                };

            case "running":
                return {
                    label: "Running",
                    className: "project-status running",
                    icon: <LoaderCircle size={15} />,
                };

            case "failed":
                return {
                    label: "Failed",
                    className: "project-status failed",
                    icon: <XCircle size={15} />,
                };

            default:
                return {
                    label: "Queued",
                    className: "project-status queued",
                    icon: <CircleDashed size={15} />,
                };
        }
    };

    // -----------------------------------------
    // OPEN PROJECT DETAILS
    // -----------------------------------------

    const openProject = async (jobId: string) => {
        try {
            setDetailsLoading(true);
            setSelectedProject(null);
            setError("");

            const response = await getProjectDetails(jobId);

            setSelectedProject(response.project);
        } catch (err) {
            setError(
                err instanceof Error
                    ? err.message
                    : "Unable to load project details."
            );
        } finally {
            setDetailsLoading(false);
        }
    };

    const closeProject = () => {
        setSelectedProject(null);
        setDetailsLoading(false);
    };

    // -----------------------------------------
    // DELETE PROJECT
    // -----------------------------------------

    const handleDelete = async (jobId: string) => {
        const confirmed = window.confirm(
            "Are you sure you want to delete this project? This action cannot be undone."
        );

        if (!confirmed) return;

        try {
            setDeletingId(jobId);
            setError("");

            await deleteProject(jobId);

            setProjects((previous) =>
                previous.filter(
                    (project) => project.job_id !== jobId
                )
            );

            if (selectedProject?.job_id === jobId) {
                setSelectedProject(null);
            }
        } catch (err) {
            setError(
                err instanceof Error
                    ? err.message
                    : "Project deletion failed."
            );
        } finally {
            setDeletingId(null);
        }
    };

    // -----------------------------------------
    // PROJECT RESULTS
    // -----------------------------------------

    const renderResults = (
        resultsValue: Record<string, any> | null
    ) => {
        if (!resultsValue) {
            return (
                <div className="project-result-box">
                    <p>Analysis results are not available yet.</p>
                </div>
            );
        }

        const dataset = getObject(resultsValue.dataset);
        const inspection = getObject(dataset.inspection);

        const preprocessing = getObject(resultsValue.preprocessing);
        const preprocessingReport = getObject(preprocessing.report);

        const eda = getObject(resultsValue.eda);
        const overview = getObject(eda.overview);
        const missingValues = getObject(eda.missing_values);

        const features = getObject(resultsValue.features);
        const automl = getObject(resultsValue.automl);
        const evaluation = getObject(resultsValue.evaluation);

        // DATASET DETAILS

        const datasetName = getValue(
            dataset,
            ["dataset_name", "name", "filename"],
            "Not available"
        );

        const rows = getValue(
            inspection,
            ["rows"],
            getValue(overview, ["rows"])
        );

        const columns = getValue(
            inspection,
            ["columns"],
            getValue(overview, ["columns"])
        );

        const datasetMissing = getValue(
            inspection,
            ["missing_values"],
            "Not available"
        );

        // EDA DETAILS

        const numericColumns = getArray(
            overview.numeric_columns
        );

        const categoricalColumns = getArray(
            overview.categorical_columns
        );

        const missingCount = Object.values(missingValues).reduce(
            (total: number, item: any) => {
                return total + (Number(item?.count) || 0);
            },
            0
        );

        const edaMissingCount =
            Object.keys(missingValues).length > 0
                ? missingCount
                : Number(datasetMissing);

        const insights = getArray(eda.insights);

        // FEATURE ENGINEERING

        const problemType = getValue(
            features,
            ["problem_type"]
        );

        const targetColumn = getValue(
            features,
            ["target_column", "target"]
        );

        const featureCount = getValue(
            features,
            ["feature_count", "total_features"]
        );

        const sampleCount = getValue(
            features,
            ["sample_count"]
        );

        const numericalFeatures = getArray(
            features.numerical_features
        );

        const removedIdentifiers = getArray(
            features.removed_identifier_columns
        );

        // MODEL DETAILS

        const savedModels = getArray(automl.saved_models);

        const sortedModels = [...savedModels].sort(
            (a, b) =>
                (Number(b.metrics?.accuracy) || 0) -
                (Number(a.metrics?.accuracy) || 0)
        );

        const bestModel = sortedModels[0];

        const bestMetrics = getObject(bestModel?.metrics);

        const accuracy = bestMetrics.accuracy;
        const precision = bestMetrics.precision_weighted;
        const recall = bestMetrics.recall_weighted;
        const f1 = bestMetrics.f1_weighted;

        const crossValidation = getObject(
            evaluation.cross_validation
        );

        const cvAccuracy = getObject(
            crossValidation.accuracy
        );

        const modelName = bestModel?.model_name || "Not available";

        const preprocessingRows = getValue(
            preprocessingReport,
            ["cleaned_rows"]
        );

        const duplicatesRemoved = getValue(
            preprocessingReport,
            ["duplicates_removed"]
        );

        return (
            <div className="project-results-summary">

                {/* DATASET */}

                <div className="project-result-box">
                    <h4>
                        <Database size={18} />
                        Dataset Overview
                    </h4>

                    <div className="project-result-grid">
                        <div>
                            <span>Dataset</span>
                            <strong>{String(datasetName)}</strong>
                        </div>

                        <div>
                            <span>Source</span>
                            <strong>
                                {String(
                                    getValue(dataset, ["source"])
                                )}
                            </strong>
                        </div>

                        <div>
                            <span>Rows</span>
                            <strong>{String(rows)}</strong>
                        </div>

                        <div>
                            <span>Columns</span>
                            <strong>{String(columns)}</strong>
                        </div>

                        <div>
                            <span>Missing Values</span>
                            <strong>
                                {String(datasetMissing)}
                            </strong>
                        </div>

                        <div>
                            <span>Duplicate Rows</span>
                            <strong>
                                {String(
                                    getValue(
                                        inspection,
                                        ["duplicate_rows"]
                                    )
                                )}
                            </strong>
                        </div>
                    </div>
                </div>

                {/* PREPROCESSING */}

                <div className="project-result-box">
                    <h4>
                        <FileCheck2 size={18} />
                        Data Preprocessing
                    </h4>

                    <div className="project-result-grid">
                        <div>
                            <span>Original Rows</span>
                            <strong>
                                {String(
                                    getValue(
                                        preprocessingReport,
                                        ["original_rows"]
                                    )
                                )}
                            </strong>
                        </div>

                        <div>
                            <span>Cleaned Rows</span>
                            <strong>
                                {String(preprocessingRows)}
                            </strong>
                        </div>

                        <div>
                            <span>Duplicates Removed</span>
                            <strong>
                                {String(duplicatesRemoved)}
                            </strong>
                        </div>

                        <div>
                            <span>Total Missing Values</span>
                            <strong>
                                {String(
                                    getValue(
                                        preprocessingReport,
                                        ["total_missing_values"]
                                    )
                                )}
                            </strong>
                        </div>
                    </div>
                </div>

                {/* EDA */}

                <div className="project-result-box">
                    <h4>
                        <ChartNoAxesCombined size={18} />
                        Exploratory Data Analysis
                    </h4>

                    <div className="project-result-grid">
                        <div>
                            <span>Numeric Columns</span>
                            <strong>
                                {numericColumns.length}
                            </strong>
                        </div>

                        <div>
                            <span>Categorical Columns</span>
                            <strong>
                                {categoricalColumns.length}
                            </strong>
                        </div>

                        <div>
                            <span>Missing Values</span>
                            <strong>
                                {Number.isFinite(edaMissingCount)
                                    ? edaMissingCount
                                    : "Not available"}
                            </strong>
                        </div>

                        <div>
                            <span>Memory Usage</span>
                            <strong>
                                {overview.memory_usage_mb !== undefined
                                    ? `${overview.memory_usage_mb} MB`
                                    : "Not available"}
                            </strong>
                        </div>
                    </div>

                    {insights.length > 0 && (
                        <div className="project-insights">
                            <strong>Key Insights</strong>

                            {insights.slice(0, 5).map(
                                (insight: any, index: number) => (
                                    <p
                                        key={`${insight.type || "insight"}-${insight.column || "column"}-${index}`}
                                    >
                                        <CheckCircle2 size={14} />

                                        {typeof insight === "string"
                                            ? insight
                                            : insight.message ||
                                              JSON.stringify(insight)}
                                    </p>
                                )
                            )}
                        </div>
                    )}

                    {insights.length === 0 && (
                        <p className="project-metric-note">
                            No additional EDA insights were generated.
                        </p>
                    )}
                </div>

                {/* FEATURE ENGINEERING */}

                <div className="project-result-box">
                    <h4>
                        <Layers3 size={18} />
                        Feature Engineering
                    </h4>

                    <div className="project-result-grid">
                        <div>
                            <span>Problem Type</span>
                            <strong>
                                {String(problemType)}
                            </strong>
                        </div>

                        <div>
                            <span>Target Column</span>
                            <strong>
                                {String(targetColumn)}
                            </strong>
                        </div>

                        <div>
                            <span>Feature Count</span>
                            <strong>
                                {String(featureCount)}
                            </strong>
                        </div>

                        <div>
                            <span>Sample Count</span>
                            <strong>
                                {String(sampleCount)}
                            </strong>
                        </div>

                        <div>
                            <span>Numerical Features</span>
                            <strong>
                                {numericalFeatures.length}
                            </strong>
                        </div>

                        <div>
                            <span>Removed Identifier Columns</span>
                            <strong>
                                {removedIdentifiers.length > 0
                                    ? removedIdentifiers.join(", ")
                                    : "None"}
                            </strong>
                        </div>
                    </div>
                </div>

                {/* MODEL PERFORMANCE */}

                <div className="project-result-box">
                    <h4>
                        <BrainCircuit size={18} />
                        Model Performance
                    </h4>

                    {bestModel ? (
                        <>
                            <div className="project-result-grid">
                                <div>
                                    <span>Best Model</span>
                                    <strong>{modelName}</strong>
                                </div>

                                <div>
                                    <span>Accuracy</span>
                                    <strong>
                                        {formatMetric(accuracy)}
                                    </strong>
                                </div>

                                <div>
                                    <span>Precision</span>
                                    <strong>
                                        {formatMetric(precision)}
                                    </strong>
                                </div>

                                <div>
                                    <span>Recall</span>
                                    <strong>
                                        {formatMetric(recall)}
                                    </strong>
                                </div>

                                <div>
                                    <span>F1 Score</span>
                                    <strong>
                                        {formatMetric(f1)}
                                    </strong>
                                </div>

                                <div>
                                    <span>CV Accuracy</span>
                                    <strong>
                                        {formatMetric(cvAccuracy.mean)}
                                    </strong>
                                </div>
                            </div>

                            <p className="project-metric-note">
                                Best model selected from{" "}
                                {savedModels.length} saved models.
                                Cross-validation accuracy is calculated
                                separately from the test-set accuracy.
                            </p>
                        </>
                    ) : (
                        <p>
                            Model evaluation results are not available yet.
                        </p>
                    )}

                    {/* MODEL COMPARISON */}

                    {sortedModels.length > 0 && (
                        <div className="project-insights">
                            <strong>Model Comparison</strong>

                            {sortedModels.map(
                                (model: any, index: number) => (
                                    <p key={`${model.model_filename || model.model_name}-${index}`}>
                                        <BrainCircuit size={14} />

                                        <span>
                                            {model.model_name}:{" "}
                                            {formatMetric(
                                                model.metrics?.accuracy
                                            )}

                                            {index === 0 ? " — Best Model" : ""}
                                        </span>
                                    </p>
                                )
                            )}
                        </div>
                    )}
                </div>
            </div>
        );
    };

    // -----------------------------------------
    // RENDER
    // -----------------------------------------

    return (
        <div className="projects-page">

            {/* HEADER */}

            <div className="projects-header">
                <div>
                    <div className="projects-eyebrow">
                        <FolderKanban size={15} />
                        WORKSPACE MANAGEMENT
                    </div>

                    <h1>My Projects</h1>

                    <p>
                        Manage and explore your automated data science projects.
                    </p>
                </div>

                <button
                    className="projects-refresh"
                    onClick={() => loadProjects(true, false)}
                    disabled={refreshing}
                >
                    <RefreshCw
                        size={17}
                        className={refreshing ? "spin" : ""}
                    />
                    Refresh
                </button>
            </div>

            {/* STATISTICS */}

            <div className="projects-stats">
                <div className="project-stat-card">
                    <div className="project-stat-icon purple">
                        <FolderKanban size={21} />
                    </div>

                    <div>
                        <span>Total Projects</span>
                        <h2>{projects.length}</h2>
                    </div>
                </div>

                <div className="project-stat-card">
                    <div className="project-stat-icon green">
                        <CheckCircle2 size={21} />
                    </div>

                    <div>
                        <span>Completed</span>
                        <h2>{completed}</h2>
                    </div>
                </div>

                <div className="project-stat-card">
                    <div className="project-stat-icon blue">
                        <LoaderCircle size={21} />
                    </div>

                    <div>
                        <span>Running</span>
                        <h2>{running}</h2>
                    </div>
                </div>

                <div className="project-stat-card">
                    <div className="project-stat-icon red">
                        <XCircle size={21} />
                    </div>

                    <div>
                        <span>Failed</span>
                        <h2>{failed}</h2>
                    </div>
                </div>
            </div>

            {/* QUEUE NOTICE */}

            {queued > 0 && (
                <div className="projects-queue-notice">
                    <CircleDashed size={17} />

                    {queued} project{queued > 1 ? "s are" : " is"} waiting
                    in the workflow queue.
                </div>
            )}

            {/* SEARCH */}

            <div className="projects-toolbar">
                <div className="projects-search">
                    <Search size={18} />

                    <input
                        type="text"
                        placeholder="Search projects by prompt or job ID..."
                        value={search}
                        onChange={(event) =>
                            setSearch(event.target.value)
                        }
                    />
                </div>

                <select
                    className="projects-status-filter"
                    value={statusFilter}
                    onChange={(event) =>
                        setStatusFilter(event.target.value)
                    }
                >
                    <option value="all">All Projects</option>
                    <option value="completed">Completed</option>
                    <option value="running">Running</option>
                    <option value="queued">Queued</option>
                    <option value="failed">Failed</option>
                </select>

                <span className="projects-count">
                    {filteredProjects.length} projects
                </span>
            </div>

            {/* ERROR */}

            {error && (
                <div className="projects-error">
                    <AlertCircle size={18} />

                    {error}

                    <button onClick={() => setError("")}>
                        <X size={16} />
                    </button>
                </div>
            )}

            {/* PROJECT LIST */}

            {loading ? (
                <div className="projects-loading">
                    <LoaderCircle className="spin" size={32} />
                    <p>Loading your projects...</p>
                </div>
            ) : filteredProjects.length === 0 ? (
                <div className="projects-empty">
                    <div className="projects-empty-icon">
                        <FolderKanban size={35} />
                    </div>

                    <h2>
                        {search || statusFilter !== "all"
                            ? "No matching projects"
                            : "No projects yet"}
                    </h2>

                    <p>
                        {search || statusFilter !== "all"
                            ? "Try changing your search or status filter."
                            : "Start an automated data science workflow to create your first project."}
                    </p>
                </div>
            ) : (
                <div className="projects-grid">
                    {filteredProjects.map((project) => {
                        const status = getStatus(project.status);

                        const progress = Math.min(
                            100,
                            Math.max(
                                0,
                                Number(project.progress) || 0
                            )
                        );

                        return (
                            <div
                                className="project-card"
                                key={project.job_id}
                            >
                                <div className="project-card-top">
                                    <div className="project-card-icon">
                                        <BrainCircuit size={22} />
                                    </div>

                                    <span className={status.className}>
                                        {status.icon}
                                        {status.label}
                                    </span>
                                </div>

                                <h3>
                                    {(project.prompt || "Untitled project").length > 95
                                        ? project.prompt.slice(0, 95) + "..."
                                        : project.prompt || "Untitled project"}
                                </h3>

                                <p className="project-job-id">
                                    ID: {project.job_id}
                                </p>

                                <div className="project-progress">
                                    <div className="project-progress-info">
                                        <span>Workflow Progress</span>
                                        <strong>{progress}%</strong>
                                    </div>

                                    <div className="project-progress-track">
                                        <div
                                            className="project-progress-fill"
                                            style={{
                                                width: `${progress}%`,
                                            }}
                                        />
                                    </div>
                                </div>

                                <div className="project-current-step">
                                    <Clock size={15} />
                                    {project.current_step || "Waiting..."}
                                </div>

                                <div className="project-card-footer">
                                    <span>
                                        {formatDate(project.created_at)}
                                    </span>

                                    <div>
                                        <button
                                            className="project-view-button"
                                            onClick={() =>
                                                openProject(project.job_id)
                                            }
                                        >
                                            <Eye size={15} />
                                            View
                                            <ArrowUpRight size={14} />
                                        </button>

                                        <button
                                            className="project-delete-button"
                                            onClick={() =>
                                                handleDelete(project.job_id)
                                            }
                                            disabled={
                                                deletingId === project.job_id
                                            }
                                            title="Delete project"
                                        >
                                            {deletingId === project.job_id ? (
                                                <LoaderCircle
                                                    size={16}
                                                    className="spin"
                                                />
                                            ) : (
                                                <Trash2 size={16} />
                                            )}
                                        </button>
                                    </div>
                                </div>
                            </div>
                        );
                    })}
                </div>
            )}

            {/* DETAILS MODAL */}

            {(selectedProject || detailsLoading) && (
                <div
                    className="project-modal-overlay"
                    onClick={closeProject}
                >
                    <div
                        className="project-modal"
                        onClick={(event) => event.stopPropagation()}
                    >
                        <div className="project-modal-header">
                            <div>
                                <span>PROJECT DETAILS</span>
                                <h2>Analysis Overview</h2>
                            </div>

                            <button
                                onClick={closeProject}
                                aria-label="Close project details"
                            >
                                <X size={21} />
                            </button>
                        </div>

                        {detailsLoading ? (
                            <div className="projects-loading">
                                <LoaderCircle
                                    className="spin"
                                    size={30}
                                />
                                Loading project details...
                            </div>
                        ) : selectedProject && (
                            <div className="project-modal-content">
                                <h3>{selectedProject.prompt}</h3>

                                <p>
                                    Job ID: {selectedProject.job_id}
                                </p>

                                <div className="project-detail-row">
                                    <span>Status</span>
                                    <strong>
                                        {selectedProject.status}
                                    </strong>
                                </div>

                                <div className="project-detail-row">
                                    <span>Progress</span>
                                    <strong>
                                        {selectedProject.progress}%
                                    </strong>
                                </div>

                                <div className="project-detail-row">
                                    <span>Current Stage</span>
                                    <strong>
                                        {selectedProject.current_step || "Not available"}
                                    </strong>
                                </div>

                                <div className="project-detail-row">
                                    <span>Created</span>
                                    <strong>
                                        {formatDate(selectedProject.created_at)}
                                    </strong>
                                </div>

                                {selectedProject.error && (
                                    <div className="project-result-box">
                                        <h4>
                                            <XCircle size={18} />
                                            Workflow Error
                                        </h4>

                                        <p>{selectedProject.error}</p>
                                    </div>
                                )}

                                {selectedProject.results && (
                                    <>
                                        {renderResults(
                                            selectedProject.results
                                        )}
                                    </>
                                )}
                            </div>
                        )}
                    </div>
                </div>
            )}
        </div>
    );
}

export default Projects;