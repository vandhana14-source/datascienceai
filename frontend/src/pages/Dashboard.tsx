import { useEffect, useState } from "react";

import {
    LayoutDashboard,
    Database,
    ChartNoAxesCombined,
    BrainCircuit,
    Target,
    Settings,
    FolderOpen,
    Sparkles,
    Play,
    LoaderCircle,
    CheckCircle2,
    Circle,
    AlertCircle,
    Activity,
    ArrowUpRight,
    WandSparkles,
    Zap,
    Menu,
    X,
    LogOut,
    Search,
    Download,
    Rocket,
    TrendingUp,
    BarChart3,
    FileText,
} from "lucide-react";

import {
    startWorkflow,
    monitorWorkflow,
    getDashboardOverview,
    type WorkflowStatus,
    type AuthUser,
    type DashboardOverviewResponse,
} from "../services/api";

import Projects from "./Projects";
import DatasetExplorer from "./DatasetExplorer";
import Analysis from "./Analysis";
import Models from "./Models";
import Predictions from "./Predictions";
import Reports from "./Reports";
import SettingsPage from "./Settings";
import Assistant from "./Assistant";

// ========================================
// TYPES
// ========================================

interface DashboardProps {
    user: AuthUser;
    onLogout: () => void;
}

// ========================================
// NAVIGATION
// ========================================

const navigation = [
    { label: "Dashboard", icon: LayoutDashboard },
    { label: "Projects", icon: FolderOpen },
    { label: "Datasets", icon: Database },
    { label: "Analysis", icon: ChartNoAxesCombined },
    { label: "Models", icon: BrainCircuit },
    { label: "Predictions", icon: Target },
    { label: "Reports", icon: FileText },
     { label: "AI Assistant", icon: Sparkles },
];

const examples = [
    "Analyse student academic performance",
    "Predict future sales using historical data",
    "Identify customer purchasing patterns",
];

// ========================================
// USER AVATAR
// ========================================

interface UserAvatarProps {
    user: AuthUser;
    className: string;
}

function UserAvatar({ user, className }: UserAvatarProps) {
    const [imageFailed, setImageFailed] = useState(false);

    const initial =
        user.name?.trim().charAt(0).toUpperCase() || "U";

    if (user.picture && !imageFailed) {
        return (
            <img
                src={user.picture}
                alt={user.name || "User profile"}
                className={className}
                referrerPolicy="no-referrer"
                onError={() => setImageFailed(true)}
            />
        );
    }

    return (
        <div className={`${className} ds-avatar-fallback`}>
            {initial}
        </div>
    );
}

// ========================================
// DASHBOARD
// ========================================

function Dashboard({ user, onLogout }: DashboardProps) {

    const [prompt, setPrompt] = useState("");

    const [workflow, setWorkflow] =
        useState<WorkflowStatus | null>(null);

    const [loading, setLoading] = useState(false);

    const [error, setError] = useState("");

    const [activePage, setActivePage] =
        useState("Dashboard");

    const [menuOpen, setMenuOpen] = useState(false);

    // ========================================
    // REAL DASHBOARD DATA
    // ========================================

    const [dashboardData, setDashboardData] =
        useState<DashboardOverviewResponse | null>(null);

    const [dashboardLoading, setDashboardLoading] =
        useState(true);

    const [dashboardError, setDashboardError] =
        useState("");

    async function loadDashboardData() {

        try {
            setDashboardError("");

            const data = await getDashboardOverview();

            setDashboardData(data);

        } catch (err) {

            setDashboardError(
                err instanceof Error
                    ? err.message
                    : "Unable to load dashboard data."
            );

        } finally {

            setDashboardLoading(false);

        }
    }

    useEffect(() => {
        loadDashboardData();
    }, []);

    // ========================================
    // START AUTOMATED ANALYSIS
    // ========================================

    async function handleStartAnalysis() {

        if (!prompt.trim()) {
            setError("Please describe what you want to analyse.");
            return;
        }

        try {

            setLoading(true);
            setError("");
            setWorkflow(null);

            const response = await startWorkflow(prompt.trim());

            const finalWorkflow = await monitorWorkflow(
                response.job_id,
                (updatedWorkflow) => {
                    setWorkflow(updatedWorkflow);
                }
            );

            setWorkflow(finalWorkflow);

            // Refresh workspace statistics after completion.
            if (finalWorkflow.status === "completed") {
                await loadDashboardData();
            }

            if (finalWorkflow.status === "failed") {
                setError(
                    finalWorkflow.error ||
                    "Workflow execution failed."
                );
            }

        } catch (err) {

            setError(
                err instanceof Error
                    ? err.message
                    : "Unable to start analysis."
            );

        } finally {

            setLoading(false);

        }
    }

    // ========================================
    // WORKFLOW DATA
    // ========================================

    const steps = workflow?.steps
        ? Object.entries(workflow.steps)
        : [];

    const datasetRows =
        workflow?.results?.dataset?.rows;

    const featureCount =
        workflow?.results?.features?.feature_count;

    const bestModel =
        workflow?.results?.automl?.best_model;

    const problemType =
        workflow?.results?.features?.problem_type;

    // ========================================
    // NAVIGATION ACTIONS
    // ========================================

    function scrollToPrompt() {

        setActivePage("Dashboard");
        setMenuOpen(false);

        setTimeout(() => {
            document
                .getElementById("analysis-prompt")
                ?.scrollIntoView({
                    behavior: "smooth",
                    block: "center",
                });
        }, 150);
    }

    function scrollToWorkflow() {

        setActivePage("Dashboard");
        setMenuOpen(false);

        setTimeout(() => {
            document
                .getElementById("workflow-results")
                ?.scrollIntoView({
                    behavior: "smooth",
                    block: "center",
                });
        }, 150);
    }

    function handleNavigation(page: string) {

        setActivePage(page);
        setMenuOpen(false);

        window.scrollTo({
            top: 0,
            behavior: "smooth",
        });
    }

    // ========================================
    // PAGE ROUTING
    // ========================================

    function renderPage() {

        switch (activePage) {

            case "Dashboard":
                return renderDashboardHome();

            case "Projects":
                return <Projects />;

            case "Datasets":
                return <DatasetExplorer />;

            case "Analysis":
                return <Analysis />;

            case "Models":
                return <Models />;

            case "Predictions":
                return <Predictions />;

            case "Reports":
                return <Reports />;

            case "Settings":
                return <SettingsPage />;

            case "AI Assistant":
                return <Assistant />;

            default:
                return renderDashboardHome();
        }
    }

    // ========================================
    // WORKSPACE STATISTICS
    // ========================================

    function renderWorkspaceStatistics() {

        return (
            <section style={{ marginBottom: "30px" }}>

                <div className="ds-section-heading">

                    <div>
                        <h3>Workspace Statistics</h3>

                        <p>
                            Live statistics from your data science workspace
                        </p>
                    </div>

                    <span>
                        <i />
                        BACKEND CONNECTED
                    </span>

                </div>

                {dashboardLoading ? (

                    <div className="ds-empty-workflow">
                        <LoaderCircle
                            className="ds-spin"
                            size={25}
                        />

                        <p>Loading workspace statistics...</p>
                    </div>

                ) : dashboardError ? (

                    <div className="ds-error">
                        <AlertCircle size={20} />
                        <span>{dashboardError}</span>
                    </div>

                ) : dashboardData ? (

                    <div className="ds-metrics">

                        <div className="ds-metric ds-metric-blue">

                            <div className="ds-metric-top">
                                <FolderOpen size={30} />
                                <span>01</span>
                            </div>

                            <p>Total Projects</p>

                            <h3>
                                {dashboardData.statistics.total_projects}
                            </h3>

                            <small>
                                {dashboardData.statistics.completed_projects}
                                {" "}completed
                            </small>

                        </div>

                        <div className="ds-metric ds-metric-purple">

                            <div className="ds-metric-top">
                                <Database size={30} />
                                <span>02</span>
                            </div>

                            <p>Datasets</p>

                            <h3>
                                {dashboardData.statistics.total_datasets}
                            </h3>

                            <small>
                                Available dataset files
                            </small>

                        </div>

                        <div className="ds-metric ds-metric-green">

                            <div className="ds-metric-top">
                                <BrainCircuit size={30} />
                                <span>03</span>
                            </div>

                            <p>Models Trained</p>

                            <h3>
                                {dashboardData.statistics.total_models}
                            </h3>

                            <small>
                                {dashboardData.statistics.classification_models}
                                {" "}classification ·{" "}
                                {dashboardData.statistics.regression_models}
                                {" "}regression
                            </small>

                        </div>

                        <div className="ds-metric ds-metric-orange">

                            <div className="ds-metric-top">
                                <Target size={30} />
                                <span>04</span>
                            </div>

                            <p>Best Accuracy</p>

                            <h3>
                                {dashboardData.statistics.best_accuracy !== null
                                    ? `${(
                                        dashboardData.statistics.best_accuracy * 100
                                    ).toFixed(2)}%`
                                    : "--"}
                            </h3>

                            <small>
                                Classification model
                            </small>

                        </div>

                    </div>

                ) : null}

            </section>
        );
    }

    // ========================================
    // BEST MODEL INFORMATION
    // ========================================

    function renderBestModel() {

        if (!dashboardData?.best_model) {
            return null;
        }

        const metrics = dashboardData.best_model.metrics;

        return (
            <section
                className="ds-workflow"
                style={{ marginBottom: "30px" }}
            >

                <div className="ds-workflow-heading">

                    <div>
                        <h3>
                            <BrainCircuit size={21} />
                            Best Performing Model
                        </h3>

                        <p>
                            Highest classification accuracy across saved models
                        </p>
                    </div>

                    <span className="ds-workflow-badge completed">
                        BEST MODEL
                    </span>

                </div>

                <div className="ds-metrics">

                    <div>
                        <small>Algorithm</small>

                        <h3 className="ds-model-name">
                            {dashboardData.best_model.model_name}
                        </h3>
                    </div>

                    <div>
                        <small>Accuracy</small>

                        <h3>
                            {metrics.accuracy != null
                                ? `${(metrics.accuracy * 100).toFixed(2)}%`
                                : "--"}
                        </h3>
                    </div>

                    <div>
                        <small>Precision</small>

                        <h3>
                            {metrics.precision_weighted != null
                                ? `${(
                                    metrics.precision_weighted * 100
                                ).toFixed(2)}%`
                                : "--"}
                        </h3>
                    </div>

                    <div>
                        <small>F1 Score</small>

                        <h3>
                            {metrics.f1_weighted != null
                                ? `${(
                                    metrics.f1_weighted * 100
                                ).toFixed(2)}%`
                                : "--"}
                        </h3>
                    </div>

                </div>

            </section>
        );
    }

    // ========================================
    // MODEL COMPARISON
    // ========================================

    function renderModelComparison() {

        const models = dashboardData?.model_comparison ?? [];

        const validModels = [...models]
            .filter(model => model.accuracy != null)
            .sort(
                (a, b) =>
                    (b.accuracy ?? 0) - (a.accuracy ?? 0)
            );

        if (validModels.length === 0) {
            return null;
        }

        return (
            <section
                className="ds-workflow"
                style={{ marginBottom: "30px" }}
            >

                <div className="ds-workflow-heading">

                    <div>
                        <h3>
                            <BarChart3 size={21} />
                            Model Performance Comparison
                        </h3>

                        <p>
                            Classification algorithm evaluation results
                        </p>
                    </div>

                </div>

                <div style={{ overflowX: "auto" }}>

                    <table
                        style={{
                            width: "100%",
                            borderCollapse: "collapse",
                            textAlign: "left",
                        }}
                    >

                        <thead>
                            <tr>
                                {[
                                    "Algorithm",
                                    "Accuracy",
                                    "Precision",
                                    "Recall",
                                    "F1 Score",
                                ].map(title => (
                                    <th
                                        key={title}
                                        style={{
                                            padding: "14px",
                                            borderBottom: "1px solid #ddd",
                                        }}
                                    >
                                        {title}
                                    </th>
                                ))}
                            </tr>
                        </thead>

                        <tbody>

                            {validModels.map((model, index) => (

                                <tr key={`${model.model_name}-${index}`}>

                                    <td style={{ padding: "13px" }}>
                                        <strong>
                                            {model.model_name}
                                        </strong>

                                        {index === 0 && (
                                            <span
                                                style={{
                                                    marginLeft: "8px",
                                                    color: "#16a34a",
                                                    fontSize: "11px",
                                                }}
                                            >
                                                BEST
                                            </span>
                                        )}
                                    </td>

                                    <td style={{ padding: "13px" }}>
                                        {(
                                            (model.accuracy ?? 0) * 100
                                        ).toFixed(2)}%
                                    </td>

                                    <td style={{ padding: "13px" }}>
                                        {(
                                            (model.precision ?? 0) * 100
                                        ).toFixed(2)}%
                                    </td>

                                    <td style={{ padding: "13px" }}>
                                        {(
                                            (model.recall ?? 0) * 100
                                        ).toFixed(2)}%
                                    </td>

                                    <td style={{ padding: "13px" }}>
                                        {(
                                            (model.f1_score ?? 0) * 100
                                        ).toFixed(2)}%
                                    </td>

                                </tr>

                            ))}

                        </tbody>

                    </table>

                </div>

            </section>
        );
    }

    // ========================================
    // RECENT PROJECTS
    // ========================================

    function renderRecentProjects() {

        if (!dashboardData) {
            return null;
        }

        return (
            <section
                className="ds-workflow"
                style={{ marginBottom: "30px" }}
            >

                <div className="ds-workflow-heading">

                    <div>
                        <h3>
                            <FolderOpen size={21} />
                            Recent Projects
                        </h3>

                        <p>
                            Your latest data science experiments
                        </p>
                    </div>

                    <button
                        className="ds-run-button"
                        onClick={() => handleNavigation("Projects")}
                    >
                        View All
                        <ArrowUpRight size={16} />
                    </button>

                </div>

                {dashboardData.recent_projects.length === 0 ? (

                    <p>No projects available.</p>

                ) : (

                    dashboardData.recent_projects.map(project => (

                        <div
                            key={project.job_id}
                            style={{
                                padding: "15px 0",
                                borderBottom: "1px solid #e5e7eb",
                            }}
                        >

                            <strong>
                                {project.prompt.length > 90
                                    ? `${project.prompt.slice(0, 90)}...`
                                    : project.prompt}
                            </strong>

                            <div
                                style={{
                                    display: "flex",
                                    justifyContent: "space-between",
                                    marginTop: "10px",
                                    gap: "12px",
                                }}
                            >

                                <span>
                                    {project.status.toUpperCase()}
                                </span>

                                <strong>
                                    {project.progress}%
                                </strong>

                            </div>

                            <div className="ds-progress-track">

                                <div
                                    className="ds-progress-value"
                                    style={{
                                        width: `${Math.min(
                                            100,
                                            Math.max(0, project.progress)
                                        )}%`,
                                    }}
                                />

                            </div>

                        </div>

                    ))

                )}

            </section>
        );
    }

    // ========================================
    // DASHBOARD HOME
    // ========================================

    function renderDashboardHome() {

        return (
            <>

                {/* HERO */}

                <section className="ds-hero">

                    <div className="ds-hero-content">

                        <div className="ds-hero-badge">
                            <Sparkles size={15} />
                            AUTONOMOUS DATA SCIENCE
                        </div>

                        <h2>
                            Your data has potential.
                            <br />
                            Let <span>AI discover it.</span>
                        </h2>

                        <p>
                            From dataset discovery to machine learning,
                            automate your entire data science workflow
                            using a single natural language prompt.
                        </p>

                        <div className="ds-hero-features">

                            <span>
                                <CheckCircle2 size={16} />
                                Automated Discovery
                            </span>

                            <span>
                                <CheckCircle2 size={16} />
                                Intelligent Analysis
                            </span>

                            <span>
                                <CheckCircle2 size={16} />
                                AutoML Training
                            </span>

                        </div>

                    </div>

                    <div className="ds-hero-art">

                        <div className="ds-rainbow-orbit ds-orbit-one" />
                        <div className="ds-rainbow-orbit ds-orbit-two" />
                        <div className="ds-rainbow-orbit ds-orbit-three" />

                        <div className="ds-brain-glow">
                            <BrainCircuit
                                size={85}
                                strokeWidth={1.2}
                            />
                        </div>

                        <div className="ds-art-icon ds-art-one">
                            <ChartNoAxesCombined size={22} />
                        </div>

                        <div className="ds-art-icon ds-art-two">
                            <Database size={22} />
                        </div>

                        <div className="ds-art-icon ds-art-three">
                            <Target size={22} />
                        </div>

                        <div className="ds-art-icon ds-art-four">
                            <Sparkles size={22} />
                        </div>

                    </div>

                </section>

                {/* PROMPT CARD */}

                <section
                    className="ds-prompt-card"
                    id="analysis-prompt"
                >

                    <div className="ds-prompt-heading">

                        <div className="ds-prompt-icon">
                            <WandSparkles size={24} />
                        </div>

                        <div>
                            <h3>Start a new analysis</h3>

                            <p>
                                Tell your AI Data Scientist what you want to accomplish.
                            </p>
                        </div>

                        <div className="ds-ai-ready">
                            <span />
                            AI READY
                        </div>

                    </div>

                    <textarea
                        value={prompt}
                        onChange={(event) => {
                            setPrompt(event.target.value);
                            setError("");
                        }}
                        placeholder="Describe your data science problem. For example, analyse student performance, discover important factors and build a model to predict results..."
                        disabled={loading}
                    />

                    <div className="ds-examples">

                        <strong>TRY:</strong>

                        {examples.map(example => (

                            <button
                                key={example}
                                onClick={() => {
                                    setPrompt(example);
                                    setError("");
                                }}
                                disabled={loading}
                            >
                                <Rocket size={14} />
                                {example}
                            </button>

                        ))}

                    </div>

                    <div className="ds-prompt-footer">

                        <span>
                            <Activity size={17} />
                            Complete automated ML pipeline
                        </span>

                        <button
                            className="ds-run-button"
                            onClick={handleStartAnalysis}
                            disabled={loading || !prompt.trim()}
                        >

                            {loading ? (
                                <>
                                    <LoaderCircle
                                        size={18}
                                        className="ds-spin"
                                    />
                                    Processing...
                                </>
                            ) : (
                                <>
                                    <Play
                                        size={17}
                                        fill="currentColor"
                                    />
                                    Run Analysis
                                    <ArrowUpRight size={17} />
                                </>
                            )}

                        </button>

                    </div>

                </section>

                {/* ERROR */}

                {error && (
                    <div className="ds-error">
                        <AlertCircle size={20} />
                        <span>{error}</span>
                    </div>
                )}

                {/* REAL BACKEND STATISTICS */}

                {renderWorkspaceStatistics()}

                {/* BEST MODEL */}

                {renderBestModel()}

                {/* MODEL COMPARISON */}

                {renderModelComparison()}

                {/* RECENT PROJECTS */}

                {renderRecentProjects()}

                {/* ANALYSIS OVERVIEW */}

                <div className="ds-section-heading">

                    <div>
                        <h3>Latest Analysis Overview</h3>
                        <p>Your latest workflow results</p>
                    </div>

                    <span>
                        <i />
                        LIVE DATA
                    </span>

                </div>

                <section className="ds-metrics">

                    <div className="ds-metric ds-metric-blue">

                        <div className="ds-metric-top">
                            <Database size={30} />
                            <span>01</span>
                        </div>

                        <p>Dataset Rows</p>

                        <h3>
                            {datasetRows != null
                                ? Number(datasetRows).toLocaleString()
                                : "--"}
                        </h3>

                        <small>Records processed</small>

                        <div className="ds-mini-bars">
                            <i />
                            <i />
                            <i />
                            <i />
                            <i />
                            <i />
                        </div>

                    </div>

                    <div className="ds-metric ds-metric-purple">

                        <div className="ds-metric-top">
                            <ChartNoAxesCombined size={30} />
                            <span>02</span>
                        </div>

                        <p>Features</p>

                        <h3>{featureCount ?? "--"}</h3>

                        <small>ML input variables</small>

                        <ChartNoAxesCombined
                            className="ds-metric-decoration"
                            size={40}
                        />

                    </div>

                    <div className="ds-metric ds-metric-green">

                        <div className="ds-metric-top">
                            <BrainCircuit size={30} />
                            <span>03</span>
                        </div>

                        <p>Best Model</p>

                        <h3 className="ds-model-name">
                            {bestModel ?? "--"}
                        </h3>

                        <small>Selected algorithm</small>

                        <TrendingUp
                            className="ds-metric-decoration"
                            size={40}
                        />

                    </div>

                    <div className="ds-metric ds-metric-orange">

                        <div className="ds-metric-top">
                            <Target size={30} />
                            <span>04</span>
                        </div>

                        <p>Problem Type</p>

                        <h3 className="ds-model-name">
                            {problemType ?? "--"}
                        </h3>

                        <small>Detected ML task</small>

                        <Target
                            className="ds-metric-decoration"
                            size={40}
                        />

                    </div>

                </section>

                {/* WORKFLOW + QUICK ACTIONS */}

                <section className="ds-bottom-grid">

                    <div
                        className="ds-workflow"
                        id="workflow-results"
                    >

                        <div className="ds-workflow-heading">

                            <div>
                                <h3>
                                    <Rocket size={21} />
                                    Workflow Execution
                                </h3>

                                <p>
                                    {workflow?.current_step ||
                                        "Real-time progress of your analysis"}
                                </p>
                            </div>

                            <span
                                className={`ds-workflow-badge ${
                                    workflow?.status || ""
                                }`}
                            >
                                {workflow
                                    ? workflow.status.toUpperCase()
                                    : "READY"}
                            </span>

                        </div>

                        <div className="ds-progress-track">

                            <div
                                className="ds-progress-value"
                                style={{
                                    width: `${Math.min(
                                        100,
                                        Math.max(0, workflow?.progress ?? 0)
                                    )}%`,
                                }}
                            />

                        </div>

                        <div className="ds-progress-label">

                            <span>Overall completion</span>

                            <strong>
                                {workflow?.progress ?? 0}%
                            </strong>

                        </div>

                        {steps.length > 0 ? (

                            <div className="ds-workflow-steps">

                                {steps.map(([name, step]) => (

                                    <div
                                        className="ds-workflow-step"
                                        key={name}
                                    >

                                        {step.status === "completed" ? (

                                            <CheckCircle2
                                                color="#19b981"
                                                size={21}
                                            />

                                        ) : step.status === "running" ? (

                                            <LoaderCircle
                                                className="ds-spin"
                                                color="#9147ed"
                                                size={21}
                                            />

                                        ) : step.status === "failed" ? (

                                            <AlertCircle
                                                color="#e34b6b"
                                                size={21}
                                            />

                                        ) : (

                                            <Circle
                                                color="#aaa7bd"
                                                size={21}
                                            />

                                        )}

                                        <div>
                                            <strong>
                                                {name.replaceAll("_", " ")}
                                            </strong>

                                            <span>{step.status}</span>
                                        </div>

                                    </div>

                                ))}

                            </div>

                        ) : (

                            <div className="ds-empty-workflow">

                                <Activity size={29} />

                                <p>
                                    Your workflow progress will appear here
                                    after you run an analysis.
                                </p>

                            </div>

                        )}

                    </div>

                    {/* QUICK ACTIONS */}

                    <div className="ds-quick-actions">

                        <h3>
                            <Zap size={20} />
                            Quick Actions
                        </h3>

                        <div className="ds-action-grid">

                            <button onClick={scrollToPrompt}>
                                <FolderOpen size={19} />
                                New Analysis
                            </button>

                            <button
                                onClick={() => handleNavigation("Projects")}
                            >
                                <Database size={19} />
                                Explore Projects
                            </button>

                            <button onClick={scrollToWorkflow}>
                                <BarChart3 size={19} />
                                View Results
                            </button>

                            <button
                                disabled={
                                    !workflow ||
                                    workflow.status !== "completed"
                                }
                                onClick={() => handleNavigation("Reports")}
                                title={
                                    !workflow ||
                                    workflow.status !== "completed"
                                        ? "Complete an analysis before generating a report."
                                        : "Open report generation"
                                }
                            >
                                <Download size={19} />
                                Download Report
                            </button>

                        </div>

                    </div>

                </section>

                {/* FOOTER */}

                <footer className="ds-footer">

                    <span>
                        ♥ DatascienceAI · AI Data Science Studio
                    </span>

                    <span>
                        Build&nbsp; • &nbsp;Analyse&nbsp; • &nbsp;Predict&nbsp; • &nbsp;Innovate
                    </span>

                    <span>
                        <BrainCircuit size={16} />
                        Powered by Local AI Models
                    </span>

                </footer>

            </>
        );
    }

    // ========================================
    // MAIN UI
    // ========================================

    return (

        <div className="ds-dashboard">

            {/* SIDEBAR */}

            <aside
                className={`ds-sidebar ${menuOpen ? "open" : ""}`}
            >

                {/* BRAND */}

                <div className="ds-brand">

                    <div className="ds-brand-logo">
                        <BrainCircuit size={29} />
                    </div>

                    <div>
                        <h2>
                            Datascience<span>AI</span>
                        </h2>

                        <p>INTELLIGENCE STUDIO</p>
                    </div>

                    <button
                        className="ds-close-menu"
                        onClick={() => setMenuOpen(false)}
                        aria-label="Close sidebar"
                    >
                        <X size={20} />
                    </button>

                </div>

                {/* NAVIGATION */}

                <div className="ds-sidebar-heading">
                    WORKSPACE
                </div>

                <nav className="ds-navigation">

                    {navigation.map(item => {

                        const Icon = item.icon;

                        return (

                            <button
                                key={item.label}
                                className={`ds-nav-item ${
                                    activePage === item.label ? "active" : ""
                                }`}
                                onClick={() => handleNavigation(item.label)}
                            >

                                <Icon size={20} />

                                <span>{item.label}</span>

                                {activePage === item.label && (
                                    <span className="ds-nav-dot" />
                                )}

                            </button>

                        );
                    })}

                </nav>

                {/* SIDEBAR BOTTOM */}

                <div className="ds-sidebar-bottom">

                    <div className="ds-sidebar-heading">
                        PREFERENCES
                    </div>

                    <button
                        className={`ds-nav-item ${
                            activePage === "Settings" ? "active" : ""
                        }`}
                        onClick={() => handleNavigation("Settings")}
                    >

                        <Settings size={20} />

                        <span>Settings</span>

                        {activePage === "Settings" && (
                            <span className="ds-nav-dot" />
                        )}

                    </button>

                    {/* AI ENGINE */}

                    <div className="ds-engine-card">

                        <div className="ds-engine-icon">
                            <Zap size={22} />
                        </div>

                        <div>
                            <strong>AI Engine</strong>
                            <span>Local Ollama runtime</span>
                        </div>

                        <span className="ds-engine-online">
                            ONLINE
                        </span>

                    </div>

                    {/* USER PROFILE */}

                    <div className="ds-user-profile">

                        <UserAvatar
                            user={user}
                            className="ds-user-avatar"
                        />

                        <div className="ds-user-info">

                            <strong>
                                {user.name || "User"}
                            </strong>

                            <span>{user.email}</span>

                        </div>

                        <button
                            className="ds-logout"
                            onClick={onLogout}
                            title="Logout"
                            aria-label="Logout"
                        >
                            <LogOut size={18} />
                        </button>

                    </div>

                </div>

            </aside>

            {/* MOBILE OVERLAY */}

            {menuOpen && (
                <div
                    className="ds-overlay"
                    onClick={() => setMenuOpen(false)}
                />
            )}

            {/* MAIN CONTENT */}

            <main className="ds-main">

                {/* HEADER */}

                <header className="ds-header">

                    <div className="ds-header-title">

                        <button
                            className="ds-mobile-menu"
                            onClick={() => setMenuOpen(true)}
                            aria-label="Open sidebar"
                        >
                            <Menu size={23} />
                        </button>

                        <div>
                            <h1>{activePage}</h1>
                            <p>Your AI Data Science Studio</p>
                        </div>

                    </div>

                    {/* SEARCH */}

                    <div className="ds-search">

                        <Search size={18} />

                        <input
                            type="text"
                            placeholder="Search projects, datasets..."
                            aria-label="Search projects and datasets"
                        />

                    </div>

                    {/* HEADER RIGHT */}

                    <div className="ds-header-right">

                        <div className="ds-system-status">
                            <span />
                            System Operational
                        </div>

                        <UserAvatar
                            user={user}
                            className="ds-header-avatar"
                        />

                    </div>

                </header>

                {/* ACTIVE PAGE */}

                <div className="ds-content">
                    {renderPage()}
                </div>

            </main>

        </div>

    );
}

export default Dashboard;