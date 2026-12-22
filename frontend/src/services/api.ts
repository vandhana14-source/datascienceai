const API_BASE_URL =
    import.meta.env.VITE_API_BASE_URL ||
    "http://127.0.0.1:8000/api";

// ========================================
// AUTHENTICATION
// ========================================

const TOKEN_KEY = "datascienceai_access_token";
const USER_KEY = "datascienceai_user";
export const AUTH_SESSION_EXPIRED_EVENT = "datascienceai:auth-session-expired";

export interface AuthUser {
    email: string;
    name: string;
    picture?: string;
    google_id: string;
}

export interface AuthResponse {
    status: string;
    message: string;
    access_token: string;
    token_type: string;
    user: AuthUser;
}

export function saveSession(auth: AuthResponse): void {
    sessionStorage.setItem(TOKEN_KEY, auth.access_token);
    sessionStorage.setItem(USER_KEY, JSON.stringify(auth.user));
}

export function getAccessToken(): string | null {
    return sessionStorage.getItem(TOKEN_KEY);
}

export function getCurrentUser(): AuthUser | null {
    const storedUser = sessionStorage.getItem(USER_KEY);

    if (!storedUser) return null;

    try {
        return JSON.parse(storedUser) as AuthUser;
    } catch {
        return null;
    }
}

export function clearSession(): void {
    sessionStorage.removeItem(TOKEN_KEY);
    sessionStorage.removeItem(USER_KEY);
}

function handleUnauthorized(response: Response): void {
    if (response.status !== 401) return;

    clearSession();
    window.dispatchEvent(new Event(AUTH_SESSION_EXPIRED_EVENT));
}

export async function authenticateGoogle(
    credential: string
): Promise<AuthResponse> {
    const response = await fetch(`${API_BASE_URL}/auth/google`, {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
        },
        body: JSON.stringify({ credential }),
    });

    const result = await handleResponse<AuthResponse>(response);

    saveSession(result);

    return result;
}

// ========================================
// COMMON API HANDLER
// ========================================

async function apiRequest<T>(
    endpoint: string,
    options: RequestInit = {}
): Promise<T> {
    const token = getAccessToken();

    const headers = new Headers(options.headers);

    if (
        options.body &&
        !(options.body instanceof FormData) &&
        !headers.has("Content-Type")
    ) {
        headers.set("Content-Type", "application/json");
    }

    if (token) {
        headers.set("Authorization", `Bearer ${token}`);
    }

    const response = await fetch(`${API_BASE_URL}${endpoint}`, {
        ...options,
        headers,
    });

    handleUnauthorized(response);

    return handleResponse<T>(response);
}

async function handleResponse<T>(
    response: Response
): Promise<T> {
    if (!response.ok) {
        let message = "Something went wrong.";

        try {
            const errorData = await response.json();

            message =
                errorData.detail ||
                errorData.message ||
                message;
        } catch {
            message = response.statusText || message;
        }

        throw new Error(
            `API Error (${response.status}): ${message}`
        );
    }

    if (response.status === 204) {
        return undefined as T;
    }

    return response.json() as Promise<T>;
}

// ========================================
// HEALTH CHECK
// ========================================

export interface HealthResponse {
    status: string;
    message: string;
}

export interface SystemInfo {
    status: string;
    project: string;
    python_version: string;
    platform: string;
    [key: string]: any;
}

export async function checkBackend(): Promise<HealthResponse> {
    return apiRequest<HealthResponse>("/health");
}

export async function checkBackendHealth(): Promise<HealthResponse> {
    return checkBackend();
}

export async function getSystemInfo(): Promise<SystemInfo> {
    return apiRequest<SystemInfo>("/system/info");
}

// ========================================
// DATASET DISCOVERY
// ========================================

export interface DatasetDiscoveryResponse {
    status: string;
    total_datasets_found: number;
    datasets: any[];
    source_summary?: Record<string, number>;
    [key: string]: any;
}

export async function discoverDatasets(
    prompt: string
): Promise<DatasetDiscoveryResponse> {
    return apiRequest<DatasetDiscoveryResponse>(
        "/datasets/discover",
        {
            method: "POST",
            body: JSON.stringify({ prompt }),
        }
    );
}

// ========================================
// DATASET COLLECTION
// ========================================

export async function collectDataset(prompt: string) {
    return apiRequest<any>(
        "/datasets/collect",
        {
            method: "POST",
            body: JSON.stringify({ prompt }),
        }
    );
}

// ========================================
// WORKFLOW TYPES
// ========================================

export interface WorkflowResponse {
    job_id: string;
    status: string;
    message: string;
}

export interface WorkflowStep {
    status: string;
    result: any;
    error: string | null;
}

export interface WorkflowStatus {
    job_id: string;
    prompt: string;
    status: string;
    progress: number;
    current_step: string;
    steps: Record<string, WorkflowStep>;
    results: Record<string, any>;
    error: string | null;
}

// ========================================
// START AUTOMATED WORKFLOW
// ========================================

export async function startWorkflow(
    prompt: string,
    model?: string
): Promise<WorkflowResponse> {
    return apiRequest<WorkflowResponse>(
        "/workflow/start",
        {
            method: "POST",
            body: JSON.stringify({
                prompt,
                model,
            }),
        }
    );
}

// ========================================
// GET WORKFLOW STATUS
// ========================================

export async function getWorkflowStatus(
    jobId: string
): Promise<WorkflowStatus> {
    return apiRequest<WorkflowStatus>(
        `/workflow/${encodeURIComponent(jobId)}`
    );
}

// ========================================
// MONITOR WORKFLOW PROGRESS
// ========================================

export async function monitorWorkflow(
    jobId: string,
    onUpdate: (workflow: WorkflowStatus) => void
): Promise<WorkflowStatus> {
    const maximumAttempts = 900;

    for (let attempt = 0; attempt < maximumAttempts; attempt++) {
        const workflow = await getWorkflowStatus(jobId);

        onUpdate(workflow);

        if (
            workflow.status === "completed" ||
            workflow.status === "failed"
        ) {
            return workflow;
        }

        await new Promise(resolve => setTimeout(resolve, 2000));
    }

    throw new Error(
        "Workflow monitoring timed out. Check the backend job status."
    );
}

// ========================================
// PREDICTION TYPES
// ========================================

export interface PredictionResponse {
    status: string;
    prediction_id: string;
    total_predictions: number;
    results: any[];
    download_file: string;
}

// ========================================
// GENERATE SINGLE / BATCH PREDICTIONS
// ========================================

export async function generatePredictions(
    modelPath: string,
    data: Record<string, any> | Record<string, any>[]
): Promise<PredictionResponse> {
    return apiRequest<PredictionResponse>(
        "/predictions/generate",
        {
            method: "POST",
            body: JSON.stringify({
                model_path: modelPath,
                data,
            }),
        }
    );
}

// ========================================
// PREDICTION HISTORY
// ========================================

export interface PredictionHistoryResponse {
    status: string;
    history: any[];
}

export async function getPredictionHistory():
    Promise<PredictionHistoryResponse> {
    return apiRequest<PredictionHistoryResponse>(
        "/predictions/history"
    );
}

// ========================================
// DOWNLOAD HELPERS
// ========================================

async function downloadFile(
    endpoint: string,
    filename: string
): Promise<void> {
    const token = getAccessToken();

    const headers = new Headers();

    if (token) {
        headers.set("Authorization", `Bearer ${token}`);
    }

    const response = await fetch(
        `${API_BASE_URL}${endpoint}`,
        { headers }
    );

    handleUnauthorized(response);

    if (!response.ok) {
        throw new Error(
            `Download failed: ${response.statusText}`
        );
    }

    const blob = await response.blob();

    const objectURL = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = objectURL;
    link.download = filename;

    document.body.appendChild(link);

    link.click();

    link.remove();

    URL.revokeObjectURL(objectURL);
}

// ========================================
// DOWNLOAD PREDICTION CSV
// ========================================

export function getPredictionDownloadURL(
    filename: string
): string {
    return `${API_BASE_URL}/predictions/download/${encodeURIComponent(filename)}`;
}

export async function downloadPrediction(
    filename: string
): Promise<void> {
    return downloadFile(
        `/predictions/download/${encodeURIComponent(filename)}`,
        filename
    );
}

// ========================================
// DOWNLOAD EVALUATION REPORT
// ========================================

export function getReportDownloadURL(
    filename: string
): string {
    return `${API_BASE_URL}/reports/download/${encodeURIComponent(filename)}`;
}

export async function downloadReport(
    filename: string
): Promise<void> {
    return downloadFile(
        `/reports/download/${encodeURIComponent(filename)}`,
        filename
    );
}

// ========================================
// REPORT TYPES
// ========================================

export interface ReportResponse {
    status: string;
    message: string;
    filename: string;
    download_url: string;
}

export interface ReportRequest {
    job_id: string;
}

// ========================================
// REPORT API
// ========================================

export async function generateReport(
    jobId: string
): Promise<ReportResponse> {
    return apiRequest<ReportResponse>(
        "/reports/generate",
        {
            method: "POST",
            body: JSON.stringify({
                job_id: jobId,
            }),
        }
    );
}

// ========================================
// PROJECT TYPES
// ========================================

export interface Project {
    id: number;
    job_id: string;
    prompt: string;
    status: string;
    progress: number;
    current_step: string;
    created_at: string | null;
    updated_at: string | null;
}

export interface ProjectListResponse {
    status: string;
    total: number;
    projects: Project[];
}

export interface ProjectDetailsResponse {
    status: string;
    project: Project & {
        results: Record<string, any> | null;
        error: string | null;
    };
}

export interface DeleteProjectResponse {
    status: string;
    message: string;
    job_id: string;
}

// ========================================
// PROJECT API
// ========================================

export async function getProjects(): Promise<ProjectListResponse> {
    return apiRequest<ProjectListResponse>("/projects");
}

export async function getProjectDetails(
    jobId: string
): Promise<ProjectDetailsResponse> {
    return apiRequest<ProjectDetailsResponse>(
        `/projects/${encodeURIComponent(jobId)}`
    );
}

export async function deleteProject(
    jobId: string
): Promise<DeleteProjectResponse> {
    return apiRequest<DeleteProjectResponse>(
        `/projects/${encodeURIComponent(jobId)}`,
        {
            method: "DELETE",
        }
    );
}

// ========================================
// MODEL MANAGEMENT API
// ========================================

export interface ModelMetric {
    accuracy?: number;
    precision_weighted?: number;
    recall_weighted?: number;
    f1_weighted?: number;
    mae?: number;
    mse?: number;
    rmse?: number;
    r2?: number;
}

export interface ModelComparison {
    model_name: string;
    status: string;
    metrics?: ModelMetric;
    selection_score?: number;
    error?: string;
}

export interface TrainedModel {
    job_id: string;
    project_name: string;
    model_name: string;
    problem_type: string;
    model_filename: string;
    model_path: string;
    training_rows: number;
    testing_rows: number;
    metrics: ModelMetric;
    model_comparison: ModelComparison[];
    created_at: string | null;
}

export interface ModelListResponse {
    status: string;
    total: number;
    models: TrainedModel[];
}

export async function getModels(): Promise<ModelListResponse> {
    return apiRequest<ModelListResponse>("/models");
}

export function getModelDownloadURL(filename: string): string {
    return `${API_BASE_URL}/models/download/${encodeURIComponent(filename)}`;
}
// ========================================
// PROJECT-SPECIFIC DASHBOARD API
// ========================================

export interface ProjectDashboardResponse {
    status: string;

    project: Project;

    dataset: {
        name: string;
        source?: string;
        filename?: string;
        rows?: number;
        columns?: number;
        inspection?: Record<string, any>;
    };

    preprocessing: Record<string, any>;

    eda: {
        charts: Array<{
            name: string;
            file_path: string;
        }>;
        [key: string]: any;
    };

    features: Record<string, any>;

    automl: {
        best_model?: string;
        best_model_details?: Record<string, any>;
        saved_models: any[];
        model_comparison: any[];
        [key: string]: any;
    };

    evaluation: Record<string, any>;

    report: {
        available: boolean;
        filename: string | null;
        download_url: string | null;
        file_size_bytes: number | null;
    };

    summary: {
        dataset_available: boolean;
        preprocessing_available: boolean;
        eda_available: boolean;
        features_available: boolean;
        automl_available: boolean;
        evaluation_available: boolean;
        visualization_count: number;
        trained_model_count: number;
        report_available: boolean;
    };
}

export async function getProjectDashboard(
    jobId: string
): Promise<ProjectDashboardResponse> {
    return apiRequest<ProjectDashboardResponse>(
        `/projects/${encodeURIComponent(jobId)}/dashboard`
    );
}
// ========================================
// PREDICTION MANAGEMENT API
// ========================================

export interface ModelFeaturesResponse {
    status: string;
    model_filename: string;
    features: string[];
}

export interface PredictionResult {
    prediction_id: string;
    timestamp: string;
    prediction?: string | number;
    [key: string]: any;
}

export interface PredictionGenerationResponse {
    status: string;
    prediction_id: string;
    total_predictions: number;
    results: PredictionResult[];
    download_file: string;
}

export interface PredictionHistoryRecord {
    prediction_id: string;
    timestamp: string;
    prediction_type: string;
    model_path: string;
    input_rows: number;
    output_file: string;
    predictions: PredictionResult[];
}

export async function getModelFeatures(
    filename: string
): Promise<ModelFeaturesResponse> {
    return apiRequest<ModelFeaturesResponse>(
        `/models/features/${encodeURIComponent(filename)}`
    );
}

export async function generatePredictionRequest(
    modelPath: string,
    data: Record<string, any> | Record<string, any>[]
): Promise<PredictionGenerationResponse> {
    return apiRequest<PredictionGenerationResponse>(
        "/predictions/generate",
        {
            method: "POST",
            body: JSON.stringify({
                model_path: modelPath,
                data,
            }),
        }
    );
}

export async function getPredictionHistoryRecords(): Promise<{
    status: string;
    history: PredictionHistoryRecord[];
}> {
    return apiRequest<{
        status: string;
        history: PredictionHistoryRecord[];
    }>("/predictions/history");
}

export function getPredictionCSVURL(filename: string): string {
    return `${API_BASE_URL}/predictions/download/${encodeURIComponent(filename)}`;
}

// ========================================
// SETTINGS API
// ========================================

export interface OllamaModelRole {
    model: string;
    installed: boolean;
}

export interface OllamaStatus {
    status: string;
    ollama_connected: boolean;
    ollama_url: string;
    total_installed: number;
    installed_models: string[];
    model_roles: Record<string, OllamaModelRole>;
    message?: string;
}

export interface OllamaRefreshResponse {
    status: string;
    message: string;
    total_installed: number;
    installed_models: string[];
}

export async function getOllamaStatus(): Promise<OllamaStatus> {
    return apiRequest<OllamaStatus>(
        "/settings/ollama/status"
    );
}

export async function refreshOllamaModels(): Promise<OllamaRefreshResponse> {
    return apiRequest<OllamaRefreshResponse>(
        "/settings/ollama/refresh",
        {
            method: "POST",
        }
    );
}

// ========================================
// DASHBOARD OVERVIEW API
// ========================================

export interface DashboardStatistics {
    total_projects: number;
    completed_projects: number;
    running_projects: number;
    failed_projects: number;
    total_datasets: number;
    total_models: number;
    classification_models: number;
    regression_models: number;
    best_accuracy: number | null;
}

export interface DashboardBestModel {
    job_id: string;
    project_name: string;
    model_name: string;
    problem_type: string;
    metrics: ModelMetric;
}

export interface DashboardComparison {
    model_name: string;
    accuracy: number | null;
    precision: number | null;
    recall: number | null;
    f1_score: number | null;
    status: string;
}

export interface DashboardRecentProject {
    job_id: string;
    prompt: string;
    status: string;
    progress: number;
    current_step: string;
    created_at: string | null;
}

export interface DashboardOverviewResponse {
    status: string;
    statistics: DashboardStatistics;
    best_model: TrainedModel | null;
    model_comparison: DashboardComparison[];
    recent_projects: DashboardRecentProject[];
}

export async function getDashboardOverview():
    Promise<DashboardOverviewResponse> {
    return apiRequest<DashboardOverviewResponse>(
        "/dashboard/overview"
    );
}

// ========================================
// AI ASSISTANT API
// ========================================

export interface AssistantMessage {
    role: "user" | "assistant";
    content: string;
}

export interface AssistantChatRequest {
    message: string;
    job_id?: string | null;
    task?: string;
    model?: string | null;
    history?: AssistantMessage[];
}

export interface AssistantPerformance {
    load_duration: number;
    prompt_tokens: number;
    generated_tokens: number;
    generation_time: number;
    tokens_per_second?: number;
}

export interface AssistantChatResponse {
    status: string;
    message: string;
    job_id: string | null;
    model: string;
    task: string;
    response: string;
    response_time: number;
    performance: AssistantPerformance;
}

export async function chatWithAssistant(
    request: AssistantChatRequest
): Promise<AssistantChatResponse> {
    return apiRequest<AssistantChatResponse>(
        "/assistant/chat",
        {
            method: "POST",
            body: JSON.stringify(request),
        }
    );
}

// ========================================
// AI ASSISTANT STREAMING API
// ========================================

export interface AssistantStreamRequest {
    message: string;
    job_id?: string | null;
    task?: string;
    model?: string | null;
    history?: AssistantMessage[];
}

export interface AssistantStreamEvent {
    type: "token" | "metadata" | "done" | "error";

    content?: string;
    message?: string;

    job_id?: string | null;
    task?: string;

    model?: string;
    response_time?: number;

    performance?: AssistantPerformance;
}

export async function streamAssistantResponse(
    request: AssistantStreamRequest,
    onToken: (content: string) => void,
    onComplete?: () => void,
    signal?: AbortSignal,
    onMetadata?: (metadata: AssistantStreamEvent) => void
): Promise<void> {
    const token = getAccessToken();

    const response = await fetch(
        `${API_BASE_URL}/assistant/chat`,
        {
            method: "POST",

            headers: {
                "Content-Type": "application/json",

                ...(token
                    ? { Authorization: `Bearer ${token}` }
                    : {}),
            },

            body: JSON.stringify(request),
            signal,
        }
    );

    handleUnauthorized(response);

    if (!response.ok) {
        let errorMessage = "Unable to connect to AI Assistant.";

        try {
            const error = await response.json();

            errorMessage =
                error.detail ||
                error.message ||
                errorMessage;
        } catch {
            // Keep default error message.
        }

        throw new Error(errorMessage);
    }

    if (!response.body) {
        throw new Error(
            "Streaming is not supported by this response."
        );
    }

    const reader = response.body.getReader();

    const decoder = new TextDecoder();

    let buffer = "";

    // ----------------------------------
    // PROCESS SSE EVENT
    // ----------------------------------

    function processEvent(event: string): void {
        const dataLines = event
            .split(/\r?\n/)
            .filter(line => line.startsWith("data:"));

        if (dataLines.length === 0) return;

        const jsonText = dataLines
            .map(line => line.slice(5).trim())
            .join("\n");

        if (!jsonText) return;

        let data: AssistantStreamEvent;

        try {
            data = JSON.parse(jsonText) as AssistantStreamEvent;
        } catch {
            throw new Error("Invalid streaming response received from the server.");
        }

        switch (data.type) {
            case "token":
                if (data.content) {
                    onToken(data.content);
                }
                break;

            case "metadata":
                onMetadata?.(data);
                break;

            case "done":
                onComplete?.();
                break;

            case "error":
                throw new Error(
                    data.message || "AI generation failed."
                );

            default:
                break;
        }
    }

    // ----------------------------------
    // READ STREAM
    // ----------------------------------

    try {
        while (true) {
            const { value, done } = await reader.read();

            if (done) break;

            buffer += decoder.decode(value, {
                stream: true,
            });

            const events = buffer.split(/\r?\n\r?\n/);

            buffer = events.pop() || "";

            for (const event of events) {
                processEvent(event);
            }
        }

        // Flush remaining decoder content.
        buffer += decoder.decode();

        // Process final event if no blank-line delimiter exists.
        if (buffer.trim()) {
            processEvent(buffer);
        }

    } finally {
        reader.releaseLock();
    }
}

// ========================================
// AI ASSISTANT MODEL SELECTION
// ========================================

export interface AssistantModel {
    name: string;
    installed: boolean;
    recommended_tasks: string[];
}

export interface AssistantModelsResponse {
    status: string;
    total: number;
    models: AssistantModel[];
    default: string;
}

export async function getAssistantModels():
    Promise<AssistantModelsResponse> {
    const ollama = await getOllamaStatus();

    const models = ollama.installed_models.map(name => ({
        name,
        installed: true,
        recommended_tasks: [],
    }));

    return {
        status: ollama.ollama_connected ? "success" : "error",
        total: models.length,
        models,
        default: "auto",
    };
}
