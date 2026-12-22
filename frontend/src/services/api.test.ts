import { beforeEach, describe, expect, it, vi } from "vitest";

import {
    AUTH_SESSION_EXPIRED_EVENT,
    saveSession,
    getAccessToken,
    getCurrentUser,
    clearSession,
    authenticateGoogle,
    checkBackend,
    checkBackendHealth,
    getSystemInfo,
    discoverDatasets,
    collectDataset,
    startWorkflow,
    getWorkflowStatus,
    monitorWorkflow,
    generatePredictions,
    getPredictionHistory,
    getPredictionDownloadURL,
    getReportDownloadURL,
    generateReport,
    getProjects,
    getProjectDetails,
    deleteProject,
    getModels,
    getModelFeatures,
    getOllamaStatus,
    refreshOllamaModels,
    getDashboardOverview,
    chatWithAssistant,
    getAssistantModels
} from "./api";

const mockFetch = vi.fn();

const testUser = {
    email: "test@example.com",
    name: "Test User",
    google_id: "google-test-123"
};

const authResponse = {
    status: "success",
    message: "Authentication successful",
    access_token: "test-access-token",
    token_type: "bearer",
    user: testUser
};

function mockResponse(
    data: unknown,
    status = 200,
    statusText = "OK"
): Response {
    return {
        ok: status >= 200 && status < 300,
        status,
        statusText,
        json: vi.fn().mockResolvedValue(data),
        blob: vi.fn().mockResolvedValue(
            new Blob(["test content"])
        )
    } as unknown as Response;
}

describe("API Service Tests", () => {

    beforeEach(() => {
        sessionStorage.clear();
        mockFetch.mockReset();
        vi.stubGlobal("fetch", mockFetch);
    });

    // =====================================
    // AUTHENTICATION
    // =====================================

    describe("Authentication", () => {

        it("should save authentication session", () => {
            saveSession(authResponse);

            expect(getAccessToken()).toBe(
                "test-access-token"
            );

            expect(getCurrentUser()).toEqual(testUser);
        });

        it("should return null when no session exists", () => {
            expect(getAccessToken()).toBeNull();
            expect(getCurrentUser()).toBeNull();
        });

        it("should clear authentication session", () => {
            saveSession(authResponse);

            clearSession();

            expect(getAccessToken()).toBeNull();
            expect(getCurrentUser()).toBeNull();
        });

        it("should handle invalid stored user JSON", () => {
            sessionStorage.setItem(
                "datascienceai_user",
                "invalid-json"
            );

            expect(getCurrentUser()).toBeNull();
        });

        it("should authenticate using Google credential", async () => {
            mockFetch.mockResolvedValue(
                mockResponse(authResponse)
            );

            const result = await authenticateGoogle(
                "google-credential"
            );

            expect(mockFetch).toHaveBeenCalledWith(
                "http://127.0.0.1:8000/api/auth/google",
                expect.objectContaining({
                    method: "POST",
                    body: JSON.stringify({
                        credential: "google-credential"
                    })
                })
            );

            expect(result).toEqual(authResponse);
            expect(getAccessToken()).toBe(
                "test-access-token"
            );
        });

    });

    // =====================================
    // COMMON API HANDLING
    // =====================================

    describe("Common API Handling", () => {

        it("should include authorization token", async () => {
            saveSession(authResponse);

            mockFetch.mockResolvedValue(
                mockResponse({
                    status: "success",
                    message: "Backend online"
                })
            );

            await checkBackend();

            expect(mockFetch).toHaveBeenCalledWith(
                "http://127.0.0.1:8000/api/health",
                expect.objectContaining({
                    headers: expect.any(Headers)
                })
            );

            const options = mockFetch.mock.calls[0][1];

            expect(
                options.headers.get("Authorization")
            ).toBe("Bearer test-access-token");
        });

        it("should handle HTTP 500 errors", async () => {
            mockFetch.mockResolvedValue(
                mockResponse(
                    { detail: "Internal server error" },
                    500,
                    "Internal Server Error"
                )
            );

            await expect(checkBackend()).rejects.toThrow(
                "API Error (500): Internal server error"
            );
        });

        it("should handle HTTP 401 errors", async () => {
            mockFetch.mockResolvedValue(
                mockResponse(
                    { detail: "Not authenticated" },
                    401,
                    "Unauthorized"
                )
            );

            await expect(checkBackend()).rejects.toThrow(
                "API Error (401): Not authenticated"
            );
        });

        it("should clear an expired session and notify the app on HTTP 401", async () => {
            saveSession(authResponse);

            const onSessionExpired = vi.fn();
            window.addEventListener(
                AUTH_SESSION_EXPIRED_EVENT,
                onSessionExpired
            );

            mockFetch.mockResolvedValue(
                mockResponse(
                    { detail: "Invalid or expired authentication token." },
                    401,
                    "Unauthorized"
                )
            );

            await expect(checkBackend()).rejects.toThrow(
                "API Error (401): Invalid or expired authentication token."
            );

            expect(getAccessToken()).toBeNull();
            expect(getCurrentUser()).toBeNull();
            expect(onSessionExpired).toHaveBeenCalledOnce();

            window.removeEventListener(
                AUTH_SESSION_EXPIRED_EVENT,
                onSessionExpired
            );
        });

        it("should handle HTTP 204 responses", async () => {
            mockFetch.mockResolvedValue(
                mockResponse(undefined, 204, "No Content")
            );

            const result = await deleteProject("job-123");

            expect(result).toBeUndefined();
        });

    });

    // =====================================
    // BACKEND HEALTH
    // =====================================

    describe("Backend Health", () => {

        it("should check backend connection", async () => {
            const response = {
                status: "success",
                message: "Backend online"
            };

            mockFetch.mockResolvedValue(
                mockResponse(response)
            );

            await expect(checkBackend()).resolves.toEqual(
                response
            );
        });

        it("should support backend health alias", async () => {
            mockFetch.mockResolvedValue(
                mockResponse({
                    status: "success",
                    message: "Healthy"
                })
            );

            const result = await checkBackendHealth();

            expect(result.status).toBe("success");
        });

        it("should retrieve system information", async () => {
            const systemInfo = {
                status: "success",
                project: "DatascienceAI",
                python_version: "3.10.11",
                platform: "Windows"
            };

            mockFetch.mockResolvedValue(
                mockResponse(systemInfo)
            );

            const result = await getSystemInfo();

            expect(result).toEqual(systemInfo);
        });

    });

    // =====================================
    // DATASET API
    // =====================================

    describe("Dataset API", () => {

        it("should discover datasets", async () => {
            const response = {
                status: "success",
                total_datasets_found: 2,
                datasets: [
                    { name: "Iris" },
                    { name: "Titanic" }
                ]
            };

            mockFetch.mockResolvedValue(
                mockResponse(response)
            );

            const result = await discoverDatasets(
                "Find classification datasets"
            );

            expect(result.total_datasets_found).toBe(2);

            expect(mockFetch).toHaveBeenCalledWith(
                "http://127.0.0.1:8000/api/datasets/discover",
                expect.objectContaining({
                    method: "POST",
                    body: JSON.stringify({
                        prompt: "Find classification datasets"
                    })
                })
            );
        });

        it("should collect a dataset", async () => {
            mockFetch.mockResolvedValue(
                mockResponse({
                    status: "success",
                    dataset_name: "iris.csv"
                })
            );

            const result = await collectDataset(
                "Collect Iris dataset"
            );

            expect(result.status).toBe("success");
        });

    });

    // =====================================
    // WORKFLOW API
    // =====================================

    describe("Workflow API", () => {

        it("should start automated workflow", async () => {
            const response = {
                job_id: "job-123",
                status: "running",
                message: "Workflow started"
            };

            mockFetch.mockResolvedValue(
                mockResponse(response)
            );

            const result = await startWorkflow(
                "Analyze Iris dataset",
                "llama3.2"
            );

            expect(result.job_id).toBe("job-123");

            expect(mockFetch).toHaveBeenCalledWith(
                "http://127.0.0.1:8000/api/workflow/start",
                expect.objectContaining({
                    method: "POST",
                    body: JSON.stringify({
                        prompt: "Analyze Iris dataset",
                        model: "llama3.2"
                    })
                })
            );
        });

        it("should retrieve workflow status", async () => {
            mockFetch.mockResolvedValue(
                mockResponse({
                    job_id: "job-123",
                    prompt: "Analyze Iris",
                    status: "completed",
                    progress: 100,
                    current_step: "completed",
                    steps: {},
                    results: {},
                    error: null
                })
            );

            const result = await getWorkflowStatus(
                "job-123"
            );

            expect(result.status).toBe("completed");
        });

        it("should monitor completed workflow", async () => {
            const completedWorkflow = {
                job_id: "job-123",
                prompt: "Analyze Iris",
                status: "completed",
                progress: 100,
                current_step: "completed",
                steps: {},
                results: {},
                error: null
            };

            mockFetch.mockResolvedValue(
                mockResponse(completedWorkflow)
            );

            const onUpdate = vi.fn();

            const result = await monitorWorkflow(
                "job-123",
                onUpdate
            );

            expect(result.status).toBe("completed");
            expect(onUpdate).toHaveBeenCalledOnce();
        });

    });

    // =====================================
    // PREDICTION API
    // =====================================

    describe("Prediction API", () => {

        it("should generate predictions", async () => {
            mockFetch.mockResolvedValue(
                mockResponse({
                    status: "success",
                    prediction_id: "pred-123",
                    total_predictions: 1,
                    results: [
                        { prediction: "setosa" }
                    ],
                    download_file: "predictions.csv"
                })
            );

            const result = await generatePredictions(
                "model.joblib",
                { sepal_length: 5.1 }
            );

            expect(result.prediction_id).toBe("pred-123");
            expect(result.total_predictions).toBe(1);
        });

        it("should retrieve prediction history", async () => {
            mockFetch.mockResolvedValue(
                mockResponse({
                    status: "success",
                    history: []
                })
            );

            const result = await getPredictionHistory();

            expect(result.history).toEqual([]);
        });

        it("should generate correct prediction download URL", () => {
            expect(
                getPredictionDownloadURL("results.csv")
            ).toBe(
                "http://127.0.0.1:8000/api/predictions/download/results.csv"
            );
        });

    });

    // =====================================
    // REPORT API
    // =====================================

    describe("Report API", () => {

        it("should generate report", async () => {
            mockFetch.mockResolvedValue(
                mockResponse({
                    status: "success",
                    message: "Report generated",
                    filename: "report.pdf",
                    download_url: "/reports/download/report.pdf"
                })
            );

            const result = await generateReport("job-123");

            expect(result.filename).toBe("report.pdf");
        });

        it("should generate correct report download URL", () => {
            expect(
                getReportDownloadURL("report.pdf")
            ).toBe(
                "http://127.0.0.1:8000/api/reports/download/report.pdf"
            );
        });

    });

    // =====================================
    // PROJECT API
    // =====================================

    describe("Project API", () => {

        it("should retrieve projects", async () => {
            mockFetch.mockResolvedValue(
                mockResponse({
                    status: "success",
                    total: 0,
                    projects: []
                })
            );

            const result = await getProjects();

            expect(result.total).toBe(0);
            expect(result.projects).toEqual([]);
        });

        it("should retrieve project details", async () => {
            mockFetch.mockResolvedValue(
                mockResponse({
                    status: "success",
                    project: {
                        job_id: "job-123",
                        prompt: "Analyze data",
                        status: "completed"
                    }
                })
            );

            const result = await getProjectDetails(
                "job-123"
            );

            expect(result.project.job_id).toBe("job-123");
        });

        it("should delete project", async () => {
            mockFetch.mockResolvedValue(
                mockResponse({
                    status: "success",
                    message: "Deleted",
                    job_id: "job-123"
                })
            );

            const result = await deleteProject("job-123");

            expect(result.status).toBe("success");

            expect(mockFetch.mock.calls[0][1].method).toBe(
                "DELETE"
            );
        });

    });

    // =====================================
    // MODEL API
    // =====================================

    describe("Model API", () => {

        it("should retrieve trained models", async () => {
            mockFetch.mockResolvedValue(
                mockResponse({
                    status: "success",
                    total: 0,
                    models: []
                })
            );

            const result = await getModels();

            expect(result.models).toEqual([]);
        });

        it("should retrieve model features", async () => {
            mockFetch.mockResolvedValue(
                mockResponse({
                    status: "success",
                    model_filename: "model.joblib",
                    features: ["age", "salary"]
                })
            );

            const result = await getModelFeatures(
                "model.joblib"
            );

            expect(result.features).toEqual([
                "age",
                "salary"
            ]);
        });

    });

    // =====================================
    // OLLAMA SETTINGS
    // =====================================

    describe("Ollama Settings", () => {

        it("should retrieve Ollama status", async () => {
            mockFetch.mockResolvedValue(
                mockResponse({
                    status: "success",
                    ollama_connected: true,
                    ollama_url: "http://127.0.0.1:11434",
                    total_installed: 1,
                    installed_models: ["llama3.2"],
                    model_roles: {}
                })
            );

            const result = await getOllamaStatus();

            expect(result.ollama_connected).toBe(true);
        });

        it("should refresh Ollama models", async () => {
            mockFetch.mockResolvedValue(
                mockResponse({
                    status: "success",
                    message: "Models refreshed",
                    total_installed: 1,
                    installed_models: ["llama3.2"]
                })
            );

            const result = await refreshOllamaModels();

            expect(result.status).toBe("success");
        });

        it("should retrieve assistant models from Ollama", async () => {
            mockFetch.mockResolvedValue(
                mockResponse({
                    status: "success",
                    ollama_connected: true,
                    ollama_url: "http://127.0.0.1:11434",
                    total_installed: 2,
                    installed_models: [
                        "llama3.2",
                        "qwen3.5:4b"
                    ],
                    model_roles: {}
                })
            );

            const result = await getAssistantModels();

            expect(result.total).toBe(2);
            expect(result.default).toBe("auto");
            expect(result.models[0].name).toBe("llama3.2");
        });

    });

    // =====================================
    // DASHBOARD API
    // =====================================

    describe("Dashboard API", () => {

        it("should retrieve dashboard overview", async () => {
            mockFetch.mockResolvedValue(
                mockResponse({
                    status: "success",
                    statistics: {
                        total_projects: 3,
                        completed_projects: 3,
                        running_projects: 0,
                        failed_projects: 0,
                        total_datasets: 4,
                        total_models: 26,
                        classification_models: 16,
                        regression_models: 10,
                        best_accuracy: 0.9667
                    },
                    best_model: null,
                    model_comparison: [],
                    recent_projects: []
                })
            );

            const result = await getDashboardOverview();

            expect(
                result.statistics.total_projects
            ).toBe(3);

            expect(
                result.statistics.best_accuracy
            ).toBe(0.9667);
        });

    });

    // =====================================
    // AI ASSISTANT API
    // =====================================

    describe("AI Assistant API", () => {

        it("should send assistant chat request", async () => {
            mockFetch.mockResolvedValue(
                mockResponse({
                    status: "success",
                    message: "Response generated",
                    job_id: null,
                    model: "llama3.2",
                    task: "general",
                    response: "Hello!",
                    response_time: 1.2,
                    performance: {
                        load_duration: 0,
                        prompt_tokens: 10,
                        generated_tokens: 5,
                        generation_time: 1.2
                    }
                })
            );

            const result = await chatWithAssistant({
                message: "Hello"
            });

            expect(result.response).toBe("Hello!");
            expect(result.model).toBe("llama3.2");
        });

    });

});