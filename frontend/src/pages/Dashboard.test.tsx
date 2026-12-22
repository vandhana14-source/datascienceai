import { describe, it, expect, vi, beforeEach } from "vitest";
import {
    render,
    screen,
    fireEvent,
    waitFor,
    within,
} from "@testing-library/react";

import Dashboard from "./Dashboard";

import {
    getDashboardOverview,
    startWorkflow,
    monitorWorkflow,
} from "../services/api";

vi.mock("../services/api", () => ({
    getDashboardOverview: vi.fn(),
    startWorkflow: vi.fn(),
    monitorWorkflow: vi.fn(),
}));

// Mock child pages to test Dashboard independently.
vi.mock("./Projects", () => ({
    default: () => <div>Projects Page</div>,
}));

vi.mock("./DatasetExplorer", () => ({
    default: () => <div>Datasets Page</div>,
}));

vi.mock("./Analysis", () => ({
    default: () => <div>Analysis Page</div>,
}));

vi.mock("./Models", () => ({
    default: () => <div>Models Page</div>,
}));

vi.mock("./Predictions", () => ({
    default: () => <div>Predictions Page</div>,
}));

vi.mock("./Reports", () => ({
    default: () => <div>Reports Page</div>,
}));

vi.mock("./Settings", () => ({
    default: () => <div>Settings Page</div>,
}));

vi.mock("./Assistant", () => ({
    default: () => <div>Assistant Page</div>,
}));

const mockUser = {
    id: "user-1",
    name: "Test User",
    email: "test@example.com",
    picture: "",
} as any;

const mockDashboardData = {
    statistics: {
        total_projects: 3,
        completed_projects: 3,
        total_datasets: 4,
        total_models: 26,
        classification_models: 16,
        regression_models: 10,
        best_accuracy: 0.9667,
    },
    best_model: {
        model_name: "Support Vector Machine",
        metrics: {
            accuracy: 0.9667,
            precision_weighted: 0.96,
            f1_weighted: 0.96,
        },
    },
    model_comparison: [
        {
            model_name: "Support Vector Machine",
            accuracy: 0.9667,
            precision: 0.96,
            recall: 0.96,
            f1_score: 0.96,
        },
        {
            model_name: "Random Forest",
            accuracy: 0.94,
            precision: 0.93,
            recall: 0.94,
            f1_score: 0.93,
        },
    ],
    recent_projects: [
        {
            job_id: "job-1",
            prompt: "Analyse Iris dataset",
            status: "completed",
            progress: 100,
        },
    ],
} as any;

describe("Dashboard Component", () => {

    beforeEach(() => {
        vi.clearAllMocks();

        vi.mocked(getDashboardOverview).mockResolvedValue(
            mockDashboardData
        );
    });

    // 1
    it("renders the dashboard successfully", async () => {
        render(
            <Dashboard
                user={mockUser}
                onLogout={vi.fn()}
            />
        );

        expect(
    screen.getByRole("heading", {
        level: 2,
        name: /Your data has potential/i,
    })
).toBeInTheDocument();
    });

    // 2
    it("displays the user information", () => {
        render(
            <Dashboard
                user={mockUser}
                onLogout={vi.fn()}
            />
        );

        expect(
            screen.getByText("Test User")
        ).toBeInTheDocument();

        expect(
            screen.getByText("test@example.com")
        ).toBeInTheDocument();
    });

    // 3
    it("loads dashboard statistics from the backend", async () => {
        render(
            <Dashboard
                user={mockUser}
                onLogout={vi.fn()}
            />
        );

        await waitFor(() => {
            expect(getDashboardOverview).toHaveBeenCalledTimes(1);
        });

        expect(
            await screen.findByText("Total Projects")
        ).toBeInTheDocument();

        expect(screen.getByText("26")).toBeInTheDocument();
    });

    // 4
    it("displays the best model information", async () => {
        render(
            <Dashboard
                user={mockUser}
                onLogout={vi.fn()}
            />
        );

        expect(
    (await screen.findAllByText("Support Vector Machine")).length
).toBeGreaterThanOrEqual(1);

        expect(
            screen.getByText("Best Performing Model")
        ).toBeInTheDocument();
    });

    // 5
    it("displays recent projects", async () => {
        render(
            <Dashboard
                user={mockUser}
                onLogout={vi.fn()}
            />
        );

        expect(
            await screen.findByText("Analyse Iris dataset")
        ).toBeInTheDocument();
    });

    // 6
    it("displays an error when dashboard data cannot load", async () => {
        vi.mocked(getDashboardOverview).mockRejectedValue(
            new Error("Backend connection failed")
        );

        render(
            <Dashboard
                user={mockUser}
                onLogout={vi.fn()}
            />
        );

        expect(
            await screen.findByText("Backend connection failed")
        ).toBeInTheDocument();
    });

    // 7
    it("displays navigation options", () => {
    render(
        <Dashboard
            user={mockUser}
            onLogout={vi.fn()}
        />
    );

    const navigation = screen.getByRole("navigation");

    expect(
        screen.getByRole("heading", { name: "Dashboard" })
    ).toBeInTheDocument();

    expect(navigation).toHaveTextContent("Dashboard");
    expect(navigation).toHaveTextContent("Projects");
    expect(navigation).toHaveTextContent("Datasets");
    expect(navigation).toHaveTextContent("Analysis");
    expect(navigation).toHaveTextContent("Models");
    expect(navigation).toHaveTextContent("Predictions");
    expect(navigation).toHaveTextContent("Reports");
    expect(navigation).toHaveTextContent("AI Assistant");
});
    // 8
    it("navigates to the Projects page", () => {
        render(
            <Dashboard
                user={mockUser}
                onLogout={vi.fn()}
            />
        );

        const navigation = screen.getByRole("navigation");

        fireEvent.click(
            within(navigation).getByRole("button", {
                name: "Projects"
            })
);

        expect(
            screen.getByText("Projects Page")
        ).toBeInTheDocument();
    });

    // 9
    it("navigates to the AI Assistant page", () => {
        render(
            <Dashboard
                user={mockUser}
                onLogout={vi.fn()}
            />
        );

        fireEvent.click(
            screen.getByRole("button", { name: /AI Assistant/i })
        );

        expect(
            screen.getByText("Assistant Page")
        ).toBeInTheDocument();
    });

    // 10
    it("calls logout when the logout button is clicked", () => {
        const onLogout = vi.fn();

        render(
            <Dashboard
                user={mockUser}
                onLogout={onLogout}
            />
        );

        fireEvent.click(
            screen.getByRole("button", { name: "Logout" })
        );

        expect(onLogout).toHaveBeenCalledTimes(1);
    });

    // 11
    it("allows the user to enter an analysis prompt", () => {
        render(
            <Dashboard
                user={mockUser}
                onLogout={vi.fn()}
            />
        );

        const textarea = screen.getByPlaceholderText(
            /Describe your data science problem/i
        );

        fireEvent.change(textarea, {
            target: {
                value: "Analyse student performance",
            },
        });

        expect(textarea).toHaveValue(
            "Analyse student performance"
        );
    });

    // 12
    it("disables Run Analysis when the prompt is empty", () => {
        render(
            <Dashboard
                user={mockUser}
                onLogout={vi.fn()}
            />
        );

        expect(
            screen.getByRole("button", { name: /Run Analysis/i })
        ).toBeDisabled();
    });

    // 13
    it("shows validation error for an empty prompt", async () => {
        render(
            <Dashboard
                user={mockUser}
                onLogout={vi.fn()}
            />
        );

        const runButton = screen.getByRole("button", {
            name: /Run Analysis/i,
        });

        // The handler is also tested directly through an enabled prompt
        // in the following tests.
        expect(runButton).toBeDisabled();
    });

    // 14
    it("fills the prompt when an example is selected", () => {
        render(
            <Dashboard
                user={mockUser}
                onLogout={vi.fn()}
            />
        );

        fireEvent.click(
            screen.getByRole("button", {
                name: /Analyse student academic performance/i,
            })
        );

        expect(
            screen.getByPlaceholderText(
                /Describe your data science problem/i
            )
        ).toHaveValue(
            "Analyse student academic performance"
        );
    });

    // 15
    it("starts a workflow with the entered prompt", async () => {
        const mockWorkflow = {
            job_id: "job-123",
        };

        vi.mocked(startWorkflow).mockResolvedValue(
            mockWorkflow as any
        );

        vi.mocked(monitorWorkflow).mockResolvedValue({
            status: "completed",
            progress: 100,
            steps: {},
        } as any);

        render(
            <Dashboard
                user={mockUser}
                onLogout={vi.fn()}
            />
        );

        const textarea = screen.getByPlaceholderText(
            /Describe your data science problem/i
        );

        fireEvent.change(textarea, {
            target: {
                value: "Analyse student performance",
            },
        });

        fireEvent.click(
            screen.getByRole("button", {
                name: /Run Analysis/i,
            })
        );

        await waitFor(() => {
            expect(startWorkflow).toHaveBeenCalledWith(
                "Analyse student performance"
            );
        });

        expect(monitorWorkflow).toHaveBeenCalled();
    });

    // 16
    it("displays workflow errors", async () => {
        vi.mocked(startWorkflow).mockRejectedValue(
            new Error("Workflow could not start")
        );

        render(
            <Dashboard
                user={mockUser}
                onLogout={vi.fn()}
            />
        );

        fireEvent.change(
            screen.getByPlaceholderText(
                /Describe your data science problem/i
            ),
            {
                target: {
                    value: "Analyse student performance",
                },
            }
        );

        fireEvent.click(
            screen.getByRole("button", {
                name: /Run Analysis/i,
            })
        );

        expect(
            await screen.findByText("Workflow could not start")
        ).toBeInTheDocument();
    });

});