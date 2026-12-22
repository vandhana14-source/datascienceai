import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";

import Login from "./Login";

vi.mock("@react-oauth/google", () => ({
    GoogleLogin: (props: {
        onSuccess: (response: { credential?: string }) => void;
        onError: () => void;
    }) => (
        <div>
            <button
                onClick={() =>
                    props.onSuccess({
                        credential: "test-google-credential"
                    })
                }
            >
                Mock Google Login
            </button>

            <button
                onClick={() =>
                    props.onSuccess({})
                }
            >
                Mock Missing Credential
            </button>

            <button
                onClick={props.onError}
            >
                Mock Google Error
            </button>
        </div>
    )
}));

describe("Google Login Component Tests", () => {

    const mockGoogleSuccess = vi.fn();

    beforeEach(() => {
        mockGoogleSuccess.mockReset();
        mockGoogleSuccess.mockResolvedValue(undefined);
    });

    // =====================================
    // LOGIN PAGE RENDERING
    // =====================================

    it("should render login page correctly", () => {
        render(
            <Login onGoogleSuccess={mockGoogleSuccess} />
        );

        expect(
            screen.getByText("Welcome back!")
        ).toBeInTheDocument();

        expect(
            screen.getByText("Sign in to access your intelligent data science workspace.")
        ).toBeInTheDocument();

        expect(
            screen.getByText("Secure Google authentication")
        ).toBeInTheDocument();
    });

    it("should display Google login button", () => {
        render(
            <Login onGoogleSuccess={mockGoogleSuccess} />
        );

        expect(
            screen.getByRole("button", {
                name: "Mock Google Login"
            })
        ).toBeInTheDocument();
    });

    // =====================================
    // GOOGLE AUTHENTICATION SUCCESS
    // =====================================

    it("should call authentication callback with Google credential", async () => {
        render(
            <Login onGoogleSuccess={mockGoogleSuccess} />
        );

        fireEvent.click(
            screen.getByRole("button", {
                name: "Mock Google Login"
            })
        );

        await waitFor(() => {
            expect(mockGoogleSuccess).toHaveBeenCalledWith(
                "test-google-credential"
            );
        });
    });

    // =====================================
    // MISSING GOOGLE CREDENTIAL
    // =====================================

    it("should display error when Google credential is missing", () => {
        render(
            <Login onGoogleSuccess={mockGoogleSuccess} />
        );

        fireEvent.click(
            screen.getByRole("button", {
                name: "Mock Missing Credential"
            })
        );

        expect(
            screen.getByRole("alert")
        ).toHaveTextContent(
            "Google did not return an identity token."
        );

        expect(
            mockGoogleSuccess
        ).not.toHaveBeenCalled();
    });

    // =====================================
    // GOOGLE AUTHENTICATION FAILURE
    // =====================================

    it("should display Google sign-in error", () => {
        render(
            <Login onGoogleSuccess={mockGoogleSuccess} />
        );

        fireEvent.click(
            screen.getByRole("button", {
                name: "Mock Google Error"
            })
        );

        expect(
            screen.getByRole("alert")
        ).toHaveTextContent(
            "Google sign-in was unsuccessful. Please try again."
        );
    });

    // =====================================
    // CALLBACK ERROR
    // =====================================

    it("should display authentication callback error", async () => {
        mockGoogleSuccess.mockRejectedValueOnce(
            new Error("Authentication failed")
        );

        render(
            <Login onGoogleSuccess={mockGoogleSuccess} />
        );

        fireEvent.click(
            screen.getByRole("button", {
                name: "Mock Google Login"
            })
        );

        await waitFor(() => {
            expect(
                screen.getByRole("alert")
            ).toHaveTextContent("Authentication failed");
        });
    });

    // =====================================
    // LOADING STATE
    // =====================================

    it("should display loading indicator during authentication", async () => {
        let resolveAuthentication!: () => void;

        mockGoogleSuccess.mockImplementationOnce(
            () =>
                new Promise<void>((resolve) => {
                    resolveAuthentication = resolve;
                })
        );

        render(
            <Login onGoogleSuccess={mockGoogleSuccess} />
        );

        fireEvent.click(
            screen.getByRole("button", {
                name: "Mock Google Login"
            })
        );

        expect(
            screen.getByText("Authenticating your account...")
        ).toBeInTheDocument();

        expect(
            screen.queryByRole("button", {
                name: "Mock Google Login"
            })
        ).not.toBeInTheDocument();

        resolveAuthentication();

        await waitFor(() => {
            expect(
                screen.getByRole("button", {
                    name: "Mock Google Login"
                })
            ).toBeInTheDocument();
        });
    });

    // =====================================
    // EXTERNAL AUTH ERROR
    // =====================================

    it("should display authentication error passed through props", () => {
        render(
            <Login
                onGoogleSuccess={mockGoogleSuccess}
                authError="Backend authentication unavailable"
            />
        );

        expect(
            screen.getByRole("alert")
        ).toHaveTextContent(
            "Backend authentication unavailable"
        );
    });

});