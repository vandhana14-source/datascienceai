import { useEffect, useState } from "react";

import Login from "./pages/Login";
import Dashboard from "./pages/Dashboard";

import {
    authenticateGoogle,
    getAccessToken,
    getCurrentUser,
    clearSession,
    AUTH_SESSION_EXPIRED_EVENT,
    type AuthUser,
} from "./services/api";

function App() {
    const [user, setUser] = useState<AuthUser | null>(null);
    const [loading, setLoading] = useState(true);
    const [authError, setAuthError] = useState("");

    // Restore login session
    useEffect(() => {
        const token = getAccessToken();
        const savedUser = getCurrentUser();

        if (token && savedUser) {
            setUser(savedUser);
        } else {
            clearSession();
        }

        setLoading(false);
    }, []);

    useEffect(() => {
        const handleSessionExpired = () => {
            setUser(null);
            setAuthError("Your session has expired. Please sign in again.");
        };

        window.addEventListener(
            AUTH_SESSION_EXPIRED_EVENT,
            handleSessionExpired
        );

        return () => {
            window.removeEventListener(
                AUTH_SESSION_EXPIRED_EVENT,
                handleSessionExpired
            );
        };
    }, []);

    // Google authentication
    const handleGoogleSuccess = async (credential: string) => {
        try {
            setAuthError("");

            const response = await authenticateGoogle(credential);

            if (
                response.status !== "success" ||
                !response.access_token ||
                !response.user
            ) {
                throw new Error(
                    response.message || "Authentication failed."
                );
            }

            // authenticateGoogle() already saves the session.
            setUser(response.user);

        } catch (error) {
            console.error("Google authentication error:", error);

            clearSession();
            setUser(null);

            setAuthError(
                error instanceof Error
                    ? error.message
                    : "Google login failed. Please try again."
            );
        }
    };

    // Logout
    const handleLogout = () => {
        clearSession();
        setUser(null);
        setAuthError("");
    };

    if (loading) {
        return (
            <div className="app-loading">
                <div className="loading-spinner"></div>
                <p>Loading DatascienceAI...</p>
            </div>
        );
    }

    if (!user) {
        return (
            <Login
                onGoogleSuccess={handleGoogleSuccess}
                authError={authError}
            />
        );
    }

    return (
        <Dashboard
            user={user}
            onLogout={handleLogout}
        />
    );
}

export default App;