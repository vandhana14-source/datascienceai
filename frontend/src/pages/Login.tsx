import { useState } from "react";
import { GoogleLogin } from "@react-oauth/google";

import {
  BrainCircuit,
  Sparkles,
  ShieldCheck,
  Zap,
  Database,
  ChartNoAxesCombined,
  AlertCircle,
  LoaderCircle,
} from "lucide-react";

interface LoginProps {
  onGoogleSuccess: (credential: string) => Promise<void>;
  authError?: string;
}

function Login({ onGoogleSuccess, authError }: LoginProps) {
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function handleSuccess(credential: string) {
    try {
      setLoading(true);
      setError("");

      await onGoogleSuccess(credential);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Google authentication failed. Please try again."
      );
    } finally {
      setLoading(false);
    }
  }

  const displayError = error || authError;

  return (
    <main className="login-page">

      {/* BACKGROUND EFFECTS */}

      <div className="login-ambient ambient-one" />
      <div className="login-ambient ambient-two" />
      <div className="login-ambient ambient-three" />

      <div className="login-particles">
        {Array.from({ length: 25 }).map((_, i) => (
          <span
            key={i}
            style={{ "--i": i } as React.CSSProperties}
          />
        ))}
      </div>

      <section className="login-container">

        {/* LEFT VISUAL SECTION */}

        <div className="login-visual">

          <div className="login-brand">
            <div className="login-brand-icon">
              <BrainCircuit size={30} />
            </div>

            <div>
              <h2>
                Datascience<span>AI</span>
              </h2>

              <p>INTELLIGENCE STUDIO</p>
            </div>
          </div>

          <div className="login-hero">

            <div className="login-orbit orbit-a" />
            <div className="login-orbit orbit-b" />
            <div className="login-orbit orbit-c" />

            <div className="login-brain">
              <BrainCircuit size={105} strokeWidth={1.2} />
            </div>

            <div className="login-floating-icon float-a">
              <Database size={23} />
            </div>

            <div className="login-floating-icon float-b">
              <ChartNoAxesCombined size={23} />
            </div>

            <div className="login-floating-icon float-c">
              <Sparkles size={23} />
            </div>

            <div className="login-floating-icon float-d">
              <Zap size={23} />
            </div>

          </div>

          <div className="login-visual-text">

            <span className="login-eyebrow">
              <Sparkles size={14} />
              INTELLIGENCE MEETS INNOVATION
            </span>

            <h1>
              Turn your data
              <br />
              into <span>intelligence.</span>
            </h1>

            <p>
              Discover datasets, uncover hidden insights,
              build machine learning models and make
              smarter predictions with AI.
            </p>

          </div>

          <div className="login-capabilities">

            <span>
              <Database size={16} />
              Dataset Discovery
            </span>

            <span>
              <ChartNoAxesCombined size={16} />
              Smart Analytics
            </span>

            <span>
              <BrainCircuit size={16} />
              Automated ML
            </span>

          </div>

        </div>

        {/* RIGHT LOGIN SECTION */}

        <div className="login-panel">

          <div className="login-panel-content">

            <div className="login-mobile-brand">
              <BrainCircuit size={34} />

              <h2>
                Datascience<span>AI</span>
              </h2>
            </div>

            <div className="login-welcome-icon">
              <Sparkles size={25} />
            </div>

            <span className="login-small-heading">
              YOUR AI DATA SCIENCE WORKSPACE
            </span>

            <h2>Welcome back!</h2>

            <p className="login-description">
              Sign in to access your intelligent data
              science workspace.
            </p>

            <div className="login-divider">
              <span>Continue with your Google account</span>
            </div>

            {/* GOOGLE AUTHENTICATION */}

            <div className="google-login-wrapper">

              {loading ? (
                <div className="google-loading">
                  <LoaderCircle size={20} className="spin" />
                  <span>Authenticating your account...</span>
                </div>
              ) : (
                <GoogleLogin
                  onSuccess={(response) => {
                    if (response.credential) {
                      void handleSuccess(response.credential);
                    } else {
                      setError(
                        "Google did not return an identity token."
                      );
                    }
                  }}
                  onError={() => {
                    setError(
                      "Google sign-in was unsuccessful. Please try again."
                    );
                  }}
                  theme="outline"
                  size="large"
                  shape="pill"
                  width="320"
                  text="continue_with"
                  useOneTap={false}
                />
              )}

            </div>

            {/* AUTHENTICATION ERRORS */}

            {displayError && (
              <div className="login-error" role="alert">
                <AlertCircle size={17} />
                <span>{displayError}</span>
              </div>
            )}

            {/* SECURITY INFORMATION */}

            <div className="login-security">
              <ShieldCheck size={17} />
              Secure Google authentication
            </div>

            {/* BENEFITS */}

            <div className="login-benefits">

              <div>
                <Database size={19} />
                <span>Discover datasets automatically</span>
              </div>

              <div>
                <BrainCircuit size={19} />
                <span>Build intelligent ML models</span>
              </div>

              <div>
                <ChartNoAxesCombined size={19} />
                <span>Explore meaningful insights</span>
              </div>

            </div>

          </div>

          <div className="login-footer">
            © 2026 DatascienceAI · AI Data Science Studio
          </div>

        </div>

      </section>

    </main>
  );
}

export default Login;