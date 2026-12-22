import { useCallback, useEffect, useState } from "react";

import {
  Settings as SettingsIcon,
  BrainCircuit,
  Server,
  Cpu,
  Database,
  RefreshCw,
  CheckCircle2,
  XCircle,
  AlertCircle,
  LoaderCircle,
  Terminal,
  Activity,
  HardDrive,
  Globe,
} from "lucide-react";

import {
  getOllamaStatus,
  refreshOllamaModels,
  getSystemInfo,
  type OllamaStatus,
  type SystemInfo,
} from "../services/api";


function Settings() {

  const [ollama, setOllama] = useState<OllamaStatus | null>(null);

  const [system, setSystem] = useState<SystemInfo | null>(null);

  const [loading, setLoading] = useState(true);

  const [refreshing, setRefreshing] = useState(false);

  const [error, setError] = useState("");

  const [systemError, setSystemError] = useState("");

  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);


  /* =========================================
     LOAD SETTINGS
  ========================================= */

  const loadSettings = useCallback(async () => {

    setLoading(true);

    setError("");

    setSystemError("");

    try {

      const [ollamaResult, systemResult] =
        await Promise.allSettled([
          getOllamaStatus(),
          getSystemInfo(),
        ]);

      let hasSuccessfulRequest = false;

      if (ollamaResult.status === "fulfilled") {

        setOllama(ollamaResult.value);

        hasSuccessfulRequest = true;

      } else {

        setOllama(null);

        setError(
          ollamaResult.reason instanceof Error
            ? ollamaResult.reason.message
            : "Could not connect to the Ollama status service."
        );

      }

      if (systemResult.status === "fulfilled") {

        setSystem(systemResult.value);

        setSystemError("");

        hasSuccessfulRequest = true;

      } else {

        setSystem(null);

        setSystemError(
          systemResult.reason instanceof Error
            ? systemResult.reason.message
            : "Could not load system information."
        );

      }

      if (hasSuccessfulRequest) {
        setLastUpdated(new Date());
      }

    } catch (err) {

      setError(
        err instanceof Error
          ? err.message
          : "Could not load application settings."
      );

    } finally {

      setLoading(false);

    }

  }, []);


  /* =========================================
     INITIAL LOAD
  ========================================= */

  useEffect(() => {

    void loadSettings();

  }, [loadSettings]);


  /* =========================================
     REFRESH OLLAMA MODELS
  ========================================= */

  const refreshModels = async () => {

    if (refreshing) return;

    setRefreshing(true);

    setError("");

    try {

      await refreshOllamaModels();

      const updated = await getOllamaStatus();

      setOllama(updated);

      setLastUpdated(new Date());

    } catch (err) {

      setError(
        err instanceof Error
          ? err.message
          : "Could not refresh Ollama models."
      );

    } finally {

      setRefreshing(false);

    }

  };


  /* =========================================
     LOADING SCREEN
  ========================================= */

  if (loading) {

    return (

      <div className="settings-loading">

        <LoaderCircle
          size={35}
          className="settings-spin"
        />

        <p>Loading application settings...</p>

      </div>

    );

  }


  /* =========================================
     MAIN UI
  ========================================= */

  return (

    <div className="settings-page">

      {/* HEADER */}

      <div className="settings-header">

        <div>

          <span className="settings-eyebrow">
            APPLICATION CONFIGURATION
          </span>

          <h1>Settings</h1>

          <p>
            Monitor your AI engine, local models and application environment.
          </p>

          {lastUpdated && (

            <small>
              Last updated: {lastUpdated.toLocaleTimeString()}
            </small>

          )}

        </div>

        <button
          className="settings-refresh"
          onClick={() => void loadSettings()}
          disabled={loading || refreshing}
        >

          {loading ? (

            <LoaderCircle
              size={17}
              className="settings-spin"
            />

          ) : (

            <RefreshCw size={17} />

          )}

          Refresh

        </button>

      </div>


      {/* ERROR */}

      {error && (

        <div className="settings-error">

          <AlertCircle size={18} />

          <span>{error}</span>

        </div>

      )}


      {/* SYSTEM STATUS */}

      <section className="settings-section">

        <div className="settings-section-title">

          <Server size={21} />

          <div>

            <h2>System Status</h2>

            <p>Backend environment information.</p>

          </div>

        </div>


        {systemError && (

          <div className="settings-error">

            <AlertCircle size={18} />

            <span>{systemError}</span>

          </div>

        )}


        <div className="settings-system-grid">

          <div className="settings-info-card">

            <div className="settings-info-icon purple">

              <Activity size={21} />

            </div>

            <span>Backend</span>

            <strong>
              {system ? "Connected" : "Unavailable"}
            </strong>

          </div>


          <div className="settings-info-card">

            <div className="settings-info-icon blue">

              <Terminal size={21} />

            </div>

            <span>Python Version</span>

            <strong>
              {system?.python_version
                ? system.python_version.split(" ")[0]
                : "N/A"}
            </strong>

          </div>


          <div className="settings-info-card">

            <div className="settings-info-icon green">

              <Cpu size={21} />

            </div>

            <span>Operating System</span>

            <strong>
              {system?.platform || "N/A"}
            </strong>

          </div>

        </div>

      </section>


      {/* OLLAMA STATUS */}

      <section className="settings-section">

        <div className="settings-section-title">

          <BrainCircuit size={22} />

          <div>

            <h2>AI Model Configuration</h2>

            <p>Local Ollama model management.</p>

          </div>

        </div>


        <div className="settings-ollama-card">

          <div className="settings-ollama-header">

            <div className="settings-ollama-brand">

              <div className="settings-ollama-icon">

                <BrainCircuit size={25} />

              </div>

              <div>

                <h3>Ollama Engine</h3>

                <p>
                  {ollama?.ollama_url || "URL unavailable"}
                </p>

              </div>

            </div>


            <div
              className={
                ollama?.ollama_connected
                  ? "settings-connected"
                  : "settings-disconnected"
              }
            >

              {ollama?.ollama_connected ? (

                <CheckCircle2 size={16} />

              ) : (

                <XCircle size={16} />

              )}

              {ollama?.ollama_connected
                ? "Connected"
                : "Disconnected"}

            </div>

          </div>


          <div className="settings-ollama-stats">

            <div>

              <span>Installed Models</span>

              <strong>
                {ollama?.total_installed ?? 0}
              </strong>

            </div>

            <div>

              <span>AI Engine</span>

              <strong>Local Ollama</strong>

            </div>

          </div>


          <button
            className="settings-refresh-models"
            onClick={() => void refreshModels()}
            disabled={
              refreshing ||
              !ollama?.ollama_connected
            }
          >

            {refreshing ? (

              <LoaderCircle
                size={17}
                className="settings-spin"
              />

            ) : (

              <RefreshCw size={17} />

            )}

            {refreshing
              ? "Refreshing Models..."
              : "Refresh Installed Models"}

          </button>

        </div>

      </section>


      {/* INSTALLED MODELS */}

      <section className="settings-section">

        <div className="settings-section-title">

          <Database size={22} />

          <div>

            <h2>Installed Models</h2>

            <p>
              Models detected from your local Ollama installation.
            </p>

          </div>

        </div>


        {!ollama?.installed_models?.length ? (

          <div className="settings-empty">

            <AlertCircle size={30} />

            <h3>No installed models detected</h3>

            <p>
              Start Ollama and refresh the model list.
            </p>

          </div>

        ) : (

          <div className="settings-model-grid">

            {ollama.installed_models.map(model => (

              <div
                className="settings-model-card"
                key={model}
              >

                <div className="settings-model-icon">

                  <BrainCircuit size={22} />

                </div>

                <div className="settings-model-info">

                  <strong>{model}</strong>

                  <span>Installed locally</span>

                </div>

                <CheckCircle2
                  size={19}
                  className="settings-model-check"
                />

              </div>

            ))}

          </div>

        )}

      </section>


      {/* TASK MODEL CONFIGURATION */}

      <section className="settings-section">

        <div className="settings-section-title">

          <Cpu size={22} />

          <div>

            <h2>Task-Based AI Configuration</h2>

            <p>
              Models currently assigned to different AI responsibilities.
            </p>

          </div>

        </div>


        {!ollama?.model_roles ||
        Object.keys(ollama.model_roles).length === 0 ? (

          <div className="settings-empty">

            <AlertCircle size={28} />

            <h3>Model assignments unavailable</h3>

            <p>
              Check the Ollama connection and reload settings.
            </p>

          </div>

        ) : (

          <div className="settings-role-grid">

            {Object.entries(ollama.model_roles).map(
              ([role, information]) => (

                <div
                  className="settings-role-card"
                  key={role}
                >

                  <div className="settings-role-heading">

                    <strong>
                      {role.charAt(0).toUpperCase() +
                        role.slice(1)}
                    </strong>

                    {information.installed ? (

                      <span className="role-available">
                        Available
                      </span>

                    ) : (

                      <span className="role-unavailable">
                        Not installed
                      </span>

                    )}

                  </div>

                  <div className="settings-role-model">

                    <BrainCircuit size={17} />

                    {information.model}

                  </div>

                </div>

              )
            )}

          </div>

        )}

        <p className="settings-note">

          These assignments reflect the current LLMManager configuration.
          Model selection is managed by its task-based preferences.

        </p>

      </section>


      {/* APPLICATION INFORMATION */}

      <section className="settings-section">

        <div className="settings-section-title">

          <SettingsIcon size={22} />

          <div>

            <h2>Application Information</h2>

            <p>DatascienceAI environment details.</p>

          </div>

        </div>


        <div className="settings-application-card">

          <div>

            <Globe size={19} />

            <span>Application</span>

            <strong>DatascienceAI</strong>

          </div>

          <div>

            <Database size={19} />

            <span>Version</span>

            <strong>1.0.0</strong>

          </div>

          <div>

            <HardDrive size={19} />

            <span>Storage</span>

            <strong>Local Storage</strong>

          </div>

        </div>

      </section>

    </div>

  );

}

export default Settings;