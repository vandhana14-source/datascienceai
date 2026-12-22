import { useEffect, useRef, useState } from "react";
import type {
    FormEvent,
    KeyboardEvent,
    CSSProperties,
} from "react";

import {
    Bot,
    User,
    Send,
    Sparkles,
    Trash2,
    LoaderCircle,
    Database,
    BrainCircuit,
    BarChart3,
    Code2,
    CircleCheck,
    AlertCircle,
    Square,
    Zap,
    Clock,
    Gauge,
    Cpu,
} from "lucide-react";

import {
    streamAssistantResponse,
    getProjects,
    getAssistantModels,
    type AssistantMessage,
    type AssistantModel,
    type AssistantPerformance,
} from "../services/api";

// ========================================
// TYPES
// ========================================

interface Project {
    job_id: string;
    prompt: string;
    status: string;
    progress?: number;
}

interface ChatMessage extends AssistantMessage {
    id: string;
    timestamp: Date;
    model?: string;
    response_time?: number;
    performance?: AssistantPerformance;
}

interface AssistantMetadata {
    model?: string;
    response_time?: number;
    performance?: AssistantPerformance;
}

// ========================================
// CONVERSATION STORAGE
// ========================================

const STORAGE_PREFIX = "datascienceai_assistant_chat_";

function storageKey(jobId: string) {
    return `${STORAGE_PREFIX}${jobId || "general"}`;
}

function loadConversation(jobId: string): ChatMessage[] {
    try {
        const saved = localStorage.getItem(storageKey(jobId));

        if (!saved) return [];

        const parsed = JSON.parse(saved);

        if (!Array.isArray(parsed)) return [];

        return parsed.map((message) => ({
            ...message,
            timestamp: new Date(message.timestamp),
        }));

    } catch (error) {
        console.error("Could not restore conversation:", error);
        return [];
    }
}

function saveConversation(
    jobId: string,
    messages: ChatMessage[]
) {
    try {
        localStorage.setItem(
            storageKey(jobId),
            JSON.stringify(messages)
        );
    } catch (error) {
        console.error("Could not save conversation:", error);
    }
}

// ========================================
// SUGGESTIONS
// ========================================

const suggestions = [
    {
        icon: Database,
        title: "Dataset explanation",
        prompt: "Explain my dataset structure, columns and data quality.",
    },
    {
        icon: BarChart3,
        title: "EDA insights",
        prompt: "Explain the important findings from my exploratory data analysis.",
    },
    {
        icon: BrainCircuit,
        title: "Model evaluation",
        prompt: "Explain my trained models and identify the best model.",
    },
    {
        icon: Code2,
        title: "ML concepts",
        prompt: "Explain classification, regression and clustering with practical examples.",
    },
];

// ========================================
// STYLES
// ========================================

const styles: Record<string, CSSProperties> = {

    page: {
        minHeight: "100%",
        padding: "28px",
        color: "var(--text-primary, #f1f5f9)",
    },

    header: {
        display: "flex",
        justifyContent: "space-between",
        alignItems: "center",
        gap: "16px",
        flexWrap: "wrap",
        marginBottom: "24px",
    },

    title: {
        fontSize: "26px",
        fontWeight: 750,
        margin: "0 0 7px",
    },

    subtitle: {
        color: "var(--text-secondary, #94a3b8)",
        fontSize: "14px",
        margin: 0,
    },

    panel: {
        border: "1px solid var(--border-color, #334155)",
        borderRadius: "16px",
        background: "var(--card-bg, #111827)",
        overflow: "hidden",
    },

    toolbar: {
        padding: "15px 18px",
        borderBottom: "1px solid var(--border-color, #334155)",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        gap: "12px",
        flexWrap: "wrap",
    },

    select: {
        background: "var(--input-bg, #1e293b)",
        color: "var(--text-primary, #f1f5f9)",
        border: "1px solid var(--border-color, #475569)",
        borderRadius: "9px",
        padding: "10px 12px",
        maxWidth: "320px",
        width: "100%",
        outline: "none",
    },

    clearButton: {
        display: "flex",
        alignItems: "center",
        gap: "7px",
        background: "transparent",
        color: "var(--text-secondary, #94a3b8)",
        border: "1px solid var(--border-color, #475569)",
        borderRadius: "9px",
        padding: "9px 12px",
        cursor: "pointer",
    },

    messages: {
        height: "min(58vh, 620px)",
        minHeight: "350px",
        overflowY: "auto",
        padding: "22px",
        display: "flex",
        flexDirection: "column",
        gap: "20px",
    },

    messageRow: {
        display: "flex",
        alignItems: "flex-start",
        gap: "12px",
        maxWidth: "900px",
        width: "100%",
    },

    avatar: {
        width: "36px",
        height: "36px",
        minWidth: "36px",
        borderRadius: "11px",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        background: "rgba(99,102,241,0.18)",
        color: "#a5b4fc",
    },

    bubble: {
        flex: 1,
        minWidth: 0,
        padding: "14px 16px",
        borderRadius: "12px",
        background: "var(--message-bg, #1e293b)",
        border: "1px solid var(--border-color, #334155)",
        lineHeight: 1.7,
        fontSize: "14px",
        overflowWrap: "anywhere",
        whiteSpace: "pre-wrap",
    },

    userBubble: {
        background: "rgba(79,70,229,0.16)",
        borderColor: "rgba(99,102,241,0.35)",
    },

    inputArea: {
        padding: "17px",
        borderTop: "1px solid var(--border-color, #334155)",
    },

    inputRow: {
        display: "flex",
        alignItems: "flex-end",
        gap: "10px",
        border: "1px solid var(--border-color, #475569)",
        borderRadius: "12px",
        padding: "10px",
        background: "var(--input-bg, #1e293b)",
    },

    textarea: {
        flex: 1,
        minWidth: 0,
        resize: "vertical",
        minHeight: "45px",
        maxHeight: "140px",
        background: "transparent",
        border: "none",
        outline: "none",
        color: "var(--text-primary, #f1f5f9)",
        padding: "10px",
        fontSize: "14px",
        fontFamily: "inherit",
    },

    sendButton: {
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        gap: "7px",
        background: "#6366f1",
        color: "#fff",
        border: "none",
        borderRadius: "9px",
        padding: "12px 17px",
        cursor: "pointer",
        fontWeight: 650,
    },

    stopButton: {
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        gap: "7px",
        background: "#dc2626",
        color: "#fff",
        border: "none",
        borderRadius: "9px",
        padding: "12px 17px",
        cursor: "pointer",
        fontWeight: 650,
    },

    suggestion: {
        display: "flex",
        alignItems: "flex-start",
        gap: "11px",
        textAlign: "left",
        padding: "15px",
        borderRadius: "12px",
        border: "1px solid var(--border-color, #334155)",
        background: "var(--card-bg, #111827)",
        color: "var(--text-primary, #f1f5f9)",
        cursor: "pointer",
        minHeight: "75px",
    },

    muted: {
        color: "var(--text-secondary, #94a3b8)",
        fontSize: "12px",
    },
};

// ========================================
// MESSAGE CREATION
// ========================================

function createMessage(
    role: "user" | "assistant",
    content: string
): ChatMessage {

    return {
        id: `${Date.now()}-${Math.random()}`,
        role,
        content,
        timestamp: new Date(),
    };
}

// ========================================
// AI ASSISTANT
// ========================================

export default function Assistant() {

    const [projects, setProjects] = useState<Project[]>([]);

    const [selectedJobId, setSelectedJobId] = useState("");

    const [messages, setMessages] = useState<ChatMessage[]>(
        () => loadConversation("")
    );

    const [input, setInput] = useState("");

    const [loading, setLoading] = useState(false);

    const [task, setTask] = useState("explanation");

    const [error, setError] = useState("");

    // ========================================
    // MODEL SELECTION
    // ========================================

    const [availableModels, setAvailableModels] = useState<AssistantModel[]>([]);

    const [selectedModel, setSelectedModel] = useState(
        () => localStorage.getItem("datascienceai_assistant_model") || "auto"
    );

    const [modelsLoading, setModelsLoading] = useState(false);

    const [modelsError, setModelsError] = useState("");

    // ========================================
    // REFS
    // ========================================

    const messagesEndRef = useRef<HTMLDivElement>(null);

    const abortControllerRef = useRef<AbortController | null>(null);

    const loadingRef = useRef(false);

    const metadataRef = useRef<AssistantMetadata | null>(null);

    // ========================================
    // INITIALIZATION
    // ========================================

    useEffect(() => {

        void loadProjects();

        void loadAssistantModels();

        return () => {
            abortControllerRef.current?.abort();
        };

    }, []);

    // ========================================
    // AUTO SCROLL
    // ========================================

    useEffect(() => {

        messagesEndRef.current?.scrollIntoView({
            behavior: "smooth",
        });

    }, [messages, loading]);

    // ========================================
    // LOAD PROJECTS
    // ========================================

    async function loadProjects() {

        try {

            const response = await getProjects();

            const projectList = Array.isArray(response.projects)
                ? response.projects
                : [];

            setProjects(
                projectList.filter(
                    (project: Project) => Boolean(project.job_id)
                )
            );

        } catch (err) {

            console.error("Could not load projects:", err);
        }
    }

    // ========================================
    // LOAD INSTALLED MODELS
    // ========================================

    async function loadAssistantModels() {

        setModelsLoading(true);

        setModelsError("");

        try {

            const response = await getAssistantModels();

            setAvailableModels(response.models || []);

            if (
                selectedModel !== "auto" &&
                !response.models.some(
                    model => model.name === selectedModel
                )
            ) {

                setSelectedModel("auto");

                localStorage.setItem(
                    "datascienceai_assistant_model",
                    "auto"
                );
            }

        } catch (error) {

            setModelsError(
                error instanceof Error
                    ? error.message
                    : "Could not load Ollama models."
            );

        } finally {

            setModelsLoading(false);
        }
    }

    // ========================================
    // CHANGE PROJECT CONTEXT
    // ========================================

    function switchProject(jobId: string) {

        if (loadingRef.current) return;

        setSelectedJobId(jobId);

        setMessages(loadConversation(jobId));

        setError("");

        setInput("");
    }

    // ========================================
    // UPDATE AND SAVE CONVERSATION
    // ========================================

    function updateAndSaveMessages(
        jobId: string,
        updater: (previous: ChatMessage[]) => ChatMessage[]
    ) {

        setMessages((previous) => {

            const updated = updater(previous);

            saveConversation(jobId, updated);

            return updated;
        });
    }

    // ========================================
    // SEND MESSAGE
    // ========================================

    async function sendMessage(
        event?: FormEvent,
        suggestedMessage?: string
    ) {

        event?.preventDefault();

        const question = (suggestedMessage ?? input).trim();

        if (!question || loadingRef.current) return;

        const conversationJobId = selectedJobId;

        const conversationTask = task;

        const conversationModel = selectedModel;

        setError("");

        metadataRef.current = null;

        const userMessage = createMessage("user", question);

        const assistantMessage = createMessage("assistant", "");

        const updatedMessages = [
            ...messages,
            userMessage,
            assistantMessage,
        ];

        setMessages(updatedMessages);

        saveConversation(
            conversationJobId,
            updatedMessages
        );

        setInput("");

        loadingRef.current = true;

        setLoading(true);

        const controller = new AbortController();

        abortControllerRef.current = controller;

        const startTime = performance.now();

        try {

            const history: AssistantMessage[] = messages
                .slice(-8)
                .map((message) => ({
                    role: message.role,
                    content: message.content,
                }));

            let receivedContent = "";

            await streamAssistantResponse(

                {
                    message: question,
                    job_id: conversationJobId || null,
                    task: conversationTask,
                    model: conversationModel === "auto"
                        ? null
                        : conversationModel,
                    history,
                },

                // ----------------------------------
                // RECEIVE RESPONSE TOKENS
                // ----------------------------------

                (chunk) => {

                    receivedContent += chunk;

                    updateAndSaveMessages(
                        conversationJobId,
                        (previous) =>
                            previous.map((message) =>
                                message.id === assistantMessage.id
                                    ? {
                                        ...message,
                                        content: receivedContent,
                                    }
                                    : message
                            )
                    );
                },

                // ----------------------------------
                // STREAM COMPLETE
                // ----------------------------------

                () => {
                    // Final metadata is saved below.
                },

                controller.signal,

                // ----------------------------------
                // RECEIVE PERFORMANCE METADATA
                // ----------------------------------

                (metadata) => {

                    const assistantMetadata: AssistantMetadata = {
                        model: metadata.model,
                        response_time: metadata.response_time,
                        performance: metadata.performance,
                    };

                    metadataRef.current = assistantMetadata;

                    updateAndSaveMessages(
                        conversationJobId,
                        (previous) =>
                            previous.map((message) =>
                                message.id === assistantMessage.id
                                    ? {
                                        ...message,

                                        model:
                                            assistantMetadata.model ||
                                            "Ollama",

                                        response_time:
                                            assistantMetadata.response_time,

                                        performance:
                                            assistantMetadata.performance,
                                    }
                                    : message
                            )
                    );
                }
            );

            // ----------------------------------
            // FINALIZE RESPONSE
            // ----------------------------------

            const elapsed = (
                performance.now() - startTime
            ) / 1000;

            // Explicit type assertion prevents TypeScript
            // from incorrectly inferring this as never.

            const finalMetadata =
                metadataRef.current as AssistantMetadata | null;

            updateAndSaveMessages(
                conversationJobId,
                (previous) =>
                    previous.map((message) =>
                        message.id === assistantMessage.id
                            ? {
                                ...message,

                                model:
                                    finalMetadata?.model ||
                                    (
                                        conversationModel === "auto"
                                            ? "Automatic model selection"
                                            : conversationModel
                                    ),

                                response_time:
                                    finalMetadata?.response_time ??
                                    Number(elapsed.toFixed(2)),

                                performance:
                                    finalMetadata?.performance,
                            }
                            : message
                    )
            );

        } catch (err) {

            if (controller.signal.aborted) {

                updateAndSaveMessages(
                    conversationJobId,
                    (previous) =>
                        previous.map((message) =>
                            message.id === assistantMessage.id
                                ? {
                                    ...message,
                                    content:
                                        message.content ||
                                        "Generation stopped.",
                                }
                                : message
                        )
                );

            } else {

                const errorMessage =
                    err instanceof Error
                        ? err.message
                        : "Unable to connect to the AI Assistant.";

                setError(errorMessage);

                updateAndSaveMessages(
                    conversationJobId,
                    (previous) =>
                        previous.filter(
                            (item) =>
                                item.id !== assistantMessage.id
                        )
                );
            }

        } finally {

            loadingRef.current = false;

            setLoading(false);

            abortControllerRef.current = null;

            metadataRef.current = null;
        }
    }

    // ========================================
    // STOP GENERATION
    // ========================================

    function stopGeneration() {

        abortControllerRef.current?.abort();
    }

    // ========================================
    // CLEAR CONVERSATION
    // ========================================

    function clearConversation() {

        if (loadingRef.current) return;

        localStorage.removeItem(
            storageKey(selectedJobId)
        );

        setMessages([]);

        setError("");
    }

    function startNewConversation() {

        if (loadingRef.current) return;

        clearConversation();

        setInput("");
    }

    // ========================================
    // MODEL CHANGE
    // ========================================

    function handleModelChange(value: string) {

        setSelectedModel(value);

        localStorage.setItem(
            "datascienceai_assistant_model",
            value
        );
    }

    // ========================================
    // KEYBOARD HANDLING
    // ========================================

    function handleKeyDown(
        event: KeyboardEvent<HTMLTextAreaElement>
    ) {

        if (
            event.key === "Enter" &&
            !event.shiftKey
        ) {

            event.preventDefault();

            void sendMessage();
        }
    }

    // ========================================
    // PERFORMANCE METRICS DISPLAY
    // ========================================

    function renderPerformance(message: ChatMessage) {

        if (!message.performance) return null;

        const metrics = [
            {
                label: "Generated Tokens",
                value: message.performance.generated_tokens,
                icon: Zap,
            },
            {
                label: "Tokens / Second",
                value:
                    typeof message.performance.tokens_per_second === "number"
                        ? message.performance.tokens_per_second.toFixed(2)
                        : "—",
                icon: Gauge,
            },
            {
                label: "Generation Time",
                value: `${Number(
                    message.performance.generation_time || 0
                ).toFixed(2)}s`,
                icon: Clock,
            },
            {
                label: "Model Load Time",
                value: `${(
                    Number(message.performance.load_duration || 0) /
                    1_000_000_000
                ).toFixed(2)}s`,
                icon: Cpu,
            },
            {
                label: "Prompt Tokens",
                value: message.performance.prompt_tokens,
                icon: Database,
            },
        ];

        return (

            <div
                style={{
                    marginTop: "12px",
                    paddingTop: "12px",
                    borderTop: "1px solid var(--border-color, #334155)",
                }}
            >

                <div
                    style={{
                        display: "flex",
                        alignItems: "center",
                        gap: "7px",
                        fontSize: "12px",
                        fontWeight: 700,
                        marginBottom: "10px",
                        color: "#a5b4fc",
                    }}
                >

                    <Gauge size={15} />

                    AI PERFORMANCE

                </div>

                <div
                    style={{
                        display: "grid",
                        gridTemplateColumns:
                            "repeat(auto-fit, minmax(125px, 1fr))",
                        gap: "9px",
                    }}
                >

                    {metrics.map((metric) => {

                        const Icon = metric.icon;

                        return (

                            <div
                                key={metric.label}
                                style={{
                                    padding: "10px",
                                    borderRadius: "9px",
                                    background: "rgba(99,102,241,0.08)",
                                    border: "1px solid rgba(99,102,241,0.16)",
                                }}
                            >

                                <div
                                    style={{
                                        display: "flex",
                                        alignItems: "center",
                                        gap: "5px",
                                        fontSize: "11px",
                                        color: "var(--text-secondary, #94a3b8)",
                                        marginBottom: "7px",
                                    }}
                                >

                                    <Icon size={13} />

                                    {metric.label}

                                </div>

                                <div
                                    style={{
                                        fontSize: "15px",
                                        fontWeight: 700,
                                        color: "#a5b4fc",
                                    }}
                                >

                                    {metric.value}

                                </div>

                            </div>

                        );
                    })}

                </div>

            </div>
        );
    }

    // ========================================
    // UI
    // ========================================

    return (

        <div style={styles.page}>

            {/* HEADER */}

            <div style={styles.header}>

                <div>

                    <h1 style={styles.title}>

                        <Sparkles
                            size={25}
                            style={{
                                display: "inline",
                                marginRight: "10px",
                                color: "#818cf8",
                            }}
                        />

                        AI Assistant

                    </h1>

                    <p style={styles.subtitle}>
                        Your intelligent data science and machine learning companion.
                    </p>

                </div>

                <div
                    style={{
                        display: "flex",
                        alignItems: "center",
                        gap: "8px",
                        fontSize: "13px",
                        color: "#34d399",
                    }}
                >

                    <CircleCheck size={16} />

                    Local Ollama AI

                </div>

            </div>

            {/* CHAT PANEL */}

            <div style={styles.panel}>

                {/* TOOLBAR */}

                <div style={styles.toolbar}>

                    <div
                        style={{
                            display: "flex",
                            alignItems: "center",
                            gap: "9px",
                        }}
                    >

                        <Bot size={21} color="#818cf8" />

                        <div>

                            <div style={{ fontWeight: 650 }}>
                                DatascienceAI Assistant
                            </div>

                            <div style={styles.muted}>
                                Persistent AI conversation
                            </div>

                        </div>

                    </div>

                    <div
                        style={{
                            display: "flex",
                            alignItems: "center",
                            gap: "9px",
                            flexWrap: "wrap",
                        }}
                    >

                        {/* PROJECT SELECTION */}

                        <select
                            value={selectedJobId}
                            onChange={(event) =>
                                switchProject(event.target.value)
                            }
                            style={styles.select}
                            aria-label="Select project context"
                            disabled={loading}
                        >

                            <option value="">
                                General conversation
                            </option>

                            {projects.map((project) => (

                                <option
                                    key={project.job_id}
                                    value={project.job_id}
                                >

                                    {project.prompt.slice(0, 65)}

                                </option>

                            ))}

                        </select>

                        {/* MODEL SELECTION */}

                        <select
                            value={selectedModel}
                            onChange={(event) =>
                                handleModelChange(event.target.value)
                            }
                            style={{
                                ...styles.select,
                                width: "190px",
                            }}
                            aria-label="Select AI model"
                            disabled={loading || modelsLoading}
                            title="Choose an Ollama model"
                        >

                            <option value="auto">
                                Auto · Recommended
                            </option>

                            {availableModels.map((model) => (

                                <option
                                    key={model.name}
                                    value={model.name}
                                >
                                    {model.name}
                                </option>

                            ))}

                        </select>

                        {/* TASK SELECTION */}

                        <select
                            value={task}
                            onChange={(event) =>
                                setTask(event.target.value)
                            }
                            style={{
                                ...styles.select,
                                width: "145px",
                            }}
                            aria-label="Select assistant task"
                            disabled={loading}
                        >

                            <option value="explanation">Explanation</option>
                            <option value="general">General</option>
                            <option value="reasoning">Reasoning</option>
                            <option value="coding">Coding</option>
                            <option value="debugging">Debugging</option>
                            <option value="planning">Planning</option>
                            <option value="fast">Fast response</option>

                        </select>

                        {/* CLEAR CHAT */}

                        <button
                            onClick={startNewConversation}
                            disabled={loading || messages.length === 0}
                            style={{
                                ...styles.clearButton,
                                opacity:
                                    loading || messages.length === 0
                                        ? 0.5
                                        : 1,
                            }}
                        >

                            <Trash2 size={15} />

                            Clear chat

                        </button>

                    </div>

                </div>

                {/* MODEL AVAILABILITY */}

                {modelsError && (

                    <div
                        style={{
                            padding: "10px 18px",
                            color: "#fca5a5",
                            fontSize: "12px",
                            borderBottom: "1px solid var(--border-color, #334155)",
                        }}
                    >

                        <AlertCircle
                            size={14}
                            style={{
                                verticalAlign: "middle",
                                marginRight: "6px",
                            }}
                        />

                        {modelsError}

                    </div>

                )}

                <div
                    style={{
                        padding: "9px 18px",
                        fontSize: "12px",
                        color: "var(--text-secondary, #94a3b8)",
                        borderBottom: "1px solid var(--border-color, #334155)",
                        display: "flex",
                        justifyContent: "space-between",
                        flexWrap: "wrap",
                        gap: "8px",
                    }}
                >

                    <span>
                        {modelsLoading
                            ? "Checking Ollama models..."
                            : `${availableModels.length} installed model(s) available`}
                    </span>

                    <span style={{ color: "#34d399" }}>
                        {selectedModel === "auto"
                            ? "Automatic model selection"
                            : `Selected: ${selectedModel}`}
                    </span>

                </div>

                {/* MESSAGES */}

                <div style={styles.messages}>

                    {messages.length === 0 && (

                        <div
                            style={{
                                maxWidth: "650px",
                                width: "100%",
                                margin: "auto",
                                textAlign: "center",
                            }}
                        >

                            <div
                                style={{
                                    width: "65px",
                                    height: "65px",
                                    margin: "0 auto 17px",
                                    borderRadius: "20px",
                                    display: "flex",
                                    alignItems: "center",
                                    justifyContent: "center",
                                    background: "rgba(99,102,241,0.18)",
                                }}
                            >

                                <Sparkles
                                    size={32}
                                    color="#a5b4fc"
                                />

                            </div>

                            <h2
                                style={{
                                    fontSize: "22px",
                                    marginBottom: "8px",
                                }}
                            >
                                How can I help you today?
                            </h2>

                            <p style={styles.subtitle}>
                                Ask about datasets, EDA, machine learning,
                                model performance and predictions.
                            </p>

                            <div
                                style={{
                                    display: "grid",
                                    gridTemplateColumns:
                                        "repeat(auto-fit, minmax(210px, 1fr))",
                                    gap: "12px",
                                    marginTop: "28px",
                                }}
                            >

                                {suggestions.map((suggestion) => {

                                    const Icon = suggestion.icon;

                                    return (

                                        <button
                                            key={suggestion.title}
                                            style={styles.suggestion}
                                            onClick={() =>
                                                void sendMessage(
                                                    undefined,
                                                    suggestion.prompt
                                                )
                                            }
                                            disabled={loading}
                                        >

                                            <Icon
                                                size={20}
                                                color="#818cf8"
                                            />

                                            <div>

                                                <div
                                                    style={{
                                                        fontWeight: 650,
                                                        marginBottom: "5px",
                                                    }}
                                                >
                                                    {suggestion.title}
                                                </div>

                                                <div style={styles.muted}>
                                                    Ask AI to explain
                                                </div>

                                            </div>

                                        </button>

                                    );

                                })}

                            </div>

                        </div>

                    )}

                    {/* CONVERSATION MESSAGES */}

                    {messages.map((message, index) => (

                        <div
                            key={message.id}
                            style={{
                                ...styles.messageRow,
                                alignSelf:
                                    message.role === "user"
                                        ? "flex-end"
                                        : "flex-start",
                            }}
                        >

                            <div
                                style={{
                                    ...styles.avatar,
                                    background:
                                        message.role === "user"
                                            ? "rgba(16,185,129,0.15)"
                                            : "rgba(99,102,241,0.18)",
                                    color:
                                        message.role === "user"
                                            ? "#34d399"
                                            : "#a5b4fc",
                                }}
                            >

                                {message.role === "user" ? (
                                    <User size={18} />
                                ) : (
                                    <Bot size={19} />
                                )}

                            </div>

                            <div
                                style={{
                                    ...styles.bubble,
                                    ...(message.role === "user"
                                        ? styles.userBubble
                                        : {}),
                                }}
                            >

                                <div>

                                    {message.content || (

                                        <span style={styles.muted}>

                                            <LoaderCircle
                                                size={15}
                                                className="spin"
                                                style={{
                                                    verticalAlign: "middle",
                                                    marginRight: "8px",
                                                }}
                                            />

                                            Generating response...

                                        </span>

                                    )}

                                    {loading &&
                                        message.role === "assistant" &&
                                        index === messages.length - 1 &&
                                        message.content && (

                                            <span
                                                style={{
                                                    display: "inline-block",
                                                    width: "7px",
                                                    height: "15px",
                                                    background: "#818cf8",
                                                    marginLeft: "4px",
                                                    verticalAlign: "middle",
                                                    borderRadius: "2px",
                                                    animation: "dsBlink 1s infinite",
                                                }}
                                            />

                                        )}

                                </div>

                                {/* RESPONSE MODEL AND TIME */}

                                {message.role === "assistant" &&
                                    message.model && (

                                        <div
                                            style={{
                                                ...styles.muted,
                                                marginTop: "12px",
                                                display: "flex",
                                                flexWrap: "wrap",
                                                alignItems: "center",
                                                gap: "12px",
                                            }}
                                        >

                                            <span>
                                                <BrainCircuit
                                                    size={13}
                                                    style={{
                                                        verticalAlign: "middle",
                                                        marginRight: "5px",
                                                    }}
                                                />

                                                {message.model}
                                            </span>

                                            {message.response_time !== undefined && (

                                                <span>
                                                    <CircleCheck
                                                        size={13}
                                                        style={{
                                                            verticalAlign: "middle",
                                                            marginRight: "5px",
                                                            color: "#34d399",
                                                        }}
                                                    />

                                                    Response: {message.response_time.toFixed(2)}s
                                                </span>

                                            )}

                                        </div>

                                    )}

                                {/* PERFORMANCE METRICS */}

                                {message.role === "assistant" &&
                                    renderPerformance(message)}

                            </div>

                        </div>

                    ))}

                    <div ref={messagesEndRef} />

                </div>

                {/* ERROR */}

                {error && (

                    <div
                        style={{
                            margin: "0 17px 12px",
                            padding: "12px",
                            borderRadius: "9px",
                            background: "rgba(239,68,68,0.1)",
                            color: "#fca5a5",
                            display: "flex",
                            alignItems: "center",
                            gap: "9px",
                            fontSize: "13px",
                        }}
                    >

                        <AlertCircle size={17} />

                        {error}

                    </div>

                )}

                {/* INPUT */}

                <div style={styles.inputArea}>

                    <form
                        onSubmit={(event) =>
                            void sendMessage(event)
                        }
                    >

                        <div style={styles.inputRow}>

                            <textarea
                                value={input}
                                onChange={(event) =>
                                    setInput(event.target.value)
                                }
                                onKeyDown={handleKeyDown}
                                placeholder="Ask anything about data science, ML models or your project..."
                                style={styles.textarea}
                                disabled={loading}
                                rows={2}
                            />

                            {loading ? (

                                <button
                                    type="button"
                                    onClick={stopGeneration}
                                    style={styles.stopButton}
                                >

                                    <Square
                                        size={15}
                                        fill="currentColor"
                                    />

                                    Stop

                                </button>

                            ) : (

                                <button
                                    type="submit"
                                    disabled={!input.trim()}
                                    style={{
                                        ...styles.sendButton,
                                        opacity: !input.trim() ? 0.5 : 1,
                                    }}
                                >

                                    <Send size={17} />

                                    Send

                                </button>

                            )}

                        </div>

                    </form>

                    <div
                        style={{
                            ...styles.muted,
                            marginTop: "10px",
                            textAlign: "center",
                        }}
                    >

                        Enter to send · Shift + Enter for a new line ·
                        Conversations automatically saved in this browser.

                    </div>

                </div>

            </div>

            <style>
                {`
                    @keyframes dsBlink {
                        0%, 50% { opacity: 1; }
                        51%, 100% { opacity: 0; }
                    }
                `}
            </style>

        </div>
    );
}
