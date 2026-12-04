import html
import os
import time
import uuid

import logfire
import requests
import streamlit as st
from dotenv import load_dotenv

# Load environment variables explicitly from the root directory
env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
load_dotenv(dotenv_path=env_path)

# Initialize Logfire safely
try:
    _token = os.getenv("LOGFIRE_TOKEN") or None
    logfire.configure(token=_token, send_to_logfire="if-token-present")
    LOGFIRE_STATUS = "Connected" if _token else "Local Only"
except Exception as e:
    print(f"Logfire Init Error in UI: {e}")
    LOGFIRE_STATUS = "Standby"


# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Enterprise Agentic AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

BACKEND_URL = (os.getenv("BACKEND_URL") or "http://localhost:8000").rstrip("/")
ACTIVE_MODEL = (os.getenv("GROQ_MODEL") or "qwen/qwen3.8-27b").removeprefix("groq:")
AI_AVATAR = "⚡"
USER_AVATAR = "👤"

STARTER_PROMPTS = [
    {
        "icon": "📐",
        "title": "HPA vs VPA Autoscaling",
        "subtitle": "Compare horizontal & vertical pod scaling in Kubernetes",
        "prompt": "What is the difference between HPA and VPA in Kubernetes?",
    },
    {
        "icon": "🧵",
        "title": "Redis Work Queue Setup",
        "subtitle": "Deploy Redis & fill tasks for parallel Kubernetes Jobs",
        "prompt": "How do you start Redis for a Kubernetes work queue?",
    },
    {
        "icon": "⏱️",
        "title": "CronJobs & Job Monitoring",
        "subtitle": "Schedule recurring Jobs and inspect pod completion status",
        "prompt": "How do CronJobs work in Kubernetes and how do you monitor a Job?",
    },
    {
        "icon": "🛡️",
        "title": "NeMo Guardrails Gate",
        "subtitle": "Test how off-topic inputs are blocked before RAG runs",
        "prompt": "Tell me a funny joke",
    },
]


# --- PRODUCTION CSS (SINGLE-VIEWPORT LANDING + GLASSMORPHIC THEME) ---
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --border-subtle: color-mix(in srgb, var(--text-color) 14%, transparent);
    --border-accent: rgba(99, 102, 241, 0.42);
    --text-muted: color-mix(in srgb, var(--text-color) 66%, transparent);
    --surface-glass: color-mix(in srgb, var(--secondary-background-color) 84%, transparent);
    --surface-card: color-mix(in srgb, var(--background-color) 65%, var(--secondary-background-color));
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

code, pre, .mono {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important;
}

/* Hide Streamlit footer & Deploy button while keeping sidebar toggle and 3-dots MainMenu */
footer, [data-testid="stDeployButton"] {
    display: none !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.5rem !important;
}

.stApp {
    background:
        radial-gradient(900px 360px at 50% -100px, rgba(99, 102, 241, 0.14), transparent 70%),
        radial-gradient(700px 300px at 88% 12%, rgba(34, 211, 238, 0.08), transparent 65%),
        var(--background-color);
    color: var(--text-color);
}

/* Compact main container so landing screen fits cleanly in 1 viewport */
[data-testid="stMainBlockContainer"] {
    max-width: 980px;
    padding-top: 1.65rem !important;
    padding-bottom: 4.5rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: var(--secondary-background-color);
    border-right: 1px solid var(--border-subtle);
}

section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 0.75rem;
    padding-bottom: 0.75rem;
}

section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.6rem !important;
}

section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
    gap: 0.65rem !important;
    margin-top: 0.35rem !important;
    margin-bottom: 0.45rem !important;
}

section[data-testid="stSidebar"] div[data-testid="stButton"] > button,
section[data-testid="stSidebar"] div[data-testid="stDownloadButton"] > button {
    min-height: 40px !important;
    padding: 0.45rem 0.75rem !important;
    font-size: 0.80rem !important;
    border-radius: 10px !important;
}

.side-card {
    background: var(--surface-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.75rem 0.85rem;
    margin-bottom: 0.65rem;
}

.side-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.45rem;
    margin-bottom: 0.5rem;
}

.side-stat {
    background: color-mix(in srgb, var(--background-color) 72%, transparent);
    border: 1px solid var(--border-subtle);
    border-radius: 9px;
    padding: 0.4rem 0.55rem;
}

.side-stat-label {
    font-size: 0.66rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-muted);
}

.side-stat-val {
    font-size: 0.84rem;
    font-weight: 700;
    color: var(--text-color);
    margin-top: 0.1rem;
}

.side-meta {
    font-size: 0.74rem;
    color: var(--text-muted);
    line-height: 1.5;
}

.side-meta code {
    color: #6366F1;
    background: rgba(99, 102, 241, 0.12);
    padding: 0.08rem 0.32rem;
    border-radius: 5px;
    font-size: 0.71rem;
}

/* Top command bar */
.topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
    padding: 0.65rem 1rem;
    border-radius: 14px;
    background: var(--surface-glass);
    border: 1px solid var(--border-subtle);
    backdrop-filter: blur(14px);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.12);
    margin-bottom: 0.9rem;
}

.brand-wrap {
    display: flex;
    align-items: center;
    gap: 0.65rem;
}

.brand-icon {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    display: grid;
    place-items: center;
    font-size: 1.05rem;
    color: #FFFFFF;
    background: linear-gradient(135deg, #6366F1, #22D3EE);
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35);
}

.brand-name {
    font-size: 0.98rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--text-color);
    line-height: 1.15;
}

.brand-sub {
    font-size: 0.72rem;
    color: var(--text-muted);
}

.pill-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
}

.pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.24rem 0.62rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    border: 1px solid var(--border-subtle);
    background: var(--surface-card);
    color: var(--text-color);
    white-space: nowrap;
}

.dot-live {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10B981;
    box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.22);
    animation: pulse-live 2s infinite;
}

@keyframes pulse-live {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.65; transform: scale(0.92); }
}

.pill-online {
    border-color: rgba(16, 185, 129, 0.4);
    background: rgba(16, 185, 129, 0.12);
    color: #10B981;
}

.pill-offline {
    border-color: rgba(239, 68, 68, 0.42);
    background: rgba(239, 68, 68, 0.12);
    color: #EF4444;
}

.pill-model {
    border-color: rgba(99, 102, 241, 0.4);
    background: rgba(99, 102, 241, 0.12);
    color: #6366F1;
}

/* Landing welcome hero — tuned to fit effortlessly in 1 viewport */
.welcome-wrap {
    text-align: center;
    padding: 0.75rem 0.5rem 0.65rem 0.5rem;
}

.eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.24rem 0.75rem;
    border-radius: 999px;
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #6366F1;
    border: 1px solid rgba(99, 102, 241, 0.35);
    background: rgba(99, 102, 241, 0.10);
    margin-bottom: 0.55rem;
}

.welcome-title {
    font-size: clamp(1.55rem, 3vw, 2.25rem);
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.15;
    margin: 0 auto 0.45rem auto;
    background: linear-gradient(135deg, var(--text-color) 0%, #6366F1 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.welcome-desc {
    color: var(--text-muted);
    font-size: 0.90rem;
    max-width: 620px;
    margin: 0 auto 0.65rem auto;
    line-height: 1.45;
}

.stack-strip {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 0.45rem;
    margin-bottom: 0.35rem;
}

.stack-chip {
    font-size: 0.72rem;
    color: var(--text-muted);
    padding: 0.2rem 0.55rem;
    border-radius: 8px;
    background: var(--surface-card);
    border: 1px solid var(--border-subtle);
}

/* Starter prompt buttons styled as modern cards (scoped to main area only) */
[data-testid="stMainBlockContainer"] div[data-testid="stButton"] > button[kind="secondary"] {
    background: var(--surface-glass);
    border: 1px solid var(--border-subtle);
    border-radius: 13px;
    padding: 0.72rem 0.95rem;
    text-align: left;
    justify-content: flex-start;
    color: var(--text-color);
    min-height: 66px;
    transition: transform 0.16s ease, border-color 0.18s ease, box-shadow 0.2s ease, background 0.2s ease;
}

[data-testid="stMainBlockContainer"] div[data-testid="stButton"] > button[kind="secondary"]:hover {
    transform: translateY(-2px);
    border-color: rgba(99, 102, 241, 0.55);
    background: color-mix(in srgb, #6366F1 10%, var(--secondary-background-color));
    box-shadow: 0 10px 24px rgba(99, 102, 241, 0.16);
}

[data-testid="stMainBlockContainer"] div[data-testid="stButton"] > button[kind="secondary"] p {
    font-size: 0.84rem;
    line-height: 1.35;
    margin: 0;
}

div[data-testid="stButton"] > button[kind="primary"] {
    background: linear-gradient(135deg, #4F46E5, #6366F1);
    border: 1px solid rgba(129, 140, 248, 0.45);
    color: #FFFFFF;
    border-radius: 11px;
    font-weight: 600;
    box-shadow: 0 6px 18px rgba(79, 70, 229, 0.26);
}

/* Route badges inside chat replies */
.meta-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-bottom: 0.55rem;
}

.badge-tech {
    border-color: rgba(14, 165, 233, 0.38);
    background: rgba(14, 165, 233, 0.12);
    color: #0284C7;
}

.badge-mem {
    border-color: rgba(139, 92, 246, 0.38);
    background: rgba(139, 92, 246, 0.12);
    color: #7C3AED;
}

.badge-guard {
    border-color: rgba(245, 158, 11, 0.42);
    background: rgba(245, 158, 11, 0.14);
    color: #D97706;
}

.badge-cache {
    border-color: rgba(16, 185, 129, 0.42);
    background: rgba(16, 185, 129, 0.14);
    color: #059669;
}

.badge-gemini {
    border-color: rgba(99, 102, 241, 0.42);
    background: rgba(99, 102, 241, 0.14);
    color: #6366F1;
}

/* Chat message cards */
div[data-testid="stChatMessage"] {
    background: var(--surface-glass);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.65rem;
    backdrop-filter: blur(8px);
}

/* Source evidence cards */
.source-card {
    background: var(--surface-card);
    border: 1px solid var(--border-subtle);
    border-left: 3px solid #6366F1;
    border-radius: 10px;
    padding: 0.72rem 0.9rem;
    margin-bottom: 0.5rem;
    font-size: 0.83rem;
    color: var(--text-color);
    line-height: 1.5;
    white-space: pre-wrap;
    word-break: break-word;
}

.source-header {
    display: flex;
    justify-content: space-between;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #6366F1;
    margin-bottom: 0.32rem;
}

/* Chat input bar polish */
[data-testid="stBottomBlockContainer"] {
    background: linear-gradient(180deg, transparent 0%, var(--background-color) 35%) !important;
    padding-top: 0.5rem !important;
    padding-bottom: 0.85rem !important;
}

[data-testid="stChatInput"] > div {
    background: var(--secondary-background-color) !important;
    border: 1px solid rgba(99, 102, 241, 0.38) !important;
    border-radius: 14px !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.18) !important;
}

/* Mobile & Tablet responsiveness */
@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"] {
        padding-top: 1.25rem !important;
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
    }
    .topbar {
        padding: 0.55rem 0.75rem;
        margin-bottom: 0.65rem;
    }
    .welcome-wrap {
        padding: 0.35rem 0.25rem 0.45rem 0.25rem;
    }
    .welcome-desc {
        font-size: 0.82rem;
    }
    div[data-testid="stButton"] > button[kind="secondary"] {
        min-height: 54px;
        padding: 0.58rem 0.75rem;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


# --- HELPERS ---
@st.cache_data(ttl=15, show_spinner=False)
def check_backend_health(url: str) -> tuple[bool, float | None]:
    start = time.perf_counter()
    try:
        r = requests.get(f"{url}/", timeout=2.5)
        latency_ms = (time.perf_counter() - start) * 1000
        return r.status_code == 200, round(latency_ms, 1)
    except Exception:
        return False, None


def classify_route(thought_process: list[str]) -> tuple[str, str]:
    joined = " ".join(thought_process).lower()
    if "guardrails fired" in joined:
        return "🛡️ Guardrails Gate", "badge-guard"
    if "intent: technical" in joined or "context retrieved" in joined:
        return "🔍 Technical RAG", "badge-tech"
    if "conversational" in joined or "memory" in joined:
        return "💬 Conversational Memory", "badge-mem"
    return "⚙️ Agent Pipeline", "badge-tech"


def render_meta_strip(thought_process: list[str], latency_s: float | None, sources_count: int):
    route_label, route_cls = classify_route(thought_process)
    has_cache_hit = any("cache: hit" in s.lower() for s in thought_process)
    used_gemini = any("fallback: gemini" in s.lower() for s in thought_process)

    pills = [f'<span class="pill {route_cls}">{html.escape(route_label)}</span>']
    if used_gemini:
        pills.append('<span class="pill badge-gemini">✨ Gemini Fallback</span>')
    if has_cache_hit:
        pills.append('<span class="pill badge-cache">⚡ Cache Hit</span>')
    if sources_count > 0:
        pills.append(f'<span class="pill">{sources_count} Reranked Chunks</span>')
    if latency_s is not None:
        pills.append(f'<span class="pill">⏱ {latency_s:.2f}s</span>')

    st.markdown(f'<div class="meta-strip">{"".join(pills)}</div>', unsafe_allow_html=True)


def render_sources(sources: list[str]):
    if not sources:
        return
    with st.expander(f"📄 Retrieved Context ({len(sources)} reranked chunks)", expanded=False):
        for idx, raw_source in enumerate(sources, start=1):
            clean = raw_source.removeprefix("CONTENT: ").strip()
            escaped = html.escape(clean)
            st.markdown(
                f'<div class="source-card">'
                f'<div class="source-header"><span>Chunk #{idx}</span><span>{len(clean)} chars</span></div>'
                f"{escaped}</div>",
                unsafe_allow_html=True,
            )


def render_thought_process(thought_process: list[str], expanded: bool = False):
    if not thought_process:
        return
    with st.expander("🧠 Agent Reasoning Steps", expanded=expanded):
        for step in thought_process:
            st.markdown(f"- `⚙️` {step}")


def export_markdown(messages: list[dict]) -> str:
    lines = ["# Enterprise Agentic RAG — Chat Export\n"]
    for msg in messages:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"## {role}\n\n{msg['content']}\n")
        if msg.get("thought_process"):
            lines.append("**Reasoning:** " + " → ".join(msg["thought_process"]) + "\n")
    return "\n---\n\n".join(lines)


def stream_words(text: str):
    """Smooth, high-speed word-chunk streaming for snappy production UX."""
    words = text.split(" ")
    step = 4
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + step])
        if i + step < len(words):
            chunk += " "
        yield chunk
        time.sleep(0.01)


# --- SESSION MANAGEMENT ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    logfire.info(f"✨ New User Session Created: {st.session_state.session_id}")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

if "graph_png" not in st.session_state:
    st.session_state.graph_png = None


backend_ok, ping_ms = check_backend_health(BACKEND_URL)


# --- SIDEBAR CONTROL CENTER (COMPACT SINGLE-VIEWPORT) ---
with st.sidebar:
    st.markdown(
        f"""
<div style="margin-bottom: 0.35rem;">
  <div style="font-size: 1.05rem; font-weight: 800; color: var(--text-color);">🧠 Agent OS</div>
  <div style="font-size: 0.72rem; color: var(--text-muted);">Production Control Center</div>
</div>
<div class="side-card">
  <div class="side-grid">
    <div class="side-stat">
      <div class="side-stat-label">Backend</div>
      <div class="side-stat-val" style="color: {'#10B981' if backend_ok else '#EF4444'};">
        {'● Online' if backend_ok else '● Offline'}
      </div>
    </div>
    <div class="side-stat">
      <div class="side-stat-label">Turns</div>
      <div class="side-stat-val">{len(st.session_state.messages) // 2}</div>
    </div>
  </div>
  <div class="side-meta">
    Model: <code>{html.escape(ACTIVE_MODEL)}</code><br/>
    Thread: <code>{html.escape(st.session_state.session_id[:8])}</code> · Logfire: <code>{html.escape(LOGFIRE_STATUS)}</code>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    col_a1, col_a2 = st.columns(2, gap="medium")
    if col_a1.button("🔄 Refresh", key="refresh_health", width="stretch"):
        check_backend_health.clear()
        st.rerun()
    if col_a2.button("🗑️ Reset", key="clear_chat", width="stretch", type="primary"):
        logfire.warn(f"🗑️ Memory Wipe Triggered for session: {st.session_state.session_id}")
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.pending_prompt = None
        st.rerun()

    with st.expander("⚡ Quick Prompts", expanded=False):
        for idx, item in enumerate(STARTER_PROMPTS):
            if st.button(f"{item['icon']} {item['title']}", key=f"side_prompt_{idx}", width="stretch"):
                st.session_state.pending_prompt = item["prompt"]
                st.rerun()

    with st.expander("🗺️ Agent Graph", expanded=False):
        if st.button("Load Workflow Diagram", key="view_graph", width="stretch"):
            try:
                r = requests.get(f"{BACKEND_URL}/graph", timeout=10)
                if r.status_code == 200 and r.headers.get("content-type", "").startswith("image/"):
                    st.session_state.graph_png = r.content
                else:
                    st.warning("Graph preview unavailable.")
            except Exception as exc:
                st.error(f"Could not load graph: {exc}")
        if st.session_state.graph_png:
            st.image(st.session_state.graph_png, caption="Live Agent StateGraph", width="stretch")

    if st.session_state.messages:
        st.download_button(
            "📥 Export Chat (.md)",
            data=export_markdown(st.session_state.messages),
            file_name=f"rag-chat-{st.session_state.session_id[:8]}.md",
            mime="text/markdown",
            width="stretch",
        )


# --- COMPACT TOP COMMAND BAR ---
status_pill = (
    f'<span class="pill pill-online"><span class="dot-live"></span>Online · {ping_ms} ms</span>'
    if backend_ok
    else '<span class="pill pill-offline">● API Offline</span>'
)

st.markdown(
    f"""
<div class="topbar">
  <div class="brand-wrap">
    <div class="brand-icon">⚡</div>
    <div>
      <div class="brand-name">Enterprise Agentic AI</div>
      <div class="brand-sub">LangGraph · NeMo Guardrails · FlashRank · Qdrant</div>
    </div>
  </div>
  <div class="pill-row">
    {status_pill}
    <span class="pill pill-model">{html.escape(ACTIVE_MODEL)}</span>
    <span class="pill mono">#{html.escape(st.session_state.session_id[:8])}</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)


# --- SINGLE-VIEWPORT LANDING STATE ---
if not st.session_state.messages:
    st.markdown(
        """
<div class="welcome-wrap">
  <div class="eyebrow">✦ Neuro-Symbolic Enterprise RAG</div>
  <h1 class="welcome-title">Ask your Enterprise Knowledge Base</h1>
  <p class="welcome-desc">
    High-precision answers grounded in Kubernetes, Intel hardware &amp; Networking docs — with zero-latency FlashRank reranking and NeMo safety rails.
  </p>
  <div class="stack-strip">
    <span class="stack-chip">🛡️ NeMo Guardrails Gate</span>
    <span class="stack-chip">🧠 Memory-Aware Planner</span>
    <span class="stack-chip">🔎 Qdrant Top-15 → FlashRank Top-5</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    cols = st.columns(2, gap="small")
    for idx, item in enumerate(STARTER_PROMPTS):
        with cols[idx % 2]:
            label = f"{item['icon']} **{item['title']}**\n\n{item['subtitle']}"
            if st.button(label, key=f"starter_{idx}", width="stretch"):
                st.session_state.pending_prompt = item["prompt"]
                st.rerun()


# --- CHAT HISTORY ---
for message in st.session_state.messages:
    avatar = AI_AVATAR if message["role"] == "assistant" else USER_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        if message["role"] == "assistant":
            render_meta_strip(
                message.get("thought_process", []),
                message.get("latency_s"),
                len(message.get("sources", [])),
            )
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_thought_process(message.get("thought_process", []), expanded=False)
            render_sources(message.get("sources", []))


# --- CHAT INPUT OR PROMPT CLICK ---
typed_prompt = st.chat_input("Ask a technical question or test guardrails...")
prompt = typed_prompt or st.session_state.pending_prompt
if st.session_state.pending_prompt:
    st.session_state.pending_prompt = None

if prompt:
    with logfire.span(
        "💬 User Chat Interaction",
        user_query=prompt,
        session_id=st.session_state.session_id,
    ):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar=AI_AVATAR):
            t0 = time.perf_counter()
            data = {}
            with st.status("🔍 Routing through Guardrails & LangGraph...", expanded=True) as status:
                try:
                    with logfire.span("📡 Calling RAG Backend"):
                        response = requests.post(
                            f"{BACKEND_URL}/query",
                            json={"q": prompt, "thread_id": st.session_state.session_id},
                            timeout=90,
                        )
                        response.raise_for_status()
                        data = response.json()

                    steps = data.get("thought_process") or []
                    for step in steps:
                        st.write(f"⚙️ {step}")

                    status.update(label="✅ Response Ready", state="complete", expanded=False)
                except Exception as e:
                    logfire.error(f"❌ UI-Backend Connection Failed: {e}")
                    status.update(label="❌ Backend Connection Failed", state="error", expanded=True)
                    st.error(f"Could not reach backend at `{BACKEND_URL}`. ({e})")
                    st.stop()

            latency_s = round(time.perf_counter() - t0, 2)
            thought_process = data.get("thought_process") or []
            sources = data.get("sources") or []
            full_answer = data.get("answer") or "No response."

            render_meta_strip(thought_process, latency_s, len(sources))
            st.write_stream(stream_words(full_answer))
            render_thought_process(thought_process, expanded=False)
            render_sources(sources)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": full_answer,
                    "thought_process": thought_process,
                    "sources": sources,
                    "latency_s": latency_s,
                }
            )
            logfire.info("✅ Chat cycle completed successfully.")
