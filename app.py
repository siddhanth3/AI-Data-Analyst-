"""
Interactive Streamlit UI for the AI Data Analyst project.

The backend pipeline stays in AnalystEngine. This file focuses on a polished,
graphical interface for provider setup, dataset loading, profiling, chat,
SQL inspection, charts, and session export.
"""

from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv


load_dotenv()

st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #07111f;
    --panel: rgba(15, 23, 42, 0.78);
    --panel-strong: rgba(17, 24, 39, 0.92);
    --line: rgba(148, 163, 184, 0.24);
    --text: #e5f0ff;
    --muted: #9fb0c7;
    --cyan: #22d3ee;
    --blue: #60a5fa;
    --green: #34d399;
    --rose: #fb7185;
    --amber: #fbbf24;
}

html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', sans-serif;
    background:
        radial-gradient(circle at 8% 8%, rgba(34, 211, 238, 0.20), transparent 28%),
        radial-gradient(circle at 86% 10%, rgba(96, 165, 250, 0.18), transparent 30%),
        linear-gradient(135deg, #07111f 0%, #0b172a 52%, #101827 100%);
    color: var(--text);
}

.stApp { background: transparent; }
.block-container { max-width: 1480px; padding-top: 1.1rem; padding-bottom: 2rem; }
[data-testid="stSidebar"] {
    background:
        linear-gradient(180deg, rgba(8, 13, 28, 0.98), rgba(13, 22, 41, 0.98)) !important;
    border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] .stButton > button,
[data-testid="stSidebar"] .stDownloadButton > button {
    width: 100%;
}
[data-testid="stAlert"] {
    border-radius: 12px;
    border: 1px solid rgba(125, 211, 252, 0.24);
    background: rgba(8, 19, 34, 0.94);
    color: #eaf6ff;
}
[data-testid="stAlert"] * {
    color: #eaf6ff;
}
[data-testid="stNotification"] {
    background: rgba(8, 19, 34, 0.96);
    color: #eaf6ff;
}

h1, h2, h3 { letter-spacing: 0; }

.hero {
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(125, 211, 252, 0.28);
    border-radius: 18px;
    padding: 1.35rem 1.45rem;
    background:
        linear-gradient(115deg, rgba(8, 47, 73, 0.90), rgba(30, 41, 59, 0.86) 44%, rgba(49, 46, 129, 0.76)),
        linear-gradient(180deg, rgba(255,255,255,0.08), rgba(255,255,255,0.02));
    box-shadow: 0 28px 90px rgba(0, 0, 0, 0.32);
}
.hero:after {
    content: "";
    position: absolute;
    inset: auto -10% -48% 28%;
    height: 220px;
    background: linear-gradient(90deg, rgba(34,211,238,0.26), rgba(52,211,153,0.20), rgba(251,113,133,0.16));
    filter: blur(38px);
    transform: rotate(-4deg);
}
.hero-content { position: relative; z-index: 1; }
.eyebrow {
    display: inline-flex;
    gap: 0.45rem;
    align-items: center;
    padding: 0.24rem 0.58rem;
    border-radius: 999px;
    color: #cffafe;
    background: rgba(8, 145, 178, 0.20);
    border: 1px solid rgba(103, 232, 249, 0.26);
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
}
.hero-title {
    margin: 0.65rem 0 0.28rem;
    font-size: clamp(2rem, 4vw, 4.3rem);
    line-height: 0.96;
    font-weight: 800;
    color: #f8fbff;
}
.hero-copy {
    max-width: 760px;
    margin: 0;
    color: #cbd5e1;
    font-size: 1.02rem;
}
.hero-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
    margin-top: 1rem;
}
.hero-mini {
    border: 1px solid rgba(226, 232, 240, 0.16);
    border-radius: 12px;
    padding: 0.8rem;
    background: rgba(2, 6, 23, 0.34);
}
.hero-mini strong { display: block; color: #ffffff; font-size: 0.92rem; }
.hero-mini span { color: #a9bdd3; font-size: 0.8rem; }

.panel {
    border: 1px solid var(--line);
    border-radius: 14px;
    background: rgba(8, 19, 34, 0.92);
    box-shadow: 0 18px 60px rgba(0, 0, 0, 0.22);
    padding: 1rem;
}
.glass {
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 14px;
    background:
        linear-gradient(180deg, rgba(255,255,255,0.075), rgba(255,255,255,0.025)),
        rgba(15, 23, 42, 0.68);
}
.section-title {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    margin: 1.15rem 0 0.55rem;
}
.section-title h2, .section-title h3 {
    margin: 0;
}
.pill {
    display: inline-flex;
    align-items: center;
    padding: 0.22rem 0.56rem;
    border-radius: 999px;
    border: 1px solid rgba(125, 211, 252, 0.28);
    background: rgba(14, 165, 233, 0.12);
    color: #bae6fd;
    font-size: 0.78rem;
    font-weight: 700;
}
.status-dot {
    display: inline-block;
    width: 0.55rem;
    height: 0.55rem;
    border-radius: 99px;
    margin-right: 0.35rem;
    background: var(--green);
    box-shadow: 0 0 18px rgba(52, 211, 153, 0.95);
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.8rem;
    margin: 0.85rem 0 0.2rem;
}
.kpi {
    position: relative;
    overflow: hidden;
    border-radius: 14px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    padding: 1rem;
    background: linear-gradient(145deg, rgba(15, 23, 42, 0.88), rgba(30, 41, 59, 0.60));
}
.kpi:before {
    content: "";
    position: absolute;
    inset: 0 0 auto 0;
    height: 3px;
    background: linear-gradient(90deg, var(--cyan), var(--green), var(--rose));
}
.kpi-label {
    color: var(--muted);
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
}
.kpi-value {
    color: #ffffff;
    font-size: 1.9rem;
    font-weight: 800;
    margin-top: 0.25rem;
}
.kpi-note { color: #93a4ba; font-size: 0.8rem; margin-top: 0.18rem; }

.sql-block {
    border: 1px solid rgba(34, 211, 238, 0.28);
    border-left: 4px solid var(--cyan);
    border-radius: 10px;
    padding: 0.9rem 1rem;
    background: rgba(2, 6, 23, 0.88);
    color: #cffafe;
    font-family: 'Cascadia Mono', Consolas, monospace;
    overflow-x: auto;
    white-space: pre-wrap;
}
.insight-box {
    border: 1px solid rgba(34, 211, 238, 0.22);
    border-radius: 14px;
    padding: 0.9rem 1rem;
    background:
        linear-gradient(135deg, rgba(8, 47, 73, 0.46), rgba(15, 23, 42, 0.28)),
        #07111f;
    color: #dff4ff;
    box-shadow: 0 16px 46px rgba(0, 0, 0, 0.28);
}
.insight-item {
    border-bottom: 1px solid rgba(125, 211, 252, 0.12);
    padding: 0.55rem 0;
    line-height: 1.55;
    font-size: 0.94rem;
}
.insight-item:first-child { padding-top: 0; }
.insight-item:last-child { border-bottom: 0; padding-bottom: 0; }
.insight-number {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1.65rem;
    height: 1.65rem;
    margin-right: 0.5rem;
    border-radius: 8px;
    background: linear-gradient(135deg, #38bdf8, #14b8a6);
    color: #042f3c;
    font-weight: 800;
}
.insight-item strong {
    color: #ffffff;
}
.suggestion {
    display: inline-block;
    margin: 0.22rem;
    padding: 0.35rem 0.72rem;
    border-radius: 999px;
    border: 1px solid rgba(96, 165, 250, 0.24);
    color: #bfdbfe;
    background: rgba(37, 99, 235, 0.12);
    font-size: 0.85rem;
}
.chat-row {
    border: 1px solid rgba(125, 211, 252, 0.18);
    border-radius: 13px;
    padding: 0.8rem 0.95rem;
    margin: 0.45rem 0;
    background: #0a1424;
    color: #edf7ff;
}
.chat-role {
    color: #93c5fd;
    font-size: 0.72rem;
    text-transform: uppercase;
    font-weight: 800;
    margin-bottom: 0.2rem;
}

.stTabs [data-baseweb="tab-list"] { gap: 0.35rem; }
.stTabs [data-baseweb="tab"] {
    border-radius: 999px;
    border: 1px solid rgba(148, 163, 184, 0.20);
    padding: 0.55rem 0.9rem;
    background: rgba(15, 23, 42, 0.55);
}
.stButton > button, .stDownloadButton > button {
    border-radius: 10px;
    border: 1px solid rgba(125, 211, 252, 0.24);
    background: linear-gradient(135deg, rgba(14, 165, 233, 0.92), rgba(37, 99, 235, 0.88));
    color: #ffffff;
    font-weight: 800;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: rgba(186, 230, 253, 0.55);
    box-shadow: 0 12px 30px rgba(14, 165, 233, 0.22);
}

@media (max-width: 900px) {
    .hero-grid, .kpi-grid { grid-template-columns: 1fr; }
    .hero-title { font-size: 2.25rem; }
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


PROVIDER_OPTIONS = {
    "OpenRouter free models": "openrouter",
    "Groq": "groq",
    "Gemini": "gemini",
    "OpenAI": "openai",
}

MODEL_OPTIONS = {
    "openrouter": [
        "openai/gpt-oss-120b:free",
        "meta-llama/llama-3.3-70b-instruct:free",
        "deepseek/deepseek-r1:free",
        "qwen/qwen3-coder:free",
    ],
    "groq": ["llama3-70b-8192", "llama3-8b-8192", "mixtral-8x7b-32768"],
    "gemini": ["gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"],
    "openai": ["gpt-4o", "gpt-4o-mini", "gpt-4.1-mini"],
}

KEY_ENV = {
    "openrouter": "OPENROUTER_API_KEY",
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
}

MODEL_ENV = {
    "openrouter": "OPENROUTER_MODEL",
    "groq": "GROQ_MODEL",
    "gemini": "GEMINI_MODEL",
    "openai": "OPENAI_MODEL",
}


def init_state() -> None:
    defaults = {
        "engine": None,
        "engine_key": None,
        "df": None,
        "dataset_name": None,
        "profile": None,
        "chat_history": [],
        "last_result": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def configure_provider(provider: str, api_key: str, model: str) -> None:
    os.environ["LLM_PROVIDER"] = provider
    os.environ[KEY_ENV[provider]] = api_key
    os.environ[MODEL_ENV[provider]] = model

    import config as cfg

    cfg.config.LLM_PROVIDER = provider
    setattr(cfg.config, KEY_ENV[provider], api_key)
    setattr(cfg.config, MODEL_ENV[provider], model)


def get_engine(provider: str, api_key: str, model: str):
    api_key = api_key.strip()
    configure_provider(provider, api_key, model)
    engine_key = f"{provider}:{model}:{api_key[:8]}"
    if st.session_state.engine is None or st.session_state.engine_key != engine_key:
        from analyst_engine import AnalystEngine

        st.session_state.engine = AnalystEngine()
        st.session_state.engine_key = engine_key
    return st.session_state.engine


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def clean_insight_text(text: str) -> str:
    cleaned = str(text or "")
    cleaned = cleaned.replace("×", "x").replace("÷", "/")
    cleaned = re.sub(r"```(?:\w+)?", "", cleaned)
    cleaned = cleaned.replace("```", "")
    cleaned = re.sub(r"^\s{0,3}#{1,6}\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__(.*?)__", r"\1", cleaned)
    cleaned = re.sub(r"^\s*[-*]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def split_insights(text: str) -> list[str]:
    cleaned = clean_insight_text(text)
    if not cleaned:
        return []
    parts = re.split(r"\n\s*(?=(?:Insight\s*)?\d+[.)]\s+|\d+\s+)", cleaned)
    parts = [part.strip() for part in parts if part.strip()]
    if len(parts) <= 1:
        parts = [part.strip() for part in cleaned.split("\n\n") if part.strip()]
    return parts or [cleaned]


def render_insights(text: str) -> None:
    items = split_insights(text)
    if not items:
        return
    rendered = []
    for index, item in enumerate(items, start=1):
        item = re.sub(r"^(?:Insight\s*)?\d+[.)]?\s*", "", item, flags=re.IGNORECASE).strip()
        headline, sep, detail = item.partition(":")
        if sep and len(headline) <= 140:
            body = f"<strong>{html.escape(headline.strip())}:</strong> {html.escape(detail.strip())}"
        else:
            body = html.escape(item)
        body = body.replace("\n", "<br>")
        rendered.append(f"<div class='insight-item'><span class='insight-number'>{index}</span>{body}</div>")
    html_block("<div class='insight-box'>" + "".join(rendered) + "</div>")


def render_hero(provider_label: str, model: str, ready: bool) -> None:
    state = "Dataset ready" if ready else "Waiting for dataset"
    html_block(
        f"""
        <div class="hero">
          <div class="hero-content">
            <span class="eyebrow"><span class="status-dot"></span>{html.escape(state)}</span>
            <div class="hero-title">AI Data Analyst</div>
            <p class="hero-copy">
              Explore CSV data with natural language, inspect generated SQL, view charts,
              and keep the entire analysis flow in one interactive workspace.
            </p>
            <div class="hero-grid">
              <div class="hero-mini"><strong>Provider</strong><span>{html.escape(provider_label)}</span></div>
              <div class="hero-mini"><strong>Model</strong><span>{html.escape(model)}</span></div>
              <div class="hero-mini"><strong>Workflow</strong><span>Profile -> Ask -> Chart -> Export</span></div>
            </div>
          </div>
        </div>
        """
    )


def render_kpis(df: pd.DataFrame) -> None:
    missing = int(df.isna().sum().sum())
    numeric = len(df.select_dtypes(include="number").columns)
    memory = df.memory_usage(deep=True).sum() / 1024 / 1024
    html_block(
        f"""
        <div class="kpi-grid">
          <div class="kpi"><div class="kpi-label">Rows</div><div class="kpi-value">{len(df):,}</div><div class="kpi-note">records loaded</div></div>
          <div class="kpi"><div class="kpi-label">Columns</div><div class="kpi-value">{len(df.columns):,}</div><div class="kpi-note">fields available</div></div>
          <div class="kpi"><div class="kpi-label">Missing</div><div class="kpi-value">{missing:,}</div><div class="kpi-note">blank cells</div></div>
          <div class="kpi"><div class="kpi-label">Size</div><div class="kpi-value">{memory:.1f} MB</div><div class="kpi-note">{numeric} numeric columns</div></div>
        </div>
        """
    )


def render_column_gallery(df: pd.DataFrame) -> None:
    cols = []
    for name in df.columns[:16]:
        dtype = str(df[name].dtype)
        nulls = int(df[name].isna().sum())
        cols.append(
            f"<span class='suggestion'>{html.escape(str(name))} | {html.escape(dtype)} | {nulls:,} nulls</span>"
        )
    html_block("<div>" + "".join(cols) + "</div>")


def render_profile(profile: dict, df: pd.DataFrame) -> None:
    html_block('<div class="section-title"><h2>Dataset cockpit</h2><span class="pill">Live profile</span></div>')
    render_kpis(df)
    tabs = st.tabs(["Preview", "Columns", "Profile JSON"])
    with tabs[0]:
        st.dataframe(df.head(120), width="stretch", height=420)
    with tabs[1]:
        render_column_gallery(df)
        st.dataframe(
            pd.DataFrame(
                {
                    "column": df.columns,
                    "dtype": [str(df[col].dtype) for col in df.columns],
                    "missing": [int(df[col].isna().sum()) for col in df.columns],
                    "unique": [int(df[col].nunique(dropna=True)) for col in df.columns],
                }
            ),
            width="stretch",
            height=420,
        )
    with tabs[2]:
        st.json(profile)


def render_chat_history() -> None:
    if not st.session_state.chat_history:
        return
    html_block('<div class="section-title"><h3>Conversation</h3><span class="pill">Recent turns</span></div>')
    for message in st.session_state.chat_history[-6:]:
        role = "You" if message["role"] == "user" else "Analyst"
        content = html.escape(clean_insight_text(str(message["content"])))
        html_block(f"<div class='chat-row'><div class='chat-role'>{role}</div><div>{content}</div></div>")


def render_result(result) -> None:
    status = "Completed" if result.success else "Needs attention"
    html_block(f'<div class="section-title"><h2>Analysis result</h2><span class="pill">{status}</span></div>')

    if result.insights:
        render_insights(result.insights)

    tabs = st.tabs(["Chart", "Result table", "SQL", "Suggestions", "Errors"])
    with tabs[0]:
        if result.chart is not None:
            st.plotly_chart(result.chart, width="stretch")
        else:
            st.info("No chart was generated for this question.")
    with tabs[1]:
        if result.result_df is not None:
            st.dataframe(result.result_df, width="stretch", height=420)
            st.download_button(
                "Download result CSV",
                data=result.result_df.to_csv(index=False),
                file_name="query_result.csv",
                mime="text/csv",
            )
        else:
            st.info("No result table returned.")
    with tabs[2]:
        if result.sql:
            html_block(f"<div class='sql-block'>{html.escape(result.sql)}</div>")
        else:
            st.info("No SQL generated.")
    with tabs[3]:
        if result.suggestions:
            html_block("".join(f"<span class='suggestion'>{html.escape(str(item))}</span>" for item in result.suggestions))
        else:
            st.info("No follow-up suggestions returned.")
    with tabs[4]:
        if result.execution_errors:
            for err in result.execution_errors:
                st.code(str(err))
        else:
            st.success("No execution errors.")


init_state()

with st.sidebar:
    st.markdown("### Control center")
    current_provider = os.getenv("LLM_PROVIDER", "openrouter")
    provider_labels = list(PROVIDER_OPTIONS.keys())
    default_label = next(
        (label for label, value in PROVIDER_OPTIONS.items() if value == current_provider),
        "OpenRouter free models",
    )
    provider_label = st.radio(
        "LLM provider",
        provider_labels,
        index=provider_labels.index(default_label),
    )
    provider = PROVIDER_OPTIONS[provider_label]

    default_model = os.getenv(MODEL_ENV[provider], MODEL_OPTIONS[provider][0])
    model_choices = MODEL_OPTIONS[provider]
    if default_model not in model_choices:
        model_choices = [default_model] + model_choices
    model = st.selectbox("Model", model_choices, index=model_choices.index(default_model))

    api_key = st.text_input(
        "API key",
        value=os.getenv(KEY_ENV[provider], ""),
        type="password",
        placeholder="Paste provider key",
    )

    st.divider()
    st.markdown("### Dataset")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    sample_path = Path(__file__).parent / "data" / "sample_retail_sales.csv"

    load_uploaded = st.button("Load uploaded CSV", type="primary", disabled=uploaded is None or not api_key)
    load_sample = st.button("Load sample dataset", disabled=not sample_path.exists() or not api_key)

    if st.session_state.engine is not None:
        st.divider()
        st.markdown("### Session")
        if st.button("Reset chat"):
            st.session_state.chat_history = []
            st.session_state.last_result = None
            st.session_state.engine.reset_session()
            st.rerun()

        session_data = st.session_state.engine.get_session_export()
        st.download_button(
            "Export session JSON",
            data=json.dumps(session_data, indent=2, default=str),
            file_name="session_export.json",
            mime="application/json",
        )

render_hero(provider_label, model, st.session_state.df is not None)

if load_uploaded or load_sample:
    try:
        if load_uploaded and uploaded is not None:
            df = pd.read_csv(uploaded)
            dataset_name = uploaded.name
        else:
            df = pd.read_csv(sample_path)
            dataset_name = "sample_retail_sales"

        with st.spinner("Loading and profiling dataset..."):
            engine = get_engine(provider, api_key, model)
            profile = engine.load_dataset(df, dataset_name)
        st.session_state.df = df
        st.session_state.dataset_name = dataset_name
        st.session_state.profile = profile
        st.session_state.chat_history = []
        st.session_state.last_result = None
        st.success(f"Loaded {dataset_name}: {len(df):,} rows x {len(df.columns):,} columns")
    except Exception as exc:
        st.error(str(exc))

if not api_key:
    st.info("Add an API key in the sidebar to load a dataset and ask questions.")

if st.session_state.df is not None and st.session_state.profile is not None:
    render_profile(st.session_state.profile, st.session_state.df)

    html_block('<div class="section-title"><h2>Ask the analyst</h2><span class="pill">Natural language to SQL</span></div>')
    prompt_cols = st.columns([2, 1])
    with prompt_cols[0]:
        question = st.chat_input("Ask something like: What are the top 5 products by revenue?")
    with prompt_cols[1]:
        st.markdown(
            "<div class='panel'>Try: monthly trend, top regions, category mix, anomalies, correlations.</div>",
            unsafe_allow_html=True,
        )

    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.spinner("Running the multi-agent analysis..."):
            result = st.session_state.engine.query(question)
        st.session_state.last_result = result
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": result.insights,
                "metadata": {
                    "sql": result.sql,
                    "success": result.success,
                    "row_count": result.row_count,
                    "col_count": result.col_count,
                },
            }
        )

    render_chat_history()
    if st.session_state.last_result is not None:
        render_result(st.session_state.last_result)
else:
    st.markdown(
        """
        <div class="panel" style="margin-top: 1rem;">
          <h3 style="margin-top:0;">Start with a dataset</h3>
          <p style="color:#a9bdd3; margin-bottom:0;">
            Use the sidebar to load the included retail sample or upload your own CSV.
            Once loaded, the dashboard will reveal profile metrics, column details,
            query results, SQL, charts, and export controls.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
