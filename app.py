import hmac
import json
import os
import re
import tempfile
import time
from datetime import date, datetime, timedelta
from typing import Literal, Optional
from urllib.parse import quote_plus

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from dotenv import load_dotenv
from langchain_community.utilities import SQLDatabase
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, inspect, text

load_dotenv()

# On Streamlit Community Cloud there is no .env file - secrets are configured
# through their web UI into st.secrets instead. Bridge them into os.environ so
# every os.environ[...] lookup in this file keeps working unchanged either way.
try:
    for _key, _value in st.secrets.items():
        os.environ.setdefault(_key, str(_value))
except Exception:
    pass  # no secrets.toml locally - .env already covers that case

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------
BG = "#10131A"
SURFACE = "#171B23"
CARD = "#1B212B"
BORDER = "#262C39"
TEXT = "#E7E9EE"
MUTED = "#8A93A6"
ACCENT = "#D9A441"
ACCENT_SOFT = "#3A2F1C"
DATA_COLORS = ["#D9A441", "#5FA8D3", "#7BC29A", "#C97B63", "#9B8AC4", "#6FBF73"]

CHART_TEMPLATE = go.layout.Template(
    layout=dict(
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(family="IBM Plex Mono, monospace", color=TEXT, size=13),
        colorway=DATA_COLORS,
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER, automargin=True),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER, automargin=True),
        title=dict(font=dict(family="Space Grotesk, sans-serif", size=16, color=TEXT), x=0.02),
        margin=dict(t=16, l=10, r=10, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor=SURFACE, font=dict(family="IBM Plex Mono, monospace", color=TEXT)),
    )
)
pio.templates["console"] = CHART_TEMPLATE
pio.templates.default = "console"
px.defaults.color_discrete_sequence = DATA_COLORS

st.set_page_config(page_title="Query Console", page_icon="◆", layout="wide")

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {{
        font-family: 'IBM Plex Sans', sans-serif;
    }}
    #MainMenu, footer, [data-testid="stDecoration"] {{ visibility: hidden; }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stAppViewContainer"] {{ background: {BG}; }}
    .block-container {{ padding-top: 2.2rem; max-width: 900px; }}

    /* ---- header ---- */
    .console-eyebrow {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.14em;
        color: {ACCENT};
        text-transform: uppercase;
        margin-bottom: 0.3rem;
    }}
    .console-title {{
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 600;
        font-size: 2.1rem;
        color: {TEXT};
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.01em;
    }}
    .console-sub {{
        color: {MUTED};
        font-size: 0.95rem;
        margin-bottom: 0.4rem;
    }}
    .console-rule {{
        height: 2px;
        width: 100%;
        margin: 1.1rem 0 1.6rem 0;
        background: linear-gradient(90deg, {ACCENT} 0%, {BORDER} 40%, transparent 75%);
    }}
    .status-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.78rem;
        color: {MUTED};
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 999px;
        padding: 0.3rem 0.75rem;
    }}
    .status-dot {{
        width: 6px; height: 6px; border-radius: 50%;
        background: #6FBF73;
        box-shadow: 0 0 6px #6FBF7399;
    }}

    /* ---- try-asking chip row ---- */
    .chip-eyebrow {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.68rem;
        letter-spacing: 0.12em;
        color: {MUTED};
        text-transform: uppercase;
        margin: 0 0 0.5rem 0;
    }}
    div[data-testid="stHorizontalBlock"] .stButton > button {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.76rem;
        background: {CARD};
        color: {MUTED};
        border: 1px solid {BORDER};
        border-radius: 999px;
        padding: 0.4rem 0.6rem;
        width: 100%;
        transition: border-color 0.15s ease, color 0.15s ease;
    }}
    div[data-testid="stHorizontalBlock"] .stButton > button:hover {{
        border-color: {ACCENT};
        color: {ACCENT};
    }}

    /* ---- chat / query cards ---- */
    [data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] {{
        display: none;
    }}
    [data-testid="stChatMessage"] {{
        background: transparent;
        padding: 0;
        margin-bottom: 1.1rem;
    }}
    [data-testid="stChatMessage"]:has(+ [data-testid="stChatMessage"]) {{
        margin-bottom: 0.6rem;
    }}
    .qc-question {{
        font-family: 'IBM Plex Sans', sans-serif;
        font-weight: 500;
        font-size: 1.02rem;
        color: {TEXT};
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-left: 3px solid {ACCENT};
        border-radius: 6px;
        padding: 0.65rem 0.9rem;
    }}
    [data-testid="stChatMessageContent"] [data-testid="stVerticalBlock"] [data-testid="stLayoutWrapper"] [data-testid="stVerticalBlock"] {{
        background: {CARD} !important;
        border: 1px solid {BORDER} !important;
        border-radius: 10px !important;
        padding: 1.1rem 1.2rem 0.9rem 1.2rem !important;
    }}
    .qc-eyebrow {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.68rem;
        letter-spacing: 0.14em;
        color: {MUTED};
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }}
    .qc-cached-tag {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.65rem;
        letter-spacing: 0.06em;
        color: #6FBF73;
        background: rgba(111, 191, 115, 0.12);
        border: 1px solid rgba(111, 191, 115, 0.35);
        border-radius: 999px;
        padding: 0.05rem 0.5rem;
        text-transform: none;
    }}
    .qc-fallback-tag {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.65rem;
        letter-spacing: 0.06em;
        color: {ACCENT};
        background: {ACCENT_SOFT};
        border: 1px solid rgba(217, 164, 65, 0.4);
        border-radius: 999px;
        padding: 0.05rem 0.5rem;
        text-transform: none;
    }}
    .qc-answer {{
        font-family: 'IBM Plex Sans', sans-serif;
        font-weight: 500;
        font-size: 1.08rem;
        color: {TEXT};
        margin-bottom: 0.9rem;
    }}
    .qc-empty {{
        font-family: 'IBM Plex Sans', sans-serif;
        color: {MUTED};
        font-size: 0.92rem;
        margin-top: 0.7rem;
    }}
    [data-testid="stChatMessage"] .stCodeBlock, [data-testid="stChatMessage"] pre {{
        border-left: 2px solid {ACCENT} !important;
        border-radius: 4px !important;
        font-size: 0.82rem !important;
    }}
    [data-testid="stMetricValue"] {{
        font-family: 'Space Grotesk', sans-serif !important;
        color: {ACCENT} !important;
        font-size: 2.4rem !important;
    }}
    [data-testid="stMetricLabel"] {{
        font-family: 'IBM Plex Mono', monospace !important;
        color: {MUTED} !important;
        font-size: 0.75rem !important;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }}
    [data-testid="stExpander"] {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 6px;
    }}
    [data-testid="stDataFrame"] {{
        border: 1px solid {BORDER};
        border-radius: 6px;
    }}

    /* ---- chat input ---- */
    [data-testid="stChatInput"] {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 10px;
    }}
    [data-testid="stChatInput"] textarea {{
        font-family: 'IBM Plex Sans', sans-serif !important;
        color: {TEXT} !important;
    }}

    /* ---- auth screen ---- */
    .auth-wrap {{ max-width: 360px; margin: 4rem auto 0 auto; }}

    /* ---- token budget gauge ---- */
    .token-gauge {{
        position: fixed;
        top: 60px;
        right: 28px;
        width: 20px;
        height: 20px;
        z-index: 999;
        cursor: default;
        line-height: 0;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Auth gate
# ---------------------------------------------------------------------------
def require_login() -> bool:
    if st.session_state.get("authenticated"):
        return True

    st.markdown('<div class="auth-wrap">', unsafe_allow_html=True)
    st.markdown('<div class="console-eyebrow">Query Console</div>', unsafe_allow_html=True)
    st.markdown('<div class="console-title">Sign in</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="console-sub">Enter the password to access this workspace.</div>',
        unsafe_allow_html=True,
    )
    with st.form("login_form"):
        pwd = st.text_input("Password", type="password", label_visibility="collapsed", placeholder="Password")
        submitted = st.form_submit_button("Sign in", use_container_width=True)
    if submitted:
        expected = os.environ.get("APP_PASSWORD", "")
        if expected and hmac.compare_digest(pwd, expected):
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    st.markdown("</div>", unsafe_allow_html=True)
    return False


if not require_login():
    st.stop()


# ---------------------------------------------------------------------------
# Query planning
# ---------------------------------------------------------------------------
class QueryPlan(BaseModel):
    sql: str = Field(description="A single-line, valid SELECT query that answers the question.")
    chart_type: Literal["bar", "line", "pie", "scatter", "none"] = Field(
        description=(
            "Best chart for the result. 'bar' to compare categories, 'line' for a trend over an "
            "ordered/time dimension, 'pie' only for <=6 parts of a whole, 'scatter' for the "
            "relationship between two numeric columns, 'none' if the result is a single value or "
            "otherwise not meaningfully chartable."
        )
    )
    x: Optional[str] = Field(default=None, description="Column name for the x-axis / category labels.")
    y: Optional[str] = Field(default=None, description="Column name for the y-axis / values.")
    title: Optional[str] = Field(default=None, description="Short, human-readable chart title.")


PROMPT = ChatPromptTemplate.from_template(
    """You are a {dialect_name} expert helping a business user who cannot write SQL.

Table Schema:
{schema}

Question: {question}

Write a single-line SELECT query that answers the question, and choose the most appropriate
chart type for the result shape. The x and y fields must exactly match column names or aliases
produced by your SQL query. Prefer LIMIT 15 or fewer rows for bar/pie charts unless the question
asks for more.

Rules:
1. Always backtick-quote every column and table identifier that contains a space, e.g. `Line Total`.
2. Only reference columns that exist in the table you are selecting from; join to another table
   if the needed column lives there. Never invent or assume a column name: verify every single
   column you use actually appears under that exact table in the schema above. A column existing
   on one table does NOT mean a similarly-named table has it too.
3. Prefer human-readable name/label columns (e.g. name, title, label) over raw numeric index/ID
   columns when displaying results, joining to the lookup table to get them.
4. Match the table to what the question actually means, not just similar-sounding column names.
   A table named like a plan, budget, target, forecast, or estimate holds intended/projected
   figures, not actual results - never use it to answer a question about real, actual, or
   historical activity (sales, orders, revenue, usage) unless the question explicitly asks about
   the plan/budget/target itself. Prefer the table that records things that actually happened
   (orders, transactions, events) for those questions.
5. A join condition must always compare a column from one table to a matching column from
   another table (e.g. table_a.col = table_b.col) - never hardcode a specific literal value as a
   join condition. If the column you need isn't directly on either table you're joining, look for
   an intermediate table that connects them and join through it step by step, rather than
   guessing a direct connection between two tables that aren't actually related.
6. If the question names a specific year, date, or time period, add a WHERE clause that filters
   to exactly that period - grouping by year/date alone is not enough, you must also filter the
   rows to the period actually asked about.
7. If the question asks for a percentage, share, or proportion, compute it directly in the SQL
   itself (e.g. `SUM(x) * 100.0 / SUM(SUM(x)) OVER ()` in MySQL, or the equivalent subquery divide
   in SQLite) so the query returns the actual percentage column - never return only raw totals and
   leave the percentage arithmetic to be worked out afterward.
8. GROUP BY only the dimension(s) the question actually names. Do not add an extra breakdown -
   by date, month, region, or anything else - that the question didn't ask for, even if a date or
   time column is available in the schema. "By category" means group by category alone.
9. {dialect_rule}

{repair}

{history}"""
)

MYSQL_DIALECT_RULE = (
    "This is MySQL, not SQLite or PostgreSQL. For dates, use MySQL functions only: YEAR(col), "
    "MONTH(col), DATE_FORMAT(col, '%Y-%m'). Never use STRFTIME, strftime, or EXTRACT."
)
SQLITE_DIALECT_RULE = (
    "This is SQLite, not MySQL or PostgreSQL. For dates, use STRFTIME('%Y', col), "
    "STRFTIME('%Y-%m', col), STRFTIME('%m', col). Never use YEAR(), MONTH(), or DATE_FORMAT() "
    "- those are MySQL-only and do not exist in SQLite."
)


class AnswerSummary(BaseModel):
    summary: str = Field(
        description=(
            "One concise, plain-English sentence that directly answers the business question "
            "using the actual result values. Format currency with $ and commas, percentages with "
            "%, and round large numbers sensibly. No SQL jargon, no table or column names."
        )
    )


SUMMARY_PROMPT = ChatPromptTemplate.from_template(
    """Question: {question}

Query result (up to 10 rows shown):
{result}

Write ONE plain-English sentence that directly answers the question using these numbers.
Base it strictly on the values actually shown above - do not say a value is "always",
"consistently", or "the same" unless every single row shown genuinely confirms that. If the
rows show variety or no clear pattern, say so honestly instead of inventing a trend."""
)


FOLLOWUP_SIGNAL_WORDS = (
    "that", "it", "this", "now", "instead", "also", "those", "these", "same",
    "again", "what about", "and for", "just for", "only for", "compared",
    "vs", "versus", "previous", "above", "prior",
)
_FOLLOWUP_PATTERN = re.compile(r"\b(" + "|".join(re.escape(w) for w in FOLLOWUP_SIGNAL_WORDS) + r")\b")


def looks_like_followup(question: str) -> bool:
    # Word-boundary match, not substring: a naive `in` check would treat "it"
    # inside "city" or "quantity" as a follow-up signal, which it obviously isn't.
    return bool(_FOLLOWUP_PATTERN.search(question.lower()))


def build_history_context(history: list, question: str, max_turns: int = 2) -> str:
    """Only attach prior turns when the question actually reads like a
    follow-up. Always attaching history and trusting the model to only use it
    "when relevant" isn't reliable - a weaker model under load can bleed
    structure (like an unrequested month grouping) from an unrelated prior
    question into a fresh, standalone one."""
    if not looks_like_followup(question):
        return ""
    successful = [t for t in history if t["role"] == "assistant" and not t.get("error") and not t.get("empty")]
    recent = successful[-max_turns:]
    if not recent:
        return ""
    lines = ["Recent conversation (use this only to resolve follow-up references like 'that' or 'now by region'):"]
    for t in recent:
        lines.append(f"Q: {t['question']}\nSQL: {t['sql']}")
    return "\n\n".join(lines)


DEMO_QUESTIONS = [
    ("BAR", "Top products", "Top 10 products by total sales"),
    ("LINE", "Sales trend", "Sales trend by month in 2021"),
    ("PIE", "By channel", "Percentage of total sales by channel"),
    ("SCAT", "Pop/income", "Show the relationship between population and median income"),
    ("STAT", "Total revenue", "Total revenue across all orders"),
]


class UnsafeQueryError(Exception):
    pass


def assert_safe_select(sql: str) -> None:
    """Defense in depth: reject anything that isn't a single read-only SELECT,
    even when the DB user's own grants can't be guaranteed (e.g. a client's own
    MySQL server, not our sandboxed demo database)."""
    stripped = sql.strip().rstrip(";")
    if ";" in stripped:
        raise UnsafeQueryError("Only a single statement is allowed.")
    first_word = stripped.split(None, 1)[0].upper() if stripped else ""
    if first_word not in ("SELECT", "WITH"):
        raise UnsafeQueryError("Only SELECT queries are allowed.")
    blocked = ("INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE", "GRANT", "REVOKE", "CREATE", "REPLACE")
    upper = stripped.upper()
    if any(f" {kw} " in f" {upper} " for kw in blocked):
        raise UnsafeQueryError("Only SELECT queries are allowed.")


# ---------------------------------------------------------------------------
# Daily token usage tracking. Groq's free tier is a rolling 24h token budget,
# not a fixed reset time, so "reset" isn't a single true instant - it recovers
# gradually as usage from ~24h ago ages out. We track when today's usage
# started accumulating and estimate a full reset ~24h from there: directionally
# honest and useful for planning, not a guarantee of exactly what Groq reports.
# ---------------------------------------------------------------------------
TOKEN_USAGE_FILE = os.path.join(os.path.dirname(__file__), "token_usage.json")
DAILY_TOKEN_BUDGET = int(os.environ.get("GROQ_DAILY_TOKEN_BUDGET", 100_000))


def _load_usage_state() -> dict:
    try:
        with open(TOKEN_USAGE_FILE, "r") as f:
            data = json.load(f)
        if data.get("date") == date.today().isoformat():
            return {"used_tokens": int(data.get("used_tokens", 0)), "first_used_at": data.get("first_used_at")}
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        pass
    return {"used_tokens": 0, "first_used_at": None}


def _save_usage_state(used_tokens: int, first_used_at) -> None:
    try:
        with open(TOKEN_USAGE_FILE, "w") as f:
            json.dump({"date": date.today().isoformat(), "used_tokens": used_tokens, "first_used_at": first_used_at}, f)
    except OSError:
        pass  # the gauge is a nice-to-have, never worth failing a question over


def _record_token_usage(new_tokens: int) -> None:
    if new_tokens <= 0:
        return
    state = _load_usage_state()
    first_used_at = state["first_used_at"] or datetime.now().isoformat()
    _save_usage_state(state["used_tokens"] + new_tokens, first_used_at)


def _sync_usage_from_error(exc: Exception) -> None:
    """We can only directly see tokens spent through this app's own successful
    calls, which undercounts if this API key is also used elsewhere (as it was,
    heavily, during development). Groq's rate-limit error body includes its own
    authoritative server-side daily count ('Used X') - whenever one comes back,
    sync our local counter up to it so the gauge self-corrects toward the truth
    at exactly the moment accuracy matters most: right as the limit is hit."""
    match = re.search(r"[Uu]sed (\d+)", str(exc))
    if not match:
        return
    reported = int(match.group(1))
    state = _load_usage_state()
    if reported > state["used_tokens"]:
        first_used_at = state["first_used_at"] or datetime.now().isoformat()
        _save_usage_state(reported, first_used_at)


def get_token_status() -> dict:
    state = _load_usage_state()
    used = state["used_tokens"]
    reset_at = None
    if state["first_used_at"]:
        try:
            reset_at = datetime.fromisoformat(state["first_used_at"]) + timedelta(hours=24)
        except ValueError:
            reset_at = None
    return {
        "used": used,
        "budget": DAILY_TOKEN_BUDGET,
        "pct_used": min(100.0, used / DAILY_TOKEN_BUDGET * 100),
        "reset_at": reset_at,
    }


def format_reset_hint(reset_at) -> str:
    if reset_at is None:
        return ""
    now = datetime.now()
    if reset_at <= now:
        return " - resetting now"
    today, tomorrow = now.date(), now.date() + timedelta(days=1)
    if reset_at.date() == today:
        day_label = ""
    elif reset_at.date() == tomorrow:
        day_label = " tomorrow"
    else:
        day_label = reset_at.strftime(" on %b %d")
    return f" - full reset ~{reset_at.strftime('%I:%M %p').lstrip('0')}{day_label}"


# Three independent free-tier pools, tried in order: Groq rate-limits per
# model, and Gemini is a wholly separate provider, so each tier only gets
# reached once the one before it is genuinely exhausted for the day. Ordered
# by quality: the two "top" quality tiers first, cheapest/weakest last.
PRIMARY_MODEL = "llama-3.3-70b-versatile"
SECONDARY_MODEL = "llama-3.1-8b-instant"
TERTIARY_MODEL = "gemini-flash-latest"


@st.cache_resource
def get_llm_primary():
    return ChatGroq(model=PRIMARY_MODEL, api_key=os.environ["GROQ_API_KEY"])


@st.cache_resource
def get_llm_secondary():
    return ChatGroq(model=SECONDARY_MODEL, api_key=os.environ["GROQ_API_KEY"])


@st.cache_resource
def get_llm_tertiary():
    # Gemini's free tier defaults to 6 retries with growing exponential backoff
    # on a rate-limit error (2s, 4s, 8s...) - fine for a standalone script, but
    # a fallback tier that's only reached when things are already going wrong
    # must fail fast, not silently hang the app for a minute-plus before we
    # even find out it's exhausted too.
    return ChatGoogleGenerativeAI(model=TERTIARY_MODEL, api_key=os.environ["GOOGLE_API_KEY"], max_retries=0, timeout=12)


def build_planner(db: SQLDatabase, llm):
    structured_llm = llm.with_structured_output(QueryPlan)
    return RunnablePassthrough.assign(schema=lambda _: db.get_table_info()) | PROMPT | structured_llm


def build_summarizer(llm):
    structured_llm = llm.with_structured_output(AnswerSummary)
    return SUMMARY_PROMPT | structured_llm


def build_tiers(db: SQLDatabase):
    """(model name, planner, summarizer) for each fallback tier, built once
    per datasource and reused for every question against it."""
    return [
        (PRIMARY_MODEL, build_planner(db, get_llm_primary()), build_summarizer(get_llm_primary())),
        (SECONDARY_MODEL, build_planner(db, get_llm_secondary()), build_summarizer(get_llm_secondary())),
        (TERTIARY_MODEL, build_planner(db, get_llm_tertiary()), build_summarizer(get_llm_tertiary())),
    ]


def invoke_planner_with_repair(tiers: list, engine, question: str, history_context: str, dialect_name: str,
                                dialect_rule: str, max_attempts_per_tier: int = 3):
    """Try each fallback tier in order. Repair (feeding the exact DB error back
    for self-correction) only makes sense once a model has actually produced
    SQL that then failed to execute - so that's the only case retried within a
    tier. If the model call itself fails for any reason (rate limit, a
    malformed tool call, a timeout, anything), retrying the identical input on
    the identical tier is unlikely to go differently; move to the next tier
    immediately instead of burning attempts on a tier that just isn't working."""
    last_exc: "Exception | None" = None
    for tier_name, planner, _ in tiers:
        repair_note = ""
        for _ in range(max_attempts_per_tier):
            try:
                usage_handler = UsageMetadataCallbackHandler()
                plan = planner.invoke({
                    "question": question,
                    "history": history_context,
                    "repair": repair_note,
                    "dialect_name": dialect_name,
                    "dialect_rule": dialect_rule,
                }, config={"callbacks": [usage_handler]})
                for usage in usage_handler.usage_metadata.values():
                    _record_token_usage(usage.get("total_tokens", 0))
            except Exception as exc:
                _sync_usage_from_error(exc)
                last_exc = exc
                break  # this tier isn't working right now, try the next one
            assert_safe_select(plan.sql)  # not a syntax slip, don't retry a safety violation
            try:
                df = pd.read_sql(text(plan.sql), engine)
                return plan, df, tier_name
            except Exception as exc:
                last_exc = exc
                repair_note = (
                    "Your previous attempt produced SQL that failed to execute against this exact "
                    f"database. Fix it.\nPrevious SQL: {plan.sql}\nDatabase error: {exc}\n"
                    "Double-check every column name actually exists on the table you're selecting it "
                    "from before using it."
                )
    raise last_exc


def invoke_summarizer_with_fallback(tiers: list, question: str, result_preview: str) -> "str | None":
    """Try every tier in order regardless of *why* a tier failed - a tool-calling
    format error is just as good a reason to try the next model as a rate limit
    is. The plain-English sentence is a nice-to-have on top of the real answer
    (the SQL, chart, and data), so if every tier fails, degrade quietly to no
    summary rather than failing the whole turn over a decoration."""
    for tier_name, _, summarizer in tiers:
        try:
            usage_handler = UsageMetadataCallbackHandler()
            summary = summarizer.invoke(
                {"question": question, "result": result_preview}, config={"callbacks": [usage_handler]}
            )
            for usage in usage_handler.usage_metadata.values():
                _record_token_usage(usage.get("total_tokens", 0))
            return summary.summary
        except Exception as exc:
            _sync_usage_from_error(exc)
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def answer_question(conn_str: str, question: str, history_context: str, dialect_name: str, dialect_rule: str,
                     _engine, _tiers) -> dict:
    """The full answer pipeline (plan -> execute -> summarize), cached by the
    question itself (plus conn_str/history/dialect so it never crosses datasets
    or stale conversation context). Repeating a question - clicking the same
    demo chip twice, someone re-asking what a teammate already asked - costs
    zero LLM tokens on the cache hit instead of two fresh calls."""
    plan, df, model_used = invoke_planner_with_repair(_tiers, _engine, question, history_context, dialect_name, dialect_rule)
    is_empty = df.empty or (df.shape == (1, 1) and pd.isna(df.iloc[0, 0]))
    result = {
        "sql": plan.sql,
        "plan": plan.model_dump(),
        "df": df.to_dict(orient="records"),
        "empty": is_empty,
        "model": model_used,
    }
    if not is_empty:
        result_preview = df.head(10).to_string(index=False)
        summary = invoke_summarizer_with_fallback(_tiers, question, result_preview)
        if summary is not None:
            result["summary"] = summary
    return result


@st.cache_data(ttl=600)
def get_dataset_stats(conn_str: str):
    engine = create_engine(conn_str)
    tables = inspect(engine).get_table_names()
    total = 0
    with engine.connect() as conn:
        for t in tables:
            try:
                total += conn.execute(text(f"SELECT COUNT(*) FROM `{t}`")).scalar() or 0
            except Exception:
                pass
    engine.dispose()
    return len(tables), total


def build_figure(df: pd.DataFrame, plan: QueryPlan):
    """Build a Plotly figure from the query plan, falling back to sensible defaults
    if the model's suggested columns/type don't fit the actual result shape."""
    if plan.chart_type == "none" or df.empty or len(df.columns) < 2:
        return None

    x = plan.x if plan.x in df.columns else df.columns[0]
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != x]
    y = plan.y if plan.y in df.columns and plan.y != x else (numeric_cols[0] if numeric_cols else None)
    if y is None:
        return None

    chart_type = plan.chart_type
    if chart_type == "pie" and df[x].nunique() > 8:
        chart_type = "bar"  # too many slices to read as a pie

    try:
        if chart_type == "bar":
            fig = px.bar(df, x=x, y=y)
            fig.update_traces(marker_color=ACCENT, marker_line_width=0)
        elif chart_type == "line":
            fig = px.line(df, x=x, y=y, markers=True)
            fig.update_traces(line_color=ACCENT, marker=dict(color=ACCENT, size=6))
        elif chart_type == "pie":
            fig = px.pie(df, names=x, values=y, hole=0.45)
            fig.update_traces(marker=dict(line=dict(color=CARD, width=2)))
        elif chart_type == "scatter":
            fig = px.scatter(df, x=x, y=y)
            fig.update_traces(marker=dict(color=ACCENT, size=8, opacity=0.75))
        else:
            return None
        fig.update_layout(height=360, margin=dict(t=16, l=10, r=10, b=10))
        return fig
    except Exception:
        return None


def render_turn(turn: dict):
    with st.chat_message(turn["role"]):
        if turn["role"] == "user":
            st.markdown(f'<div class="qc-question">{turn["text"]}</div>', unsafe_allow_html=True)
            return
        if turn.get("error"):
            st.error(turn["error"])
            return

        with st.container(border=True):
            eyebrow = "Query"
            if turn.get("cached"):
                eyebrow += '  <span class="qc-cached-tag">Cached</span>'
            if turn.get("model") and turn["model"] != PRIMARY_MODEL:
                eyebrow += f'  <span class="qc-fallback-tag">via {turn["model"]}</span>'

            if turn.get("empty"):
                st.markdown(f'<div class="qc-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
                st.code(turn["sql"], language="sql", wrap_lines=True)
                st.markdown(
                    '<div class="qc-empty">No matching data for that question. '
                    "Try a different date range, spelling, or filter.</div>",
                    unsafe_allow_html=True,
                )
                return

            if turn.get("summary"):
                st.markdown(f'<div class="qc-answer">{turn["summary"]}</div>', unsafe_allow_html=True)

            st.markdown(f'<div class="qc-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
            st.code(turn["sql"], language="sql", wrap_lines=True)

            df = pd.DataFrame(turn["df"])
            key_prefix = turn.get("key", "turn")
            fig = None
            if df.shape == (1, 1):
                value = df.iloc[0, 0]
                st.metric(label=turn["question"], value=f"{value:,.2f}" if isinstance(value, (int, float)) else str(value))
            else:
                fig = build_figure(df, QueryPlan(**turn["plan"]))
                if fig is not None:
                    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})
                with st.expander(f"View raw data ({len(df)} rows)"):
                    st.dataframe(df, use_container_width=True)

            png_bytes = None
            if fig is not None:
                try:
                    png_bytes = fig.to_image(format="png", scale=2)
                except Exception:
                    png_bytes = None

            dl_cols = st.columns(2)
            with dl_cols[0]:
                st.download_button(
                    "Download CSV",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name="query_result.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key=f"csv_{key_prefix}",
                )
            with dl_cols[1]:
                st.download_button(
                    "Download chart PNG",
                    data=png_bytes or b"",
                    file_name="chart.png",
                    mime="image/png",
                    use_container_width=True,
                    disabled=png_bytes is None,
                    key=f"png_{key_prefix}",
                )


# ---------------------------------------------------------------------------
# Data sources: the built-in demo dataset, a client's own MySQL server, or
# CSVs uploaded straight into a private, read-only, per-session SQLite file.
# ---------------------------------------------------------------------------
DEMO_DATA_DIR = os.path.join(os.path.dirname(__file__), "Data_CSV")


@st.cache_resource
def build_demo_sqlite() -> str:
    """Build the demo database from the bundled CSVs into a local SQLite file,
    once per app process. This makes the demo dataset fully self-contained -
    no external MySQL server required - so it works identically whether run
    locally or deployed somewhere that can't reach a localhost database."""
    tmp_dir = tempfile.mkdtemp(prefix="t2sql_demo_")
    db_path = os.path.join(tmp_dir, "demo.db")
    engine = create_engine(f"sqlite:///{db_path}")
    for filename in sorted(os.listdir(DEMO_DATA_DIR)):
        if not filename.lower().endswith(".csv"):
            continue
        table_name = os.path.splitext(filename)[0].lower().replace(" ", "_").replace("-", "_")
        df = pd.read_csv(os.path.join(DEMO_DATA_DIR, filename))
        df.to_sql(table_name, engine, if_exists="replace", index=False)
    engine.dispose()
    return f"sqlite:///file:{db_path}?mode=ro&uri=true"


def demo_datasource() -> dict:
    return {
        "kind": "demo",
        "label": "Demo dataset (text_to_sql)",
        "conn_str": build_demo_sqlite(),
        "dialect_name": "SQLite",
        "dialect_rule": SQLITE_DIALECT_RULE,
    }


def _sqlite_type(dtype) -> str:
    if pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
        return "INTEGER"
    if pd.api.types.is_float_dtype(dtype):
        return "REAL"
    return "TEXT"


def _find_primary_key(table_name: str, df: pd.DataFrame) -> "str | None":
    """A column counts as this table's likely key if its values are unique and
    its name looks like an identifier - not just any incidentally-unique column."""
    singular = table_name[:-1] if table_name.endswith("s") else table_name
    id_like = [c for c in df.columns if c.lower() in ("id", f"{table_name}_id", f"{singular}_id") or c.lower().endswith("_id")]
    for col in id_like:
        if df[col].is_unique and df[col].notna().all():
            return col
    return None


def detect_foreign_keys(tables: dict) -> list:
    """Heuristic relationship detection for CSVs, which carry no formal key
    metadata at all: a column in one table is treated as a foreign key to
    another table's detected primary key when the column names match and the
    child's values are (almost entirely) a subset of the parent's values.
    Purely local pandas comparison - no LLM call, so it's free and instant."""
    primary_keys = {name: _find_primary_key(name, df) for name, df in tables.items()}
    relationships = []
    for parent_name, parent_pk in primary_keys.items():
        if parent_pk is None:
            continue
        parent_values = set(tables[parent_name][parent_pk].dropna().unique())
        for child_name, child_df in tables.items():
            if child_name == parent_name or parent_pk not in child_df.columns:
                continue
            child_values = set(child_df[parent_pk].dropna().unique())
            if not child_values:
                continue
            overlap = len(child_values & parent_values) / len(child_values)
            if overlap >= 0.95:
                relationships.append((child_name, parent_pk, parent_name, parent_pk))
    return relationships


def load_csvs_to_sqlite(uploaded_files, detect_relationships: bool = True) -> dict:
    tmp_dir = tempfile.mkdtemp(prefix="t2sql_")
    db_path = os.path.join(tmp_dir, "data.db")
    write_engine = create_engine(f"sqlite:///{db_path}")

    tables = {}
    for f in uploaded_files:
        table_name = re.sub(r"\W+", "_", os.path.splitext(f.name)[0]).strip("_").lower() or "table"
        tables[table_name] = pd.read_csv(f)

    relationships = detect_foreign_keys(tables) if detect_relationships else []
    fks_by_child = {}
    for child_table, child_col, parent_table, parent_col in relationships:
        fks_by_child.setdefault(child_table, []).append((child_col, parent_table, parent_col))
    primary_keys = {name: _find_primary_key(name, df) for name, df in tables.items()} if detect_relationships else {}

    with write_engine.begin() as conn:
        for table_name, df in tables.items():
            col_defs = [f'"{col}" {_sqlite_type(df[col].dtype)}' for col in df.columns]
            pk = primary_keys.get(table_name)
            if pk:
                col_defs = [f'"{c}" {t}' + (" PRIMARY KEY" if c == pk else "") for c, t in zip(df.columns, [_sqlite_type(df[c].dtype) for c in df.columns])]
            for child_col, parent_table, parent_col in fks_by_child.get(table_name, []):
                col_defs.append(f'FOREIGN KEY ("{child_col}") REFERENCES "{parent_table}" ("{parent_col}")')
            conn.execute(text(f'CREATE TABLE "{table_name}" ({", ".join(col_defs)})'))
        write_engine.dispose()

    write_engine = create_engine(f"sqlite:///{db_path}")
    for table_name, df in tables.items():
        df.to_sql(table_name, write_engine, if_exists="append", index=False)
    write_engine.dispose()

    # Reopen read-only so the app can never write back to this file, even by mistake.
    ro_conn_str = f"sqlite:///file:{db_path}?mode=ro&uri=true"
    return {
        "kind": "csv",
        "label": f"Uploaded CSVs ({', '.join(tables.keys())})",
        "conn_str": ro_conn_str,
        "dialect_name": "SQLite",
        "dialect_rule": SQLITE_DIALECT_RULE,
        "relationships": relationships,
    }


def switch_datasource(new_datasource: dict):
    st.session_state.datasource = new_datasource
    st.session_state.history = []
    st.session_state.pending_question = None
    st.session_state.pop("_resources_key", None)
    st.session_state.pop("last_detected_relationships", None)


if "datasource" not in st.session_state:
    st.session_state.datasource = demo_datasource()


def get_session_resources(datasource: dict):
    cache_key = datasource["conn_str"]
    if st.session_state.get("_resources_key") != cache_key:
        engine = create_engine(datasource["conn_str"])
        db = SQLDatabase(engine, sample_rows_in_table_info=2)
        st.session_state._resources = {
            "engine": engine,
            "db": db,
            "tiers": build_tiers(db),
        }
        st.session_state._resources_key = cache_key
    return st.session_state._resources


with st.expander(f"Data source: {st.session_state.datasource['label']}", expanded=False):
    tab_demo, tab_mysql, tab_csv = st.tabs(["Demo dataset", "Connect your MySQL", "Upload CSV files"])

    with tab_demo:
        st.caption("The sample regional sales dataset this app ships with.")
        if st.button("Use demo dataset", use_container_width=True):
            switch_datasource(demo_datasource())
            st.rerun()

    with tab_mysql:
        st.caption(
            "Connect to your own MySQL database. For safety, use read-only credentials if you "
            "can — only SELECT statements are ever attempted regardless, but a read-only "
            "database user is a stronger guarantee than app logic alone."
        )
        with st.form("mysql_form"):
            c1, c2 = st.columns(2)
            with c1:
                m_host = st.text_input("Host", value="127.0.0.1")
                m_user = st.text_input("Username")
                m_db = st.text_input("Database")
            with c2:
                m_port = st.text_input("Port", value="3306")
                m_pass = st.text_input("Password", type="password")
            connect_clicked = st.form_submit_button("Connect", use_container_width=True)
        if connect_clicked:
            conn_str = f"mysql+pymysql://{m_user}:{quote_plus(m_pass)}@{m_host}:{m_port}/{m_db}"
            try:
                test_engine = create_engine(conn_str)
                with test_engine.connect():
                    pass
                test_engine.dispose()
                switch_datasource({
                    "kind": "mysql",
                    "label": f"{m_db} on {m_host}",
                    "conn_str": conn_str,
                    "dialect_name": "MySQL",
                    "dialect_rule": MYSQL_DIALECT_RULE,
                })
                st.rerun()
            except Exception as exc:
                st.error(f"Could not connect: {exc}")

    with tab_csv:
        st.caption("Upload one or more CSV files. Each becomes a table you can ask questions about.")
        uploaded = st.file_uploader("CSV files", type="csv", accept_multiple_files=True, label_visibility="collapsed")
        detect_relationships = st.checkbox(
            "Detect relationships between files",
            value=True,
            help=(
                "CSVs carry no formal key metadata, unlike a real database. When this is on, matching "
                "column names and overlapping values are used to guess which columns link tables "
                "together (e.g. orders.customer_id -> customers.customer_id), which helps the model "
                "write correct joins. Turn it off to load files as-is with no relationship guessing."
            ),
        )
        if st.button("Load files", use_container_width=True, disabled=not uploaded):
            try:
                new_datasource = load_csvs_to_sqlite(uploaded, detect_relationships)
                switch_datasource(new_datasource)
                if new_datasource.get("relationships"):
                    st.session_state.last_detected_relationships = new_datasource["relationships"]
                st.rerun()
            except Exception as exc:
                st.error(f"Could not load files: {exc}")

        if st.session_state.get("last_detected_relationships"):
            with st.expander(f"Detected {len(st.session_state.last_detected_relationships)} relationship(s)", expanded=False):
                for child_table, child_col, parent_table, parent_col in st.session_state.last_detected_relationships:
                    st.markdown(
                        f'<div style="font-family: \'IBM Plex Mono\', monospace; font-size: 0.8rem; color: {MUTED};">'
                        f'{child_table}.{child_col} &rarr; {parent_table}.{parent_col}</div>',
                        unsafe_allow_html=True,
                    )

    st.markdown('<div style="height: 0.5rem"></div>', unsafe_allow_html=True)
    if st.button("Log out", key="logout_btn"):
        # Clear everything, including any custom DB credentials held in this
        # session, rather than just hiding the UI behind the login screen.
        st.session_state.clear()
        st.rerun()


try:
    resources = get_session_resources(st.session_state.datasource)
    engine = resources["engine"]
    tiers = resources["tiers"]
    n_tables, n_rows = get_dataset_stats(st.session_state.datasource["conn_str"])
except Exception as exc:
    st.error(f"Could not connect / initialize: {exc}")
    st.stop()

token_status = get_token_status()
gauge_color = "#6FBF73" if token_status["pct_used"] < 60 else ("#D9A441" if token_status["pct_used"] < 85 else "#D9534F")
gauge_tooltip = (
    f"{token_status['used']:,} / {token_status['budget']:,} tokens used today (est.)"
    f"{format_reset_hint(token_status['reset_at'])}"
)
_R = 8
_CIRCUMFERENCE = 2 * 3.14159265 * _R
_OFFSET = _CIRCUMFERENCE * (1 - token_status["pct_used"] / 100)
st.markdown(
    f"""
    <div class="token-gauge" title="{gauge_tooltip}">
        <svg width="20" height="20" viewBox="0 0 20 20">
            <circle cx="10" cy="10" r="{_R}" fill="none" stroke="{BORDER}" stroke-width="2.5" />
            <circle cx="10" cy="10" r="{_R}" fill="none" stroke="{gauge_color}" stroke-width="2.5"
                    stroke-linecap="round" stroke-dasharray="{_CIRCUMFERENCE:.2f}"
                    stroke-dashoffset="{_OFFSET:.2f}" transform="rotate(-90 10 10)" />
        </svg>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="console-eyebrow">Query Console</div>', unsafe_allow_html=True)
st.markdown('<div class="console-title">Ask your data anything.</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="console-sub">Every answer shows its work: the SQL that produced it, plus the right chart to read it.</div>',
    unsafe_allow_html=True,
)
st.markdown(
    f'<span class="status-pill"><span class="status-dot"></span>'
    f'Connected to {st.session_state.datasource["label"]}, {n_tables} tables, {n_rows:,} rows</span>',
    unsafe_allow_html=True,
)
st.markdown('<div class="console-rule"></div>', unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

if st.session_state.datasource["kind"] == "demo":
    st.markdown('<div class="chip-eyebrow">Try asking</div>', unsafe_allow_html=True)
    chip_cols = st.columns(len(DEMO_QUESTIONS))
    for col, (tag, label, full_question) in zip(chip_cols, DEMO_QUESTIONS):
        with col:
            if st.button(f"{tag}  {label}", key=f"demo_{full_question}", use_container_width=True):
                st.session_state.pending_question = full_question
    st.markdown('<div style="height: 1rem"></div>', unsafe_allow_html=True)

for turn in st.session_state.history:
    render_turn(turn)

question = st.chat_input("Ask a business question about your data...")
if not question and st.session_state.pending_question:
    question = st.session_state.pending_question
    st.session_state.pending_question = None

if question:
    user_turn = {"role": "user", "text": question}
    st.session_state.history.append(user_turn)
    render_turn(user_turn)

    with st.spinner("Thinking..."):
        try:
            history_context = build_history_context(st.session_state.history, question)
            t0 = time.time()
            result = answer_question(
                st.session_state.datasource["conn_str"], question, history_context,
                st.session_state.datasource["dialect_name"], st.session_state.datasource["dialect_rule"],
                engine, tiers,
            )
            served_from_cache = (time.time() - t0) < 0.05  # a real LLM round trip never lands this fast

            assistant_turn = {
                "role": "assistant",
                "question": question,
                "sql": result["sql"],
                "plan": result["plan"],
                "df": result["df"],
                "empty": result["empty"],
                "cached": served_from_cache,
                "model": result.get("model"),
                "key": len(st.session_state.history),
            }
            if "summary" in result:
                assistant_turn["summary"] = result["summary"]
        except Exception as exc:
            _sync_usage_from_error(exc)
            assistant_turn = {"role": "assistant", "error": f"Failed to answer: {exc}"}

    st.session_state.history.append(assistant_turn)
    # Full rerun rather than an in-place render: the token gauge is drawn near
    # the top of the script, before this block runs, so it needs a fresh pass
    # to reflect the usage this question just recorded (or synced from Groq).
    st.rerun()
