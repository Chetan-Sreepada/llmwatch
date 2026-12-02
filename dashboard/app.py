import hmac
import os
from datetime import datetime

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st

DEFAULT_API_URL = os.getenv("LLMWATCH_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="LLMWATCH Dashboard", page_icon="📊", layout="wide")

# ---------- Optional password gate (set DASHBOARD_PASSWORD to turn it on) ----------

DASHBOARD_PASSWORD = os.getenv("DASHBOARD_PASSWORD")
if DASHBOARD_PASSWORD and not st.session_state.get("authenticated"):
    st.title("LLMWATCH")
    entered = st.text_input("Password", type="password")
    if entered:
        if hmac.compare_digest(entered.encode(), DASHBOARD_PASSWORD.encode()):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Wrong password.")
    st.stop()


# ---------- API helpers ----------


@st.cache_data(ttl=5, show_spinner=False)
def api_get(base_url: str, path: str, params: dict | None = None):
    response = httpx.get(f"{base_url}{path}", params=params, timeout=15)
    response.raise_for_status()
    return response.json()


def api_post(base_url: str, path: str, body: dict | None = None, timeout: float = 60):
    """Returns (data, error_message). Exactly one of them is None."""
    try:
        response = httpx.post(f"{base_url}{path}", json=body, timeout=timeout)
    except httpx.HTTPError as e:
        return None, f"Could not reach the API: {e}"
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        return None, f"HTTP {response.status_code}: {detail}"
    return response.json(), None


# ---------- Small helpers ----------


def to_local_time(series: pd.Series) -> pd.Series:
    """The API stores UTC. Show times in this computer's timezone."""
    local_tz = datetime.now().astimezone().tzinfo
    return pd.to_datetime(series, utc=True).dt.tz_convert(local_tz).dt.tz_localize(None)


def fmt_ms(value) -> str:
    return "n/a" if value is None else f"{value:,.0f} ms"


def fmt_cost(value) -> str:
    return "n/a" if value is None else f"${value:.6f}"


def clean(value):
    return "" if pd.isna(value) else value


def metric_row(cards: list[tuple]):
    columns = st.columns(len(cards))
    for column, card in zip(columns, cards):
        label, value = card[0], card[1]
        help_text = card[2] if len(card) > 2 else None
        with column:
            with st.container(border=True):
                st.metric(label, value, help=help_text)


def show_scores(results: list[dict]):
    columns = st.columns(len(results))
    for column, r in zip(columns, results):
        column.metric(r["metric"], "error" if r["score"] is None else f"{r['score']:.2f}")
    table = pd.DataFrame(results)[["metric", "score", "passed", "reason", "error_message"]]
    st.dataframe(table, width="stretch", hide_index=True)


# ---------- Sidebar ----------

with st.sidebar:
    st.title("LLMWATCH")
    if os.getenv("LLMWATCH_LOCK_API_URL"):
        # Deployed: visitors must not be able to point the dashboard at other servers
        api_url = DEFAULT_API_URL.rstrip("/")
    else:
        api_url = st.text_input("API URL", DEFAULT_API_URL).rstrip("/")
    if st.button("Refresh data", width="stretch"):
        st.cache_data.clear()
    st.caption("Data is cached for 5 seconds.")

# ---------- Load data ----------

try:
    stats = api_get(api_url, "/stats")
    request_rows = api_get(api_url, "/requests", {"limit": 200})
    eval_rows = api_get(api_url, "/evaluations", {"limit": 200})
except httpx.HTTPError:
    st.error(
        f"Cannot reach the API at {api_url}. "
        "Start it in another terminal: python -m uvicorn backend.main:app --reload"
    )
    st.stop()

df = pd.DataFrame(request_rows)
if not df.empty:
    df["created_at"] = to_local_time(df["created_at"])
    df = df.sort_values("created_at").reset_index(drop=True)
    df["n"] = df.index + 1  # request number, oldest = 1

st.title("LLMWATCH Dashboard")
tab_overview, tab_requests, tab_quality, tab_playground = st.tabs(
    ["Overview", "Requests", "Quality", "Playground"]
)

# ---------- Overview ----------

with tab_overview:
    metric_row(
        [
            ("Total requests", f"{stats['total_requests']:,}"),
            ("Error rate", f"{stats['error_rate_percent']}%"),
            ("Avg latency", fmt_ms(stats["avg_latency_ms"]), "Successful requests only"),
            ("P95 latency", fmt_ms(stats["p95_latency_ms"]), "95% of requests were faster than this"),
        ]
    )
    metric_row(
        [
            ("Total tokens", f"{stats['total_tokens']:,}"),
            ("Estimated cost", fmt_cost(stats["estimated_cost_usd"]), "Estimate from Groq's published per-token prices"),
            ("Truncated answers", stats["truncated_responses"], "Cut off because max_tokens was too low"),
            ("Failed requests", stats["failed_requests"]),
        ]
    )

    if df.empty:
        st.info("No requests yet. Use the Playground tab or POST /chat to create some.")
    else:
        st.caption("The numbers above cover all requests. The charts show the latest 200.")
        ok = df[df["status"] == "success"]
        left, right = st.columns(2)

        with left:
            st.subheader("Latency over time")
            if ok.empty:
                st.caption("No successful requests yet.")
            else:
                fig = px.line(
                    ok, x="created_at", y="latency_ms", markers=True,
                    labels={"created_at": "Time", "latency_ms": "Latency (ms)"},
                )
                if stats["p95_latency_ms"] is not None:
                    fig.add_hline(y=stats["p95_latency_ms"], line_dash="dash", annotation_text="P95")
                st.plotly_chart(fig, width="stretch")

        with right:
            st.subheader("Requests by status")
            counts = df["status"].value_counts().rename_axis("status").reset_index(name="count")
            fig = px.bar(
                counts, x="status", y="count", color="status",
                color_discrete_map={"success": "#2e9e5b", "error": "#d64545"},
            )
            st.plotly_chart(fig, width="stretch")

        left, right = st.columns(2)

        with left:
            st.subheader("Tokens per request")
            if ok.empty:
                st.caption("No successful requests yet.")
            else:
                fig = px.bar(
                    ok, x="n", y=["prompt_tokens", "completion_tokens"],
                    labels={"n": "Request #", "value": "Tokens", "variable": ""},
                )
                st.plotly_chart(fig, width="stretch")

        with right:
            st.subheader("Finish reasons")
            if ok.empty:
                st.caption("No successful requests yet.")
            else:
                reasons = ok["finish_reason"].fillna("unknown").value_counts()
                reasons = reasons.rename_axis("finish_reason").reset_index(name="count")
                fig = px.bar(
                    reasons, x="finish_reason", y="count", color="finish_reason",
                    color_discrete_map={"stop": "#2e9e5b", "length": "#e08a1e"},
                )
                st.plotly_chart(fig, width="stretch")
                st.caption("stop = finished normally. length = cut off by max_tokens.")

# ---------- Requests ----------

with tab_requests:
    if df.empty:
        st.info("No requests yet.")
    else:
        f1, f2 = st.columns([1, 3])
        status_filter = f1.selectbox("Status", ["all", "success", "error"], key="req_status")
        search = f2.text_input("Search in prompt", key="req_search")

        view = df.sort_values("created_at", ascending=False)
        if status_filter != "all":
            view = view[view["status"] == status_filter]
        if search:
            view = view[view["prompt"].str.contains(search, case=False, na=False, regex=False)]

        table = view[
            ["created_at", "status", "model", "prompt", "finish_reason",
             "latency_ms", "total_tokens", "estimated_cost_usd"]
        ].copy()
        table["prompt"] = table["prompt"].str.slice(0, 80)
        st.dataframe(
            table,
            width="stretch",
            hide_index=True,
            column_config={
                "latency_ms": st.column_config.NumberColumn("latency (ms)", format="%.0f"),
                "estimated_cost_usd": st.column_config.NumberColumn("cost (USD)", format="%.6f"),
            },
        )
        st.caption(f"{len(view)} requests shown")

        if not view.empty:
            labels = {
                row.request_id: f"{row.created_at:%H:%M:%S}  [{row.status}]  {str(row.prompt)[:60]}"
                for row in view.itertuples()
            }
            selected = st.selectbox(
                "Open a request", list(labels), format_func=lambda rid: labels[rid], key="req_open"
            )
            row = view[view["request_id"] == selected].iloc[0]

            st.text_area("Prompt", clean(row["prompt"]), height=100, disabled=True, key="detail_prompt")
            if row["status"] == "success":
                st.text_area("Response", clean(row["response"]), height=200, disabled=True, key="detail_response")
                if row["finish_reason"] == "length":
                    st.warning("This answer was cut off because it reached max_tokens.")
            else:
                st.error(clean(row["error_message"]))
            st.caption("Langfuse trace ID (search for it in the Langfuse Tracing page):")
            st.code(clean(row["trace_id"]) or "none", language=None)

# ---------- Quality ----------

with tab_quality:
    edf = pd.DataFrame(eval_rows)
    if edf.empty:
        st.info("No evaluations yet. Use the Playground tab, or call POST /evaluate/{request_id}.")
    else:
        edf["created_at"] = to_local_time(edf["created_at"])
        if df.empty:
            edf["prompt"] = None
        else:
            edf = edf.merge(df[["request_id", "prompt"]], on="request_id", how="left")

        scored = edf[edf["score"].notna()].copy()
        failed_runs = edf[edf["error_message"].notna()]
        if len(failed_runs):
            st.warning(f"{len(failed_runs)} metric runs failed with a judge error. See the table below.")

        if scored.empty:
            st.info("No successful scores yet.")
        else:
            scored["passed"] = scored["passed"].astype(float)
            summary = (
                scored.groupby("metric")
                .agg(avg_score=("score", "mean"), pass_rate=("passed", "mean"), runs=("score", "size"))
                .reset_index()
            )
            metric_row(
                [
                    (r.metric, f"{r.avg_score:.2f}", f"Pass rate {r.pass_rate * 100:.0f}% over {r.runs} runs")
                    for r in summary.itertuples()
                ]
            )

            left, right = st.columns(2)
            with left:
                st.subheader("Average score by metric")
                fig = px.bar(summary, x="metric", y="avg_score", color="metric", range_y=[0, 1])
                st.plotly_chart(fig, width="stretch")
            with right:
                st.subheader("Scores over time")
                fig = px.scatter(
                    scored, x="created_at", y="score", color="metric", range_y=[-0.05, 1.05],
                    hover_data=["request_id"],
                )
                fig.add_hline(y=0.5, line_dash="dash", annotation_text="pass threshold")
                st.plotly_chart(fig, width="stretch")

        st.subheader("Failed or low-scoring evaluations")
        problems = edf[(edf["passed"] == False) | edf["error_message"].notna()]  # noqa: E712
        if problems.empty:
            st.success("Every evaluation passed.")
        else:
            st.dataframe(
                problems[["created_at", "metric", "score", "reason", "error_message", "prompt"]],
                width="stretch",
                hide_index=True,
            )

        with st.expander("All evaluations"):
            st.dataframe(
                edf[["created_at", "metric", "score", "passed", "reason", "request_id"]],
                width="stretch",
                hide_index=True,
            )

# ---------- Playground ----------

with tab_playground:
    st.subheader("Chat")
    prompt = st.text_area("Prompt", "Explain what an API is in two sentences.", height=90, key="pg_prompt")
    max_tokens = st.number_input(
        "max_tokens (try 50 to force a cut-off answer)", min_value=1, max_value=4096, value=1024, step=50,
        key="pg_max_tokens",
    )

    if st.button("Send", key="pg_send"):
        with st.spinner("Calling Groq..."):
            data, error = api_post(api_url, "/chat", {"prompt": prompt, "max_tokens": int(max_tokens)}, timeout=60)
        st.session_state["chat_eval"] = None
        st.session_state["chat_result"] = data
        if error:
            st.error(error)
        else:
            st.cache_data.clear()

    chat = st.session_state.get("chat_result")
    if chat:
        st.markdown(chat["answer"] or "_The answer is empty._")
        st.caption(
            f"{fmt_ms(chat['latency_ms'])}  |  {chat['total_tokens']} tokens  |  "
            f"{fmt_cost(chat['estimated_cost_usd'])}  |  finish: {chat['finish_reason']}"
        )
        if chat["finish_reason"] == "length":
            st.warning("The answer was cut off by max_tokens.")
        if chat["answer"].strip():
            if st.button("Evaluate this answer", key="pg_eval_chat"):
                with st.spinner("Scoring with DeepEval. This can take up to a minute..."):
                    data, error = api_post(api_url, f"/evaluate/{chat['request_id']}", timeout=180)
                if error:
                    st.error(error)
                else:
                    st.session_state["chat_eval"] = data
                    st.cache_data.clear()
            if st.session_state.get("chat_eval"):
                show_scores(st.session_state["chat_eval"]["results"])

    st.divider()
    st.subheader("RAG (asks about a fictional store: refunds, shipping, warranty, earbuds...)")
    question = st.text_input(
        "Question", "How long do I have to return a product and how do I get my money back?", key="pg_question"
    )
    top_k = st.slider("Chunks to retrieve (top_k)", 1, 5, 3, key="pg_top_k")

    if st.button("Ask", key="pg_ask"):
        with st.spinner("Retrieving and answering..."):
            data, error = api_post(api_url, "/rag/ask", {"question": question, "top_k": top_k}, timeout=60)
        st.session_state["rag_eval"] = None
        st.session_state["rag_result"] = data
        if error:
            st.error(error)
        else:
            st.cache_data.clear()

    rag = st.session_state.get("rag_result")
    if rag:
        st.markdown(rag["answer"] or "_The answer is empty._")
        st.caption(
            f"{fmt_ms(rag['latency_ms'])}  |  {rag['total_tokens']} tokens  |  "
            f"{fmt_cost(rag['estimated_cost_usd'])}  |  finish: {rag['finish_reason']}"
        )
        with st.expander(f"Retrieved chunks ({len(rag['sources'])})"):
            if not rag["sources"]:
                st.write("No documents matched this question.")
            for source in rag["sources"]:
                st.markdown(f"**{source['title']}**  (match score {source['score']})")
                st.write(source["text"])

        if rag["sources"] and rag["answer"].strip():
            if st.button("Evaluate (RAG triad)", key="pg_eval_rag"):
                with st.spinner("Scoring faithfulness and relevancy. This can take up to 90 seconds..."):
                    data, error = api_post(api_url, f"/rag/evaluate/{rag['request_id']}", timeout=300)
                if error:
                    st.error(error)
                else:
                    st.session_state["rag_eval"] = data
                    st.cache_data.clear()
            if st.session_state.get("rag_eval"):
                show_scores(st.session_state["rag_eval"]["results"])