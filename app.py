import hashlib
import tempfile
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from analytics import (
    by_bank,
    category_breakdown,
    category_by_month,
    category_trend,
    expense_breakdown,
    format_inr,
    income_breakdown,
    investments_by_category,
    load_transactions,
    monthly_breakdown,
    summary,
    yearly_breakdown,
)
from db import (
    delete_statement,
    find_overlapping_statements,
    init_db,
    list_statements,
    save_statement,
    statement_exists,
)
from llm_extractor import extract_transactions_chunked
from pdf_parser import extract_sanitized_pages

load_dotenv()
init_db()

st.set_page_config(page_title="Personal Finance", page_icon="₹", layout="wide")

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem !important; }
      h2, h3 { letter-spacing: -0.01em; }
      .stTabs [data-baseweb="tab-list"] { gap: 6px; }
      .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 0.5rem 1rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.html(
    """
    <div style="background:linear-gradient(135deg,#4f46e5 0%,#7c3aed 55%,#ec4899 100%);
                border-radius:16px;padding:1.75rem 2rem;margin-bottom:1.25rem;
                color:#fff;box-shadow:0 10px 30px rgba(79,70,229,0.25);">
      <div style="font-size:2rem;font-weight:700;letter-spacing:-0.02em;">
        Personal Finance
      </div>
    </div>
    """
)

tab_dashboard, tab_upload, tab_transactions, tab_statements = st.tabs(
    ["📊 Dashboard", "📤 Upload", "📋 Transactions", "📁 Statements"]
)


with tab_upload:
    st.header("📤 Upload a bank statement")
    st.caption(
        "HDFC · SBI · Kotak supported. Account numbers, card numbers, PAN, "
        "Aadhaar, and customer IDs are masked before anything reaches Claude."
    )
    uploaded = st.file_uploader("PDF file", type=["pdf"])
    password = st.text_input("PDF password (optional)", type="password")

    if uploaded is not None and st.button("Parse statement", type="primary"):
        data = uploaded.read()
        file_hash = hashlib.sha256(data).hexdigest()

        if statement_exists(file_hash):
            st.warning("This statement has already been uploaded.")
        else:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(data)
                tmp_path = tmp.name

            try:
                t0 = time.monotonic()

                def fmt_elapsed(seconds: float) -> str:
                    if seconds < 60:
                        return f"{seconds:.1f}s"
                    m, s = divmod(int(seconds), 60)
                    return f"{m}m {s:02d}s"

                with st.status("Processing…", expanded=True) as status:
                    progress = st.progress(0.0, text="Starting…")

                    # --- Stage 1: read + sanitize PDF (0 → 8%) ---
                    progress.progress(0.02, text="Reading PDF…")
                    pages = extract_sanitized_pages(tmp_path, password or None)
                    total_chars = sum(len(p) for p in pages)
                    st.write(
                        f"✅ Extracted {len(pages)} page(s), "
                        f"{total_chars:,} characters  ·  "
                        f"⏱ {fmt_elapsed(time.monotonic() - t0)}"
                    )
                    progress.progress(
                        0.08,
                        text=(
                            f"Extracted {len(pages)} page(s)  ·  "
                            f"{fmt_elapsed(time.monotonic() - t0)}"
                        ),
                    )

                    # --- Stage 2: LLM extraction per chunk (8 → 90%) ---
                    PARSE_START, PARSE_END = 0.08, 0.90
                    PARSE_SPAN = PARSE_END - PARSE_START
                    chunk_start_ref = {"t": time.monotonic()}

                    def on_chunk(i, total, start_page, end_page):
                        now = time.monotonic()
                        # Close out the previous chunk's timing (if any).
                        if i > 1:
                            prev = now - chunk_start_ref["t"]
                            st.write(
                                f"   → chunk {i - 1} done in {fmt_elapsed(prev)}"
                            )
                        chunk_start_ref["t"] = now

                        elapsed = now - t0
                        pct_before = PARSE_START + PARSE_SPAN * (i - 1) / total
                        percent = int(pct_before * 100)
                        # ETA: use average chunk time so far; skip on first chunk.
                        eta_text = ""
                        if i > 1:
                            avg_chunk = (now - t0 - 0.5) / (i - 1)
                            eta_sec = avg_chunk * (total - i + 1)
                            eta_text = f"  ·  ETA ~{fmt_elapsed(eta_sec)}"
                        label = (
                            f"Parsing chunk {i}/{total} "
                            f"(pages {start_page}–{end_page})  ·  "
                            f"{percent}%  ·  ⏱ {fmt_elapsed(elapsed)}{eta_text}"
                        )
                        progress.progress(pct_before, text=label)
                        st.write(f"⏳ {label}")

                    parsed = extract_transactions_chunked(
                        pages,
                        chunk_size=5,
                        overlap=1,
                        on_progress=on_chunk,
                    )
                    # Close out the last chunk.
                    last_chunk = time.monotonic() - chunk_start_ref["t"]
                    st.write(f"   → final chunk done in {fmt_elapsed(last_chunk)}")

                    progress.progress(
                        PARSE_END,
                        text=f"Parsing complete  ·  {fmt_elapsed(time.monotonic() - t0)}",
                    )

                    txns = parsed["transactions"]
                    debit_total = sum(
                        t["amount"] for t in txns if t["type"] == "debit"
                    )
                    credit_total = sum(
                        t["amount"] for t in txns if t["type"] == "credit"
                    )
                    debit_count = sum(1 for t in txns if t["type"] == "debit")
                    credit_count = sum(1 for t in txns if t["type"] == "credit")
                    st.write(
                        f"✅ Parsed {len(txns)} transactions  ·  "
                        f"{debit_count} debits ₹{debit_total:,.2f}  ·  "
                        f"{credit_count} credits ₹{credit_total:,.2f}"
                    )
                    st.caption(
                        "Cross-check these totals against your statement summary. "
                        "If they don't match, delete this statement and re-upload."
                    )

                    # --- Stage 3: dedup + save (90 → 100%) ---
                    progress.progress(0.93, text="Checking for duplicates…")
                    overlapping = find_overlapping_statements(
                        parsed["bank_name"],
                        parsed["account_holder"],
                        parsed["period_start"],
                        parsed["period_end"],
                    )
                    if overlapping:
                        names = ", ".join(
                            f"{s['period_start']}→{s['period_end']}"
                            for s in overlapping
                        )
                        st.write(
                            f"⚠️ Date overlap with existing statement(s): {names}. "
                            "Duplicates will be skipped."
                        )

                    progress.progress(0.96, text="Saving to database…")
                    _, inserted, skipped = save_statement(
                        parsed, uploaded.name, file_hash
                    )
                    total_time = time.monotonic() - t0
                    st.write(
                        f"✅ Inserted {inserted} new transactions, "
                        f"skipped {skipped} duplicates"
                    )
                    st.write(f"🏁 Total time: {fmt_elapsed(total_time)}")
                    progress.progress(1.0, text=f"Done  ·  {fmt_elapsed(total_time)}")
                    status.update(
                        label=(
                            f"Done in {fmt_elapsed(total_time)}  ·  "
                            f"{inserted} new, {skipped} skipped"
                        ),
                        state="complete",
                        expanded=False,
                    )

                st.success(
                    f"{parsed['bank_name']} · {parsed['account_holder']} · "
                    f"{parsed['period_start']} → {parsed['period_end']} · "
                    f"{inserted} new transactions"
                    + (f" · {skipped} duplicates skipped" if skipped else "")
                    + f" · ⏱ {fmt_elapsed(total_time)}"
                )
                st.rerun()
            finally:
                Path(tmp_path).unlink(missing_ok=True)


df = load_transactions()

TREND_COLORS = {
    "income": "#16a34a",
    "expense": "#dc2626",
    "investment": "#38bdf8",
}


def colored_metric(column, label, value, color, breakdown=None):
    """Render a colored metric card.

    When a breakdown is supplied, the card becomes click-expandable via a
    native <details>/<summary> element. All cards share an identical collapsed
    layout, so the row of cards keeps uniform height until the user expands
    one."""
    head_block = (
        f'<div style="flex:1">'
        f'<div style="color:{color};font-size:0.85rem;font-weight:500">{label}</div>'
        f'<div style="color:{color};font-size:1.75rem;font-weight:700;'
        f'line-height:1.2">{value}</div>'
        f"</div>"
    )
    if breakdown:
        rows = "".join(
            f'<div style="display:flex;justify-content:space-between;'
            f"font-size:0.82rem;color:{color};opacity:0.9;"
            f'margin-top:0.25rem;font-weight:500">'
            f"<span>{name}</span><span>{amt}</span></div>"
            for name, amt in breakdown
        )
        html = f"""
        <details style="padding:1rem;border-left:4px solid {color};
                        background:{color}1a;border-radius:6px;
                        margin-bottom:0.5rem;">
          <summary style="list-style:none;cursor:pointer;outline:none;">
            <div style="display:flex;justify-content:space-between;
                        align-items:flex-start;gap:0.5rem">
              {head_block}
              <span style="color:{color};font-size:1.1rem;opacity:0.75;
                           user-select:none;margin-top:0.1rem">▾</span>
            </div>
          </summary>
          <div style="margin-top:0.55rem;padding-top:0.45rem;
                      border-top:1px dashed {color}66">{rows}</div>
        </details>
        """
    else:
        html = f"""
        <div style="padding:1rem;border-left:4px solid {color};
                    background:{color}1a;border-radius:6px;
                    margin-bottom:0.5rem">
          <div style="display:flex;justify-content:space-between;
                      align-items:flex-start;gap:0.5rem">
            {head_block}
            <span style="width:1.1rem;visibility:hidden">▾</span>
          </div>
        </div>
        """
    column.markdown(html, unsafe_allow_html=True)


def trend_chart(data: pd.DataFrame, x_col: str, x_label: str):
    scaled = data.copy()
    for col in ("expense", "income", "investment"):
        scaled[col] = scaled[col] / 1_00_000
    fig = px.bar(
        scaled,
        x=x_col,
        y=["income", "expense", "investment"],
        barmode="group",
        labels={"value": "Amount (₹ in Lakhs)", "variable": "", x_col: x_label},
        color_discrete_map=TREND_COLORS,
    )
    fig.update_yaxes(tickformat=".2f", ticksuffix=" L")
    fig.update_traces(
        hovertemplate="<b>%{fullData.name}</b>: ₹%{y:.2f} L<extra></extra>"
    )
    return fig


with tab_dashboard:
    if df.empty:
        c1, c2, c3 = st.columns(3)
        colored_metric(c1, "Total Income", format_inr(0), "#16a34a")
        colored_metric(c2, "Total Expenses", format_inr(0), "#dc2626")
        colored_metric(c3, "Total Investments", format_inr(0), "#38bdf8")
        st.markdown(
            """
            <div style="margin-top:2rem;padding:3rem 2rem;text-align:center;
                        background:linear-gradient(135deg,#eef2ff 0%,#fce7f3 100%);
                        border-radius:16px;border:1px dashed #c7d2fe;">
              <div style="font-size:3.5rem;margin-bottom:0.5rem">📄</div>
              <div style="font-size:1.25rem;font-weight:600;color:#312e81;
                          margin-bottom:0.35rem">No statements yet</div>
              <div style="color:#4338ca;opacity:0.9">
                Head over to the <b>Upload</b> tab and drop your first bank statement PDF.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        # ---------- Period picker ----------
        available_years = sorted(df["year"].unique().tolist(), reverse=True)
        period_options = ["All time"] + available_years
        selected_period = st.selectbox(
            "Period", period_options, index=0, key="period_filter"
        )
        if selected_period == "All time":
            scoped_df = df
            period_label = "All time"
        else:
            scoped_df = df[df["year"] == selected_period]
            period_label = selected_period

        # ---------- Headline metrics (scoped) with inline breakdowns ----------
        s = summary(scoped_df)

        inc_rows = income_breakdown(scoped_df)
        inc_breakdown = (
            [(r.bucket, format_inr(r.amount)) for r in inc_rows.itertuples()]
            if not inc_rows.empty
            else None
        )

        exp_rows = expense_breakdown(scoped_df)
        exp_breakdown = (
            [(r.bucket, format_inr(r.amount)) for r in exp_rows.itertuples()]
            if not exp_rows.empty
            else None
        )

        inv_rows = investments_by_category(scoped_df)
        inv_breakdown = (
            [(r.category, format_inr(r.amount)) for r in inv_rows.itertuples()]
            if not inv_rows.empty
            else None
        )

        c1, c2, c3 = st.columns(3)
        colored_metric(
            c1,
            f"Income · {period_label}",
            format_inr(s["total_income"]),
            "#16a34a",
            breakdown=inc_breakdown,
        )
        colored_metric(
            c2,
            f"Expenses · {period_label}",
            format_inr(s["total_expense"]),
            "#dc2626",
            breakdown=exp_breakdown,
        )
        colored_metric(
            c3,
            f"Investments · {period_label}",
            format_inr(s["total_investment"]),
            "#38bdf8",
            breakdown=inv_breakdown,
        )

        st.divider()

        # ---------- Annual overview (ALWAYS all years) ----------
        st.header("📈 Annual overview")
        yb = yearly_breakdown(df)
        if len(yb) <= 0:
            st.caption("No data.")
        else:
            st.plotly_chart(trend_chart(yb, "year", "Year"), use_container_width=True)
            # Year totals table with YoY delta in the requested column order
            yb_tbl = yb.copy().sort_values("year")
            for col in ("income", "expense", "investment"):
                yb_tbl[f"delta_{col}"] = (
                    yb_tbl[col].pct_change() * 100
                ).round(1)
            yb_display = pd.DataFrame(
                {
                    "Year": yb_tbl["year"].values,
                    "Income": yb_tbl["income"].map(format_inr).values,
                    "Expense": yb_tbl["expense"].map(format_inr).values,
                    "Investment": yb_tbl["investment"].map(format_inr).values,
                    "Δ Income": [
                        "—" if pd.isna(v) else f"{v:+.1f}%"
                        for v in yb_tbl["delta_income"]
                    ],
                    "Δ Expense": [
                        "—" if pd.isna(v) else f"{v:+.1f}%"
                        for v in yb_tbl["delta_expense"]
                    ],
                    "Δ Investment": [
                        "—" if pd.isna(v) else f"{v:+.1f}%"
                        for v in yb_tbl["delta_investment"]
                    ],
                }
            )
            st.dataframe(yb_display, use_container_width=True, hide_index=True)

        st.divider()

        # ---------- Period breakdown ----------
        st.header(f"🔎 {period_label} · breakdown")

        mb_scoped = monthly_breakdown(scoped_df)
        if len(mb_scoped) > 0:
            st.subheader("📊 Monthly trends")
            st.plotly_chart(
                trend_chart(mb_scoped, "month", "Month"), use_container_width=True
            )

        st.subheader("🗓️ Category × month")
        cbm = category_by_month(scoped_df)
        if cbm.empty:
            st.caption("No expense data to split by category.")
        else:
            month_cols = [c for c in cbm.columns if c not in ("Total", "Avg/Month")]
            styled = cbm.style.format(format_inr).background_gradient(
                cmap="Blues",
                axis=None,
                subset=pd.IndexSlice[cbm.index[:-1], month_cols],
            )
            st.dataframe(styled, use_container_width=True)

        col_a, col_b = st.columns([2, 1])
        with col_a:
            st.subheader("🥧 Expenses by category")
            cb = category_breakdown(scoped_df)
            if cb.empty:
                st.caption("No data.")
            else:
                fig = px.pie(cb, values="amount", names="category", hole=0.4)
                fig.update_traces(
                    hovertemplate="<b>%{label}</b><br>%{value:,.0f} (%{percent})<extra></extra>"
                )
                st.plotly_chart(fig, use_container_width=True)

        with col_b:
            st.subheader("🏦 Expenses by bank")
            bank = by_bank(scoped_df)
            if bank.empty:
                st.caption("No data.")
            else:
                bank_display = bank.copy()
                bank_display["expense_lakhs"] = bank_display["expense"] / 1_00_000
                fig = px.bar(
                    bank_display,
                    x="bank_name",
                    y="expense_lakhs",
                    labels={
                        "bank_name": "Bank",
                        "expense_lakhs": "Expense (₹ in Lakhs)",
                    },
                    color_discrete_sequence=["#dc2626"],
                )
                fig.update_yaxes(tickformat=".2f", ticksuffix=" L")
                fig.update_traces(
                    hovertemplate="<b>%{x}</b>: ₹%{y:.2f} L<extra></extra>"
                )
                st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # ---------- Category trends (ALWAYS all years) ----------
        st.header("📉 Category trends · all years")
        freq = st.radio(
            "Granularity",
            ["Monthly", "Yearly"],
            horizontal=True,
            key="cat_trend_freq",
        )
        trend_df = category_trend(df, "year" if freq == "Yearly" else "month")
        if trend_df.empty:
            st.caption("No expense data for category trends.")
        else:
            all_categories = sorted(trend_df["category"].unique().tolist())
            top_5 = (
                trend_df.groupby("category")["amount"]
                .sum()
                .sort_values(ascending=False)
                .head(5)
                .index.tolist()
            )
            selected = st.multiselect(
                "Categories (default = top 5 by total spend)",
                all_categories,
                default=top_5,
                key="cat_trend_select",
            )
            if selected:
                plot_df = trend_df[trend_df["category"].isin(selected)].copy()
                plot_df["amount_lakhs"] = plot_df["amount"] / 1_00_000
                fig = px.line(
                    plot_df,
                    x="period",
                    y="amount_lakhs",
                    color="category",
                    markers=True,
                    labels={
                        "period": "Month" if freq == "Monthly" else "Year",
                        "amount_lakhs": "Amount (₹ in Lakhs)",
                    },
                )
                fig.update_yaxes(tickformat=".2f", ticksuffix=" L")
                fig.update_traces(
                    hovertemplate="<b>%{fullData.name}</b><br>%{x}: ₹%{y:.2f} L<extra></extra>"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.caption("Select at least one category.")


with tab_transactions:
    st.header("📋 Transactions")
    if df.empty:
        st.info("No transactions yet. Upload a statement from the Upload tab.")
    else:
        c1, c2, c3 = st.columns(3)
        banks = ["All"] + sorted(df["bank_name"].unique().tolist())
        cats = ["All"] + sorted(df["category"].unique().tolist())
        bank_f = c1.selectbox("Bank", banks)
        cat_f = c2.selectbox("Category", cats)
        type_f = c3.selectbox("Type", ["All", "debit", "credit"])

        filtered = df
        if bank_f != "All":
            filtered = filtered[filtered["bank_name"] == bank_f]
        if cat_f != "All":
            filtered = filtered[filtered["category"] == cat_f]
        if type_f != "All":
            filtered = filtered[filtered["type"] == type_f]

        filtered = filtered.sort_values("date", ascending=False)
        display_cols = [
            "date",
            "description",
            "amount",
            "type",
            "category",
            "bank_name",
            "account_label",
            "is_bill",
            "is_investment",
        ]
        display_df = filtered[display_cols].copy()
        display_df["amount"] = display_df["amount"].map(format_inr)
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        st.caption(
            f"Showing {len(filtered)} of {len(df)} transactions · "
            f"Total: {format_inr(filtered['amount'].sum())}"
        )


with tab_statements:
    st.header("📁 Uploaded statements")
    stmts = list_statements()
    if not stmts:
        st.info("No statements uploaded yet.")
    else:
        for stmt in stmts:
            with st.expander(
                f"{stmt['bank_name']} · {stmt['account_holder']} · "
                f"{stmt['period_start']} → {stmt['period_end']}"
            ):
                st.write(f"**File:** {stmt['filename']}")
                st.write(f"**Account type:** {stmt['account_type']}")
                st.write(f"**Uploaded at:** {stmt['uploaded_at']}")
                if st.button("Delete this statement", key=f"del-{stmt['id']}"):
                    delete_statement(stmt["id"])
                    st.rerun()
