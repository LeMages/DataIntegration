"""
Data Quality Dashboard - French Road Safety Open Data (BAAC 2024)

Interactive companion to notebooks/01_data_profiling_and_integration.ipynb.
Reuses the same profiling logic (src/dq_utils.py) so the notebook and this
app can never drift apart on what counts as "missing" or "anomalous".

Run locally:   streamlit run streamlit_app/app.py
Deploy:        Streamlit Community Cloud (share.streamlit.io) -> point at
               this repo, main file path "streamlit_app/app.py".
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
import dq_utils as dq  # noqa: E402

DATA_DIR = REPO_ROOT / "datasets"

st.set_page_config(
    page_title="BAAC 2024 - Data Quality Dashboard",
    page_icon="🚦",
    layout="wide",
)


@st.cache_data(show_spinner="Loading raw CSVs...")
def get_datasets() -> dict[str, pd.DataFrame]:
    return dq.load_datasets(DATA_DIR)


@st.cache_data(show_spinner="Building integrated table...")
def get_integrated(_dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return dq.build_integrated_table(_dfs)


st.title("🚦 Data Quality Dashboard — French Road Safety 2024 (BAAC)")
st.caption(
    "Interactive data-quality profiling for the 4 raw open-data tables "
    "(caractéristiques, lieux, usagers, véhicules). Source: "
    "[data.gouv.fr](https://www.data.gouv.fr/datasets/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2024)"
)

if not DATA_DIR.exists():
    st.error(f"Dataset folder not found at `{DATA_DIR}`. Make sure `datasets/` is committed to the repo.")
    st.stop()

dfs = get_datasets()
caract, lieux, usagers, vehicules = dfs["caract"], dfs["lieux"], dfs["usagers"], dfs["vehicules"]

table_names = list(dfs.keys())

with st.sidebar:
    st.header("Controls")
    selected_table = st.selectbox("Table to profile", table_names, index=0)
    st.markdown("---")
    st.metric("Accidents (caract)", f"{len(caract):,}")
    st.metric("Location segments (lieux)", f"{len(lieux):,}")
    st.metric("Persons (usagers)", f"{len(usagers):,}")
    st.metric("Vehicles (vehicules)", f"{len(vehicules):,}")
    st.markdown("---")
    st.caption(
        "Built for the EFREI Data Integration TP (Part 1: Data Profiling & "
        "Data Quality). Sentinel values `-1` / `' -1'` are treated as hidden "
        "missing data, on top of true NaNs, throughout this app."
    )

df = dfs[selected_table]

tab_overview, tab_missing, tab_validity, tab_dup, tab_summary = st.tabs(
    ["📋 Overview", "🕳️ Missingness", "⚠️ Validity & Anomalies", "🧬 Duplicates & Integrity", "📊 Quality Summary"]
)

# ---------------------------------------------------------------- Overview
with tab_overview:
    st.subheader(f"Column inventory — `{selected_table}`")
    st.dataframe(dq.column_inventory(df, selected_table), width='stretch', hide_index=True)

    st.subheader("Sample rows")
    st.dataframe(df.head(20), width='stretch')

    with st.expander("Column descriptions (data dictionary)"):
        for col, meta in dq.CODEBOOK.get(selected_table, {}).items():
            st.markdown(f"**`{col}`** — {meta['desc']}")
            if "codes" in meta:
                codes_df = pd.DataFrame(
                    [{"code": k, "meaning": v} for k, v in meta["codes"].items()]
                )
                st.dataframe(codes_df, hide_index=True, use_container_width=False)

# ---------------------------------------------------------------- Missingness
with tab_missing:
    st.subheader(f"Missing values — `{selected_table}`")
    report = dq.combined_missing_report(df)
    report_display = report.reset_index().rename(columns={"index": "column"})

    col1, col2 = st.columns([2, 1])
    with col1:
        plot_df = report_display[report_display["pct_missing_total"] > 0].sort_values(
            "pct_missing_total", ascending=True
        )
        if plot_df.empty:
            st.success("No missing values (NaN or sentinel) detected in this table.")
        else:
            fig = px.bar(
                plot_df,
                x="pct_missing_total",
                y="column",
                orientation="h",
                labels={"pct_missing_total": "% missing (NaN + sentinel)", "column": "column"},
                title=f"% missing by column — {selected_table}",
                color="pct_missing_total",
                color_continuous_scale="Reds",
            )
            st.plotly_chart(fig, width='stretch')
    with col2:
        st.dataframe(report_display, width='stretch', hide_index=True)

    st.info(
        "**True missing** = empty cell / NaN in the CSV. **Sentinel missing** = value coded "
        "as `-1` (or `' -1'` with a leading space), which the BAAC codebook uses to mean "
        "\"not filled in\" — technically present, semantically missing."
    )

# ---------------------------------------------------------------- Validity & anomalies
with tab_validity:
    st.subheader(f"Categorical anomalies — `{selected_table}`")
    anomalies = dq.categorical_anomaly_report(df, selected_table)
    if anomalies.empty:
        st.success("No values outside the documented code list were found for this table's coded columns.")
    else:
        st.dataframe(anomalies, width='stretch', hide_index=True)

    st.markdown("---")

    if selected_table == "caract":
        st.subheader("GPS coordinate validity")
        coords = dq.coordinate_quality(caract)
        c1, c2, c3 = st.columns(3)
        c1.metric("Out of [-90,90]/[-180,180] range", int(coords["invalid_range"].sum()))
        c2.metric("Exact (0, 0) coordinates", int(coords["zero_zero"].sum()))
        c3.metric("Missing / unparseable", int(coords["missing"].sum()))

        map_df = coords.dropna(subset=["lat_f", "long_f"])[["lat_f", "long_f"]].rename(
            columns={"lat_f": "lat", "long_f": "lon"}
        )
        sample_n = st.slider("Map sample size", 500, min(20000, len(map_df)), min(5000, len(map_df)))
        st.map(map_df.sample(sample_n, random_state=0)[["lat", "lon"]])

    if selected_table == "usagers":
        st.subheader("Age at accident time (an - an_nais)")
        ages = dq.age_quality(usagers, caract)
        c1, c2, c3 = st.columns(3)
        c1.metric("Missing birth year", int(ages["missing_birth_year"].sum()))
        c2.metric("Negative age", int(ages["negative_age"].sum()))
        c3.metric("Implausible age (>110)", int(ages["implausible_age"].sum()))
        fig = px.histogram(ages.dropna(subset=["age"]), x="age", nbins=50, title="Age distribution")
        st.plotly_chart(fig, width='stretch')

    if selected_table == "lieux":
        st.subheader("Speed limit (vma) validity")
        vma = pd.to_numeric(lieux["vma"], errors="coerce")
        suspicious = vma[(vma > 130) | ((vma < 5) & (vma != -1))]
        st.metric("Suspicious vma values (>130 km/h or <5 km/h, excl. -1 sentinel)", len(suspicious))
        if len(suspicious):
            st.dataframe(
                suspicious.value_counts().sort_index().rename("count").reset_index().rename(columns={"index": "vma"}),
                hide_index=True,
            )
        fig = px.histogram(vma[vma.between(0, 140)], nbins=30, title="vma distribution (0-140 km/h range shown)")
        st.plotly_chart(fig, width='stretch')

# ---------------------------------------------------------------- Duplicates & integrity
with tab_dup:
    st.subheader("Exact duplicate rows, per table")
    st.dataframe(dq.duplicate_report(dfs), width='stretch', hide_index=True)

    st.subheader("Accident-key (Num_Acc) cardinality vs. row count")
    rows = []
    for name, d in dfs.items():
        rows.append({
            "table": name,
            "n_rows": len(d),
            "n_distinct_Num_Acc": d["Num_Acc"].nunique(),
            "grain": "1:1 (as expected)" if len(d) == d["Num_Acc"].nunique() else "1:N (fan-out risk)",
        })
    st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)

    st.subheader("Referential integrity checks")
    st.dataframe(dq.referential_integrity_report(dfs), width='stretch', hide_index=True)

# ---------------------------------------------------------------- Quality summary
with tab_summary:
    st.subheader("Overall data quality scorecard")

    def completeness_score(d: pd.DataFrame) -> float:
        rep = dq.combined_missing_report(d)
        return 100 - rep["pct_missing_total"].mean()

    def validity_score(name: str, d: pd.DataFrame) -> float:
        anomalies = dq.categorical_anomaly_report(d, name)
        if anomalies.empty:
            return 100.0
        bad = anomalies["n_unexpected"].sum()
        return 100 - (bad / len(d) * 100)

    def uniqueness_score(d: pd.DataFrame) -> float:
        return 100 - (d.duplicated().sum() / len(d) * 100)

    rows = []
    for name, d in dfs.items():
        rows.append({
            "table": name,
            "completeness": round(completeness_score(d), 2),
            "validity": round(validity_score(name, d), 2),
            "uniqueness": round(uniqueness_score(d), 2),
        })
    scorecard = pd.DataFrame(rows)
    scorecard["overall"] = scorecard[["completeness", "validity", "uniqueness"]].mean(axis=1).round(2)

    st.dataframe(scorecard, width='stretch', hide_index=True)

    fig = px.bar(
        scorecard.melt(id_vars="table", value_vars=["completeness", "validity", "uniqueness"]),
        x="table", y="value", color="variable", barmode="group",
        labels={"value": "score (0-100)", "variable": "dimension"},
        title="Data quality dimensions by table",
    )
    st.plotly_chart(fig, width='stretch')

    st.markdown(
        """
        **Scoring method** (simple, transparent, course-appropriate — not a formal DQ framework):
        - **Completeness** = 100 − average(% missing, incl. sentinel `-1`) across all columns.
        - **Validity** = 100 − (% of rows with an out-of-vocabulary value in any coded column).
        - **Uniqueness** = 100 − (% of exact full-row duplicates).
        - **Overall** = unweighted mean of the three dimensions.
        """
    )

    st.markdown("---")
    st.subheader("Integrated (person-level) table preview")
    st.caption(
        "Result of joining usagers + vehicules + caract + lieux (first location segment per "
        "accident) — see `dq.build_integrated_table()` / the profiling notebook §A.3."
    )
    integrated = get_integrated(dfs)
    st.write(f"Shape: {integrated.shape[0]:,} rows × {integrated.shape[1]} columns")
    st.dataframe(integrated.head(20), width='stretch')
