# TP: Open Data Profiling & Data Quality Analysis

**Course:** EFREI Data Integration & Applications (ST2DLDI)
**Dataset:** French Road Safety Open Data, *Bases de données annuelles des accidents corporels de la circulation routière*, 2024 ([data.gouv.fr](https://www.data.gouv.fr/datasets/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2024))

This repository contains the **Part 1** deliverable of the TP: Data Profiling and Data Quality
Analysis, as two complementary artifacts:

1. A **Jupyter notebook**: data integration plus a full guided-question profiling report.
2. A **Streamlit app**: interactive data-quality dashboard over the same 4 raw tables.

## Repository structure

```
.
├── Instructions.pdf              # TP subject
├── datasets/                     # Bronze layer: raw open-data CSVs (untouched)
│   ├── caract-2024.csv           #   1 row / accident
│   ├── lieux-2024.csv            #   1 row / location segment
│   ├── usagers-2024.csv          #   1 row / person involved
│   └── vehicules-2024.csv        #   1 row / vehicle involved
├── src/
│   └── dq_utils.py               # Shared data dictionary + profiling functions
│                                  # (single source of truth used by both the
│                                  #  notebook and the Streamlit app)
├── notebooks/
│   ├── 01_data_profiling_and_integration.ipynb
│   └── requirements.txt
├── streamlit_app/
│   ├── app.py
│   ├── requirements.txt
│   └── .streamlit/config.toml
└── docs/
    ├── medallion_architecture.md    # Bronze -> Silver -> Gold -> BI diagram + design notes
    ├── medallion_architecture.dot   # Graphviz source
    ├── medallion_architecture.png   # Rendered image
    └── medallion_architecture.svg   # Rendered image (vector)
```

## 1. Notebook: Data Integration & Profiling

`notebooks/01_data_profiling_and_integration.ipynb` answers all of Part 1's guided questions:

- **A. Dataset structure**: column inventory, dtypes, semantic meaning of every column, and how
  the 4 tables relate to each other (plus a data-integration step joining them into one
  person-level flat table).
- **B. Missing values & completeness**: true (`NaN`) and hidden (sentinel `-1`) missingness per
  column, which gaps are critical, and remediation strategies.
- **C. Consistency & validity checks**: GPS coordinate ranges, age computation, speed-limit
  (`vma`) outliers, categorical anomalies against the official code lists, exact duplicates, and
  referential-integrity checks between tables.
- **D. Data quality summary**: consolidated issue list and impact analysis on downstream analytics.

### Run it locally

```bash
python -m venv .venv
.venv\Scripts\activate            # (Windows), or `source .venv/bin/activate` on macOS/Linux
pip install -r notebooks/requirements.txt
jupyter lab notebooks/01_data_profiling_and_integration.ipynb
```

The notebook is already executed and saved with all outputs, so you can also just open and read
it on GitHub without running anything.

## 2. Streamlit app: Data Quality Dashboard

`streamlit_app/app.py` is an interactive companion to the notebook: pick a table, and explore its
column inventory, missingness chart, validity/anomaly checks, duplicate & referential-integrity
report, and an overall completeness/validity/uniqueness quality scorecard. It reuses the exact
same `src/dq_utils.py` logic as the notebook, so the two can never disagree on what counts as
"missing" or "anomalous".

### Run it locally

```bash
pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/app.py
```

Live version: https://loiccupifdataintegration.streamlit.app/

### Deploying

> **Note:** Streamlit apps need a persistent WebSocket connection for interactivity, and
> **Vercel's serverless functions do not support this**, so a Streamlit app deployed there will
> not render/interact correctly. The recommended, zero-config deployment target is
> **[Streamlit Community Cloud](https://share.streamlit.io)**:
>
> 1. Push this repository to GitHub.
> 2. On [share.streamlit.io](https://share.streamlit.io), click "New app", select this repo/branch.
> 3. Set the main file path to `streamlit_app/app.py`.
> 4. Deploy. Streamlit Cloud installs `streamlit_app/requirements.txt` automatically.
>
> (Render or Railway also work fine if you'd rather not use Streamlit Cloud, both support
> long-running Python processes.)

## Medallion architecture

`docs/medallion_architecture.md` documents the target Bronze -> Silver -> Gold -> BI pipeline for
this dataset (Part 2), with each Silver-layer transformation justified by a specific issue found
in the Part 1 profiling (sentinel values, `vma` outliers, mixed-type `actp`, orphan vehicles,
duplicates, non-1:1 `lieux` grain), and a Gold-layer star schema (`FACT_ACCIDENT_INVOLVEMENT` plus
5 dimensions).

## Data source & licensing

Data extracted from data.gouv.fr's official ONISR (Observatoire National Interministériel de la
Sécurité Routière) BAAC dataset, open license (Licence Ouverte / Etalab). See the
[dataset description](https://www.data.gouv.fr/datasets/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2024?resource_id=8ef4c2a3-91a0-4d98-ae3a-989bde87b62a)
for the full official documentation and codebook.
