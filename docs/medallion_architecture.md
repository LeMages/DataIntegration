# Medallion Architecture: BAAC 2024 Road Safety Data

Bronze -> Silver -> Gold -> BI pipeline design for the French Road Safety (BAAC) open dataset,
based directly on the issues found during Part 1 profiling
(`notebooks/01_data_profiling_and_integration.ipynb`).

![Medallion architecture diagram](medallion_architecture.png)

> Diagram source: [`medallion_architecture.dot`](medallion_architecture.dot) (Graphviz DOT).
> Edit and regenerate with `dot -Tpng medallion_architecture.dot -o medallion_architecture.png`,
> or any Graphviz-compatible renderer. A scalable [`medallion_architecture.svg`](medallion_architecture.svg)
> is also included.

## Layer notes

- **Bronze**: the 4 raw CSVs exactly as published on data.gouv.fr (semicolon-delimited,
  French comma-decimal floats, sentinel `-1` values), no transformation applied.
- **Silver**: one cleaned/standardized table per source table, each transformation justified by
  a concrete Part 1 finding (sentinel handling, `vma` outliers, mixed-type `actp`, orphan
  vehicles, duplicates, non-1:1 `lieux` grain), followed by a cross-table integration pass that
  enforces the `Num_Acc` / `id_vehicule` relationships and removes remaining exact duplicates.
- **Gold**: a star schema at *person-involved-in-accident* grain (the finest grain that still
  supports both accident-level and person-level severity analysis), with one fact table and 5
  conformed dimensions. All dimensions connect to the fact table via foreign keys; those links
  are omitted from the diagram to keep it readable.
- **BI**: the Streamlit dashboard and notebook already built for Part 1, plus a placeholder for
  a future BI tool consuming the Gold layer directly.
