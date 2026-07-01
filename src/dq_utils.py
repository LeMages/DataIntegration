"""
Shared data-profiling / data-quality utilities for the French Road Safety
open dataset (BAAC - Bulletins d'Analyse des Accidents Corporels de la
Circulation), data.gouv.fr, millesime 2024.

Used by both:
  - notebooks/01_data_profiling_and_integration.ipynb
  - streamlit_app/app.py

Reference documentation:
https://www.data.gouv.fr/datasets/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2024
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# 1. Data dictionary (codebook)
#
# One entry per column. `codes` is the official coded-value dictionary used
# for both semantic documentation (Part A) and categorical-anomaly checks
# (Part C). Columns without a fixed code list (free text, numeric measures,
# identifiers) simply omit `codes`.
# Sentinel value "-1" (sometimes stored as " -1" with a leading space in the
# raw CSVs) conventionally means "non renseigné" / not filled in across most
# BAAC columns: it is valid-looking data that is semantically missing.
# --------------------------------------------------------------------------

CODEBOOK: dict[str, dict] = {
    # ---------------------------------------------------------------- caract
    "caract": {
        "Num_Acc": {"desc": "Unique accident identifier (14-digit, primary key of the whole dataset)."},
        "jour": {"desc": "Day of the month the accident occurred (1-31)."},
        "mois": {"desc": "Month of the accident (1-12)."},
        "an": {"desc": "Year of the accident (2024 for this extract)."},
        "hrmn": {"desc": "Time of the accident, HH:MM (24h)."},
        "lum": {"desc": "Lighting conditions.", "codes": {
            "1": "Daylight", "2": "Dusk or dawn", "3": "Night without public lighting",
            "4": "Night, public lighting off", "5": "Night, public lighting on"}},
        "dep": {"desc": "INSEE department code (e.g. '75' Paris, '2A'/'2B' Corsica, '971'-'988' overseas)."},
        "com": {"desc": "INSEE commune (municipality) code."},
        "agg": {"desc": "Location type.", "codes": {"1": "Outside urban area", "2": "Inside urban area (agglomeration)"}},
        "int": {"desc": "Intersection type.", "codes": {
            "1": "No intersection", "2": "X intersection", "3": "T intersection", "4": "Y intersection",
            "5": ">4-branch intersection", "6": "Roundabout", "7": "Square/place", "8": "Level crossing",
            "9": "Other intersection"}},
        "atm": {"desc": "Atmospheric / weather conditions.", "codes": {
            "1": "Normal", "2": "Light rain", "3": "Heavy rain", "4": "Snow/hail", "5": "Fog/smoke",
            "6": "Strong wind/storm", "7": "Dazzling weather", "8": "Overcast", "9": "Other", "-1": "Not filled in"}},
        "col": {"desc": "Collision type.", "codes": {
            "1": "Two vehicles - head-on", "2": "Two vehicles - rear-end", "3": "Two vehicles - side",
            "4": "3+ vehicles - chain collision", "5": "3+ vehicles - multiple collisions",
            "6": "Other collision", "7": "No collision", "-1": "Not filled in"}},
        "adr": {"desc": "Postal address (free text, only filled for in-agglomeration accidents)."},
        "lat": {"desc": "Latitude in decimal degrees (French comma decimal separator, e.g. '47,56277000')."},
        "long": {"desc": "Longitude in decimal degrees (French comma decimal separator)."},
    },
    # ----------------------------------------------------------------- lieux
    "lieux": {
        "Num_Acc": {"desc": "Foreign key to caracteristiques (accident id). Not unique here: an accident can span several road/location segments."},
        "catr": {"desc": "Road category.", "codes": {
            "1": "Motorway", "2": "National road", "3": "Departmental road", "4": "Communal road/street",
            "5": "Off public network", "6": "Public car park", "7": "Urban metropolitan road", "9": "Other"}},
        "voie": {"desc": "Road number/name (free text)."},
        "v1": {"desc": "Numeric index of the road."},
        "v2": {"desc": "Alphanumeric index of the road (letter suffix, or 'N/A')."},
        "circ": {"desc": "Traffic regime.", "codes": {
            "1": "One-way", "2": "Two-way", "3": "Separated carriageways", "4": "Variable-assignment lanes", "-1": "Not filled in"}},
        "nbv": {"desc": "Total number of traffic lanes (numeric)."},
        "vosp": {"desc": "Reserved lane presence.", "codes": {
            "0": "None", "1": "Cycle path (piste cyclable)", "2": "Cycle lane (bande cyclable)",
            "3": "Reserved lane", "-1": "Not filled in"}},
        "prof": {"desc": "Road profile / slope.", "codes": {
            "1": "Flat", "2": "Slope", "3": "Hilltop", "4": "Bottom of hill", "-1": "Not filled in"}},
        "pr": {"desc": "Reference milestone (PR) number upstream of the accident."},
        "pr1": {"desc": "Distance in meters to the PR milestone."},
        "plan": {"desc": "Horizontal road layout.", "codes": {
            "1": "Straight section", "2": "Left curve", "3": "Right curve", "4": "S-shaped", "-1": "Not filled in"}},
        "lartpc": {"desc": "Width of the central reservation/median, in meters."},
        "larrout": {"desc": "Width of the roadway, in meters."},
        "surf": {"desc": "Road surface condition.", "codes": {
            "1": "Normal", "2": "Wet", "3": "Puddles", "4": "Flooded", "5": "Snow-covered", "6": "Mud",
            "7": "Icy", "8": "Oil/grease", "9": "Other", "-1": "Not filled in"}},
        "infra": {"desc": "Infrastructure / development.", "codes": {
            "0": "None", "1": "Underground/tunnel", "2": "Bridge/overpass", "3": "Interchange ramp",
            "4": "Railway", "5": "Developed junction", "6": "Pedestrian zone", "7": "Toll area",
            "8": "Roadworks", "9": "Other", "-1": "Not filled in"}},
        "situ": {"desc": "Accident situation.", "codes": {
            "0": "None", "1": "On the roadway", "2": "On the emergency lane", "3": "On the shoulder",
            "4": "On the sidewalk", "5": "On a cycle path", "6": "On another special lane",
            "8": "Other", "-1": "Not filled in"}},
        "vma": {"desc": "Maximum authorized speed at the accident location (km/h, should realistically be <= 130)."},
    },
    # --------------------------------------------------------------- usagers
    "usagers": {
        "Num_Acc": {"desc": "Foreign key to caracteristiques (accident id)."},
        "id_usager": {"desc": "Unique identifier of the person involved (primary key of this table)."},
        "id_vehicule": {"desc": "Foreign key to vehicules (vehicle the person was in / hit as pedestrian)."},
        "num_veh": {"desc": "Vehicle label within the accident (A01, B01, ...), redundant with id_vehicule."},
        "place": {"desc": "Seat/place occupied in the vehicle (numeric layout code 1-10, -1 not filled)."},
        "catu": {"desc": "User category.", "codes": {"1": "Driver", "2": "Passenger", "3": "Pedestrian"}},
        "grav": {"desc": "Injury severity.", "codes": {
            "1": "Unharmed", "2": "Killed", "3": "Hospitalized injury", "4": "Light injury"}},
        "sexe": {"desc": "Sex.", "codes": {"1": "Male", "2": "Female", "-1": "Not filled in"}},
        "an_nais": {"desc": "Year of birth of the person (numeric)."},
        "trajet": {"desc": "Reason for the trip.", "codes": {
            "1": "Home-work", "2": "Home-school", "3": "Shopping/errands", "4": "Professional use",
            "5": "Leisure/walk", "9": "Other", "0": "Not specified", "-1": "Not filled in"}},
        "secu1": {"desc": "Safety equipment #1.", "codes": {
            "0": "None", "1": "Seatbelt", "2": "Helmet", "3": "Child restraint", "4": "Reflective vest",
            "5": "Airbag (2/3-wheel)", "6": "Gloves (2/3-wheel)", "7": "Gloves+airbag", "8": "Not determinable",
            "9": "Other", "-1": "Not filled in"}},
        "secu2": {"desc": "Safety equipment #2 (same code list as secu1, most people have only one)."},
        "secu3": {"desc": "Safety equipment #3 (same code list as secu1, rarely used)."},
        "locp": {"desc": "Pedestrian location at impact (0=n/a, 1-8 coded positions, -1 not filled)."},
        "actp": {"desc": "Pedestrian action at impact. Mixed numeric (0-9) and letter (A, B) codes are BOTH valid per the official codebook: A/B distinguish direction of movement relative to the impacting vehicle.", "codes": {
            "0": "Not applicable / not specified", "1": "Moving, same direction as impacting vehicle",
            "2": "Moving, opposite direction", "3": "Crossing", "4": "Crossing, masked",
            "5": "Playing/running", "6": "With animal", "7": "Other", "8": "Not determinable",
            "9": "Unknown", "A": "Getting on/off a vehicle",
            "B": "Unknown pedestrian action", "-1": "Not filled in"}},
        "etatp": {"desc": "Pedestrian alone/accompanied.", "codes": {
            "1": "Alone", "2": "Accompanied", "3": "In a group", "-1": "Not filled in"}},
    },
    # ------------------------------------------------------------- vehicules
    "vehicules": {
        "Num_Acc": {"desc": "Foreign key to caracteristiques (accident id)."},
        "id_vehicule": {"desc": "Unique vehicle identifier (primary key of this table)."},
        "num_veh": {"desc": "Vehicle label within the accident (A01, B01, ...)."},
        "senc": {"desc": "Direction of traffic.", "codes": {
            "0": "Unknown", "1": "Increasing PK/address", "2": "Decreasing PK/address",
            "3": "No reference point", "-1": "Not filled in"}},
        "catv": {"desc": "Vehicle category.", "codes": {
            "1": "Bicycle", "2": "Moped <=50cm3", "3": "Light quadricycle/voiturette", "7": "Passenger car",
            "10": "Utility vehicle (1.5-3.5T)", "13": "Truck (3.5-7.5T)", "14": "Truck (>7.5T)",
            "15": "Truck >7.5T + trailer", "16": "Road tractor alone", "17": "Road tractor + semi-trailer",
            "20": "Special machinery", "21": "Agricultural tractor", "30": "Scooter <=50cm3",
            "31": "Motorcycle 50-125cm3", "32": "Scooter 50-125cm3", "33": "Motorcycle >125cm3",
            "34": "Scooter >125cm3", "35": "Light quad <=50cm3", "36": "Heavy quad >50cm3", "37": "Bus",
            "38": "Coach", "39": "Train", "40": "Tramway", "41": "3-wheeler <=50cm3",
            "42": "3-wheeler 50-125cm3", "43": "3-wheeler >125cm3", "50": "Motorized e-scooter (EDP)",
            "60": "Non-motorized EDP", "80": "Electric-assist bike (VAE)", "99": "Other vehicle", "0": "Indeterminate"}},
        "obs": {"desc": "Fixed obstacle hit.", "codes": {
            "0": "None", "1": "Parked vehicle", "2": "Tree", "3": "Metal guardrail", "4": "Concrete guardrail",
            "5": "Other guardrail", "6": "Building/wall/bridge pier", "7": "Signage support", "8": "Pole",
            "9": "Urban furniture", "10": "Parapet", "11": "Island/refuge/raised curb", "12": "Kerb",
            "13": "Ditch/embankment", "14": "Other fixed obstacle on roadway",
            "15": "Other fixed obstacle on sidewalk/shoulder", "16": "Left roadway, no obstacle",
            "17": "Culvert head", "-1": "Not filled in"}},
        "obsm": {"desc": "Mobile obstacle hit.", "codes": {
            "0": "None", "1": "Pedestrian", "2": "Vehicle", "4": "On-rail vehicle", "5": "Domestic animal",
            "6": "Wild animal", "9": "Other", "-1": "Not filled in"}},
        "choc": {"desc": "Initial point of impact.", "codes": {
            "0": "None", "1": "Front", "2": "Front right", "3": "Front left", "4": "Rear", "5": "Rear right",
            "6": "Rear left", "7": "Right side", "8": "Left side", "9": "Multiple impacts", "-1": "Not filled in"}},
        "manv": {"desc": "Main maneuver before the accident (26 codes, e.g. 1=no direction change, 15=turning left, ...); -1/0 mean not filled in/unknown."},
        "motor": {"desc": "Engine type.", "codes": {
            "0": "Unknown", "1": "Fossil fuel (hydrocarbons)", "2": "Hybrid electric", "3": "Electric",
            "4": "Hydrogen", "5": "Human power", "6": "Other", "-1": "Not filled in"}},
        "occutc": {"desc": "Number of occupants, only relevant for public transport vehicles (bus/coach/train/tram)."},
    },
}

# Sentinel tokens that mean "not filled in" across most BAAC columns, in
# addition to genuine NaN. Kept as raw strings as read with dtype=str.
SENTINELS = {"-1", " -1", "-1.0", "N/A", " N/A", ""}

DATASET_FILES = {
    "caract": "caract-2024.csv",
    "lieux": "lieux-2024.csv",
    "usagers": "usagers-2024.csv",
    "vehicules": "vehicules-2024.csv",
}


# --------------------------------------------------------------------------
# 2. Loading
# --------------------------------------------------------------------------

def load_datasets(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load the 4 raw BAAC CSVs (Bronze layer) as string dtype.

    Everything is loaded as `str` on purpose: several numeric-looking columns
    use a leading-space sentinel (' -1') or French comma decimals, and typing
    them naively at load time would hide those data-quality issues instead of
    surfacing them.
    """
    data_dir = Path(data_dir)
    dfs = {}
    for name, filename in DATASET_FILES.items():
        dfs[name] = pd.read_csv(data_dir / filename, sep=";", encoding="utf-8", dtype=str)
    return dfs


def parse_french_float(series: pd.Series) -> pd.Series:
    """Parse numbers written with a French comma decimal separator (e.g. '47,56277000' -> 47.56277)."""
    return pd.to_numeric(series.str.strip().str.replace(",", ".", regex=False), errors="coerce")


# --------------------------------------------------------------------------
# 3. Profiling functions
# --------------------------------------------------------------------------

def column_inventory(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """Column inventory: raw dtype, non-null count, n unique, and semantic description from the codebook."""
    table_codebook = CODEBOOK.get(table, {})
    rows = []
    for col in df.columns:
        meta = table_codebook.get(col, {})
        rows.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "non_null": df[col].notna().sum(),
            "n_unique": df[col].nunique(dropna=True),
            "description": meta.get("desc", "(no description available)"),
            "has_code_list": "codes" in meta,
        })
    return pd.DataFrame(rows)


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """True (NaN) missingness per column."""
    n = len(df)
    out = pd.DataFrame({
        "n_missing": df.isna().sum(),
        "pct_missing": (df.isna().sum() / n * 100).round(2),
    })
    return out.sort_values("pct_missing", ascending=False)


def sentinel_report(df: pd.DataFrame, sentinels: set[str] = SENTINELS) -> pd.DataFrame:
    """'Hidden' missingness: values that are technically present but encode
    'not filled in' (sentinel codes such as -1, ' -1', 'N/A', empty string).
    """
    n = len(df)
    rows = []
    for col in df.columns:
        mask = df[col].isin(sentinels)
        rows.append({
            "column": col,
            "n_sentinel": int(mask.sum()),
            "pct_sentinel": round(mask.sum() / n * 100, 2),
        })
    return pd.DataFrame(rows).set_index("column").sort_values("pct_sentinel", ascending=False)


def combined_missing_report(df: pd.DataFrame, sentinels: set[str] = SENTINELS) -> pd.DataFrame:
    """Combine true NaN missingness with sentinel-coded missingness into one view."""
    miss = missing_report(df)
    sent = sentinel_report(df, sentinels)
    out = miss.join(sent)
    out["pct_missing_total"] = (out["pct_missing"].fillna(0) + out["pct_sentinel"].fillna(0)).round(2)
    return out.sort_values("pct_missing_total", ascending=False)


def categorical_anomaly_report(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """For every column with a known code list in the CODEBOOK, flag values
    that are not in that code list (after stripping whitespace).
    """
    table_codebook = CODEBOOK.get(table, {})
    rows = []
    for col, meta in table_codebook.items():
        if "codes" not in meta or col not in df.columns:
            continue
        valid = set(meta["codes"].keys())
        stripped = df[col].str.strip()
        unexpected = stripped[~stripped.isin(valid) & stripped.notna()]
        if len(unexpected) > 0:
            rows.append({
                "column": col,
                "n_unexpected": len(unexpected),
                "pct_unexpected": round(len(unexpected) / len(df) * 100, 3),
                "example_values": sorted(unexpected.value_counts().head(5).index.tolist()),
            })
    return pd.DataFrame(rows)


def duplicate_report(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Exact full-row duplicate counts, per table."""
    rows = []
    for name, df in dfs.items():
        n_dup = int(df.duplicated().sum())
        rows.append({"table": name, "n_rows": len(df), "n_exact_duplicates": n_dup,
                      "pct_duplicates": round(n_dup / len(df) * 100, 3)})
    return pd.DataFrame(rows)


def coordinate_quality(caract: pd.DataFrame) -> pd.DataFrame:
    """Flag invalid / suspicious GPS coordinates in the caracteristiques table."""
    out = caract[["Num_Acc", "dep", "lat", "long"]].copy()
    out["lat_f"] = parse_french_float(out["lat"])
    out["long_f"] = parse_french_float(out["long"])
    out["invalid_range"] = ~out["lat_f"].between(-90, 90) | ~out["long_f"].between(-180, 180)
    out["zero_zero"] = (out["lat_f"] == 0) & (out["long_f"] == 0)
    out["missing"] = out["lat_f"].isna() | out["long_f"].isna()
    return out


def age_quality(usagers: pd.DataFrame, caract: pd.DataFrame) -> pd.DataFrame:
    """Compute age at accident time (an - an_nais) and flag implausible values."""
    merged = usagers[["Num_Acc", "id_usager", "an_nais"]].merge(
        caract[["Num_Acc", "an"]], on="Num_Acc", how="left")
    merged["an"] = pd.to_numeric(merged["an"], errors="coerce")
    merged["an_nais"] = pd.to_numeric(merged["an_nais"], errors="coerce")
    merged["age"] = merged["an"] - merged["an_nais"]
    merged["missing_birth_year"] = merged["an_nais"].isna()
    merged["negative_age"] = merged["age"] < 0
    merged["implausible_age"] = merged["age"] > 110
    return merged


def referential_integrity_report(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Check foreign-key coverage between tables that should share Num_Acc / id_vehicule."""
    caract, lieux, usagers, vehicules = dfs["caract"], dfs["lieux"], dfs["usagers"], dfs["vehicules"]
    rows = [
        {"check": "lieux.Num_Acc not in caract", "n_broken": int((~lieux.Num_Acc.isin(caract.Num_Acc)).sum())},
        {"check": "usagers.Num_Acc not in caract", "n_broken": int((~usagers.Num_Acc.isin(caract.Num_Acc)).sum())},
        {"check": "vehicules.Num_Acc not in caract", "n_broken": int((~vehicules.Num_Acc.isin(caract.Num_Acc)).sum())},
        {"check": "usagers.id_vehicule not in vehicules (pedestrians expected here)",
         "n_broken": int((~usagers.id_vehicule.isin(vehicules.id_vehicule)).sum())},
        {"check": "vehicules.id_vehicule never referenced by any usager (orphan vehicle)",
         "n_broken": int((~vehicules.id_vehicule.isin(usagers.id_vehicule)).sum())},
    ]
    return pd.DataFrame(rows)


def build_integrated_table(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Data-integration step: join the 4 tables into one person-level flat
    table (usagers as the grain, enriched with vehicule, accident and location
    attributes). This is the integration layer feeding the Part-2 Gold model.
    """
    caract, lieux, usagers, vehicules = dfs["caract"], dfs["lieux"], dfs["usagers"], dfs["vehicules"]

    lieux_first = lieux.drop_duplicates(subset="Num_Acc", keep="first")

    integrated = (
        usagers
        .merge(vehicules, on=["Num_Acc", "id_vehicule", "num_veh"], how="left", suffixes=("", "_veh"))
        .merge(caract, on="Num_Acc", how="left", suffixes=("", "_acc"))
        .merge(lieux_first, on="Num_Acc", how="left", suffixes=("", "_lieu"))
    )
    return integrated
