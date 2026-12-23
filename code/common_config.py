"""Shared paths, constants, SHA-256 verification, and locked figure style for Line 12 (Paper #8)."""
from __future__ import annotations
import hashlib
import json
import os
import sys
from pathlib import Path, PurePosixPath
from collections import Counter

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "audit"
CODE_DIR = ROOT / "code"
TABLES_DIR = ROOT / "tables"
FIG_CAND_DIR = ROOT / "figure_candidates"
PPTX_DIR = ROOT / "editable_pptx"
MANUSCRIPT_DIR = ROOT / "manuscript"
REPL_DIR = ROOT / "zenodo_github_v1_0_0_ready"

for _d in [AUDIT_DIR, CODE_DIR, TABLES_DIR, FIG_CAND_DIR, PPTX_DIR, MANUSCRIPT_DIR, AUDIT_DIR / "fig_audits"]:
    _d.mkdir(parents=True, exist_ok=True)

SEED = 20261221
BOOTSTRAP_B = 10000
BIOMASS_TO_CO2E = 0.47 * 44.0 / 12.0
ANNUAL_STOCK_CONV = BIOMASS_TO_CO2E * 0.15 / 5.0


# Locked series-wide figure style config (scientific-figure-pro v1.5.0)
FIGURE_STYLE = {
    "width_mm": 159.20,
    "font_family": "Times New Roman",
    "pdf_fonttype": 42,
    "mathtext_fontset": "stix",
    "tag_pt": 11.5,
    "title_pt": 10.0,
    "label_pt": 9.2,
    "tick_pt": 8.4,
    "annot_pt": 7.8,
    "spine_lw": 0.75,
    "grid_lw": 0.40,
    "data_lw": 1.35,
    "ink": "#1E242B",
    "spine_color": "#5C6670",
    "grid_color": "#DCE1E6",
    "variants": {
        "A": {
            "name": "Econometrics / JEEM-PNAS Minimalist",
            "palette_id": "C03-01 / C03-04",
            "strokes": ["#1E242B", "#2D6B82", "#990000", "#656565", "#B07D2B"],
            "fills": ["#D6DCE2", "#CBE2EA", "#F8D1CC", "#E2E4E6", "#F4E4C3"],
        },
        "B": {
            "name": "Nature Sustainability Editorial Precision",
            "palette_id": "C05-08",
            "strokes": ["#2D4696", "#E05A37", "#3A82AD", "#A88625", "#5B6470"],
            "fills": ["#D4DDF6", "#FCD6CA", "#CDE5F2", "#F4E5B8", "#E1E4E8"],
        },
        "C": {
            "name": "WRR / MEE / NCC Multi-Scale Classic",
            "palette_id": "C07-09",
            "strokes": ["#0B1C71", "#1E7A66", "#9F001D", "#AD8300", "#545454"],
            "fills": ["#CDD6F4", "#C9E8E0", "#F8CCD2", "#F7E5AE", "#DFDFE0"],
        },
    },
}


INPUT_CLASSES = {
    "bundled_in_archive": 28,
    "public_source_record": 180,
    "original_source_access_required": 3,
}
PUBLIC_RECORD = "10.5281/zenodo.6612040"
RESTRICTED = {
    "inputs/flux/data/gfb3_clean_intervals_2001_2024.parquet",
    "inputs/flux/data/gfb3_05deg_annual_cube_2001_2024.parquet",
    "inputs/flux/upstream_neural_weights",
}


def verify_external_inputs(*, include_public=False):
    """Verify bundled inputs and optionally the downloaded public daily files."""
    manifest = json.loads((ROOT / "EXTERNAL_INPUT_MANIFEST.json").read_text("utf-8"))
    records = manifest["inputs"]
    classes = Counter(item["availability"] for item in records)
    if classes != INPUT_CLASSES:
        raise ValueError(f"Unexpected input availability inventory: {dict(classes)}")
    release_hashes = dict(line.split("  ", 1)[::-1] for line in
                          (ROOT / "SHA256SUMS.txt").read_text("utf-8").splitlines())
    seen = set()
    matched = Counter()
    for item in records:
        name = item["logical_path"]
        path = PurePosixPath(name)
        if (not path.parts or path.parts[0] != "inputs" or ".." in path.parts
                or path.as_posix() != name or name in seen or chr(92) in name or ":" in name):
            raise ValueError(f"Invalid input path: {name}")
        seen.add(name)
        group = item["availability"]
        checksum = item["sha256"]
        if group == "original_source_access_required":
            if name not in RESTRICTED or name in release_hashes:
                raise ValueError(f"Unexpected restricted input: {name}")
            continue
        if not isinstance(checksum, str) or len(checksum) != 64 or any(
                c not in "0123456789abcdef" for c in checksum):
            raise ValueError(f"Invalid SHA-256 for {name}")
        if group == "public_source_record":
            if (not name.startswith("inputs/resopsus/time_series_all/ResOpsUS_")
                    or path.suffix != ".csv" or item["source_doi"] != PUBLIC_RECORD
                    or name in release_hashes):
                raise ValueError(f"Unexpected ResOpsUS input: {name}")
            if not include_public:
                continue
        elif release_hashes.get(name) != checksum:
            raise ValueError(f"Release checksum missing or different for {name}")
        location = ROOT / path
        with location.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != checksum or location.stat().st_size != item["bytes"]:
            raise ValueError(f"Input checksum or size differs: {name}")
        matched[group] += 1
    return {"bundled_inputs_verified": matched["bundled_in_archive"],
            "public_daily_inputs_listed": classes["public_source_record"],
            "public_daily_inputs_verified": matched["public_source_record"],
            "restricted_inputs_listed": classes["original_source_access_required"]}


def verify_upstream_sha256(*, include_public=False):
    """Verify archive inputs against their release manifest."""
    return verify_external_inputs(include_public=include_public)


def input_path(key, default):
    """Resolve a read-only input from an environment variable or the input tree."""
    supplied = os.environ.get(key)
    return Path(supplied).expanduser().resolve() if supplied else ROOT / "inputs" / default
