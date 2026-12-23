"""Verify a release tree, its scientific headline values, and its file formats."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
import pymupdf

from build_manuscript_and_si import BODY_WIDTH, STEMS, require_clean, verify_citations, verify_pdf

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "SHA256SUMS.txt"
TABLE_NAMES = set("""M1_analytical_phase_boundaries.csv
M1_prop2_cliff_and_tolerance_curves.csv
M1_prop4_abstention_frontier.csv
M1_proposition_checks.json
M2_water_detrended_router_cv.csv
M2_water_placebo_balance_comparison.csv
M2_water_router_summary.csv
M2_water_scale_trap_and_hangzhou_summary.csv
M2_water_trend_diagnostics_180dams.csv
M2_within_dam_cross_contract_contrasts.csv
M3_global_loso57_alignment.csv
M3_global_loso57_source_strata.csv
M3_global_loso57_summary.csv
M3_global_loso57_transfer.csv
M3_global_loso57_voi.csv
M3_neon_dedup_vs_pseudorep.csv
M3_neon_dense660_simultaneous_tests.csv
M3_neon_focal16_cells.csv
M3_neon_focal16_simultaneous_tests.csv
M3_neon_index_correlation.csv
M3_neon_phase_grid_continuous.csv
M3_neon_phase_sensitivities.csv
M3_neon_phase_summary.json
M3_neon_replication_controls.csv
M3_neon_sampling_by_site.csv
M3_neon_site_loss_slopes.csv
M3_neon_site_reproduction.csv
M3_neon_spatial_swath_sensitivity.csv
M3_neon_switching_curves.csv
M4_abstention_value_decomposition.csv
M4_all_revenue_vs_tail_risk.csv
M4_conformal_s3_pareto_frontier.csv
M4_flux395_abstention_router_summary.csv
M4_flux395_block_decisions.csv
M4_fold_calibration.csv
M4_matched_population_contract_decomposition.csv
M4_nested_cpu_refit_comparison.csv
M4_nested_cpu_regime_voi.csv
M4_smallholder_pooling_verified.csv""".splitlines())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def files():
    return {p.relative_to(ROOT).as_posix(): p for p in ROOT.rglob("*")
            if p.is_file() and p != ROOT / MANIFEST}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_manifest(inventory):
    expected = {}
    manifest = (ROOT / MANIFEST).read_text(encoding="utf-8")
    require_clean(manifest, MANIFEST)
    for line in manifest.splitlines():
        checksum, name = line.split("  ", 1)
        require(re.fullmatch(r"[a-f0-9]{64}", checksum) and name not in expected,
                "Invalid or repeated checksum entry")
        expected[name] = checksum
    require(expected.keys() == inventory.keys(), "Manifest and release inventory differ")
    for name, path in inventory.items():
        require(digest(path) == expected[name], f"Checksum mismatch in {name}")
    return len(inventory)


def scan_value(value, origin):
    if isinstance(value, bytes):
        for encoding in ("utf-8", "utf-16-le", "utf-16-be"):
            require_clean(value.decode(encoding, errors="replace"), origin)
    elif isinstance(value, str):
        require_clean(value, origin)
    elif isinstance(value, dict):
        for key, item in value.items():
            scan_value(key, origin)
            scan_value(item, origin)
    elif isinstance(value, (list, tuple)):
        for item in value:
            scan_value(item, origin)


def scan_parquet(path, name):
    with pq.ParquetFile(path) as parquet:
        require_clean(str(parquet.schema_arrow), name)
        scan_value(parquet.metadata.metadata, name)
        scan_value(parquet.metadata.created_by, name)
        for field in parquet.schema_arrow:
            scan_value(field.metadata, name)
        for i in range(parquet.num_row_groups):
            row_group = parquet.metadata.row_group(i)
            for j in range(row_group.num_columns):
                column = row_group.column(j)
                scan_value(column.path_in_schema, name)
                scan_value(column.file_path, name)
                stats = column.statistics
                if stats and stats.has_min_max:
                    scan_value(stats.min, name)
                    scan_value(stats.max, name)
        fields = [field.name for field in parquet.schema_arrow
                  if not (pa.types.is_primitive(field.type) or pa.types.is_decimal(field.type))]
        if fields:
            for batch in parquet.iter_batches(columns=fields):
                scan_value(batch.to_pydict(), name)


def scan(path, name):
    suffix = path.suffix.lower()
    require_clean(name, name)
    if suffix == ".pdf":
        with pymupdf.open(path) as pdf:
            require_clean(str(pdf.metadata), name)
            for page in pdf:
                require_clean(page.get_text(), name, rendered=True)
    elif suffix in (".docx", ".pptx"):
        with ZipFile(path) as archive:
            require(archive.testzip() is None, f"Damaged office document: {name}")
            for member in archive.namelist():
                if member.endswith((".xml", ".rels")):
                    xml = archive.read(member).decode("utf-8-sig")
                    require_clean(xml, name)
                    root = ElementTree.fromstring(xml)
                    for paragraph in root.iter():
                        if paragraph.tag.endswith("}p"):
                            require_clean("".join(n.text or "" for n in paragraph.iter()
                                                  if n.tag.endswith("}t")), name, rendered=True)
    elif suffix == ".parquet":
        scan_parquet(path, name)
    elif suffix == ".npz":
        with ZipFile(path) as container:
            scan_value(container.comment, name)
            for member in container.infolist():
                scan_value((member.filename, member.comment, member.extra), name)
        with np.load(path, allow_pickle=False) as arrays:
            for key in arrays.files:
                scan_value(key, name)
                array = arrays[key]
                if array.dtype.kind in "SU":
                    scan_value(array.ravel().tolist(), name)
    elif suffix == ".png":
        with Image.open(path) as image:
            for value in image.info.values():
                if isinstance(value, str):
                    require_clean(value, name)
    elif name == "audit/m4_matched_block_losses.csv.gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                require_clean(line, name)
    else:
        require_clean(path.read_text(encoding="utf-8-sig"), name)


def verify_tables():
    paths = sorted((ROOT / "tables").iterdir())
    require({path.name for path in paths} == TABLE_NAMES, "Audited table inventory differs")
    tables = {}
    for path in paths:
        if path.suffix == ".json":
            def invalid(value):
                raise ValueError(f"{path.name}: nonfinite value {value}")
            table = json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=invalid)
            require(isinstance(table, (dict, list)) and table, f"Empty table: {path.name}")
        else:
            require(path.suffix == ".csv", f"Unexpected table format: {path.name}")
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = csv.reader(stream, strict=True)
                header = next(rows)
                require(len(header) == len(set(header)) and all(header), f"Invalid header: {path.name}")
                require(all(len(row) == len(header) and all(cell.strip() for cell in row)
                            for row in rows), f"Invalid row: {path.name}")
            table = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
            require(not table.empty and table.select_dtypes("number").map(math.isfinite).all().all(),
                    f"Empty or nonfinite table: {path.name}")
        tables[path.stem] = table

    def single(table, query):
        result = tables[table].query(query)
        require(len(result) == 1, f"Expected one matching row in {table}")
        return result.iloc[0]

    paired = single("M2_within_dam_cross_contract_contrasts",
                    "cohort == 'all' and first == 'W4' and second == 'W5' and "
                    "from_contract == 'R_W1' and to_contract == 'R_W3'")
    placebo = single("M2_water_placebo_balance_comparison", "metric == 'fractional_OLS'")
    dams = tables["M2_water_trend_diagnostics_180dams"]
    require(len(dams) == paired.N == placebo.N == 180 and paired.pair_switch_N == 177
            and paired.full_menu_exact_ab_transition_count == 163,
            "Water cohort or reversal count differs")
    require(abs(paired.pair_switch_fraction - 177/180) <= 1e-12 and
            abs(placebo.omnibus_bonf2 - 0.8225) < 0.00005, "Water headline values differ")
    water = tables["M2_water_router_summary"]
    require(water.decisions.sum() == 2160 and (water.drifted == 0).all(), "Water label drift")
    theory = tables["M1_proposition_checks"]
    require((theory["P1"]["individual_pair_reversals_without_menu_switch"],
             theory["P1"]["pair_reversals"]) == (500, 6050), "P1 counts differ")
    require((theory["P2"]["tolerance_negative_payoff_count"],
             theory["P2"]["tolerance_grid_total"]) == (48, 88), "P2 counts differ")

    neon = tables["M3_neon_dedup_vs_pseudorep"].query(
        "sample == 'unique' and design == 'SRS_strip'")
    winners = neon.loc[(neon["rank"] == 1) & neon.regime.isin(("R_N1", "R_N2", "R_N3"))]
    require((neon.physical_plots == 804).all() and winners.regime.nunique() == len(winners) == 3
            and (winners.tier == "M4").all(), "NEON deduplication or winners differ")
    phase = tables["M3_neon_phase_grid_continuous"]
    dense = tables["M3_neon_phase_summary"]["families"]["dense660"]
    require(len(phase) == 660 and not phase.all_pairs_confirmed.any() and
            not phase.classification.str.contains("FWER95", case=False).any() and
            dense["counts"] == {"No_Reversal": 395, "Reversal_Unresolved": 259,
                                "Reversal_Pointwise_Only": 6}, "NEON familywise result differs")

    global_results = tables["M4_nested_cpu_refit_comparison"]
    p4 = single("M4_nested_cpu_refit_comparison", "model == 'P4' and accounting == 'issued'")
    decisions = tables["M4_flux395_block_decisions"]
    require(len(decisions) == 7110 and
            (decisions.groupby(["model", "accounting"]).block.nunique() == 395).all() and
            p4.blocks == 395 and (global_results.max_abs_label_flip_drift == 0).all(),
            "Global block count or label drift differs")
    require(abs(p4.F4_points_gain - 4.612) < 0.0005, "Global router gain differs")
    gains = {}
    for mode, expected in (("issued", (-0.227, 4.612)), ("signed", (0.191, 2.450))):
        values = []
        for router in ("Legacy_Forced_Entry", "Router_With_Abstain"):
            row = single("M4_flux395_abstention_router_summary",
                         f"model == 'P4' and accounting == '{mode}' and stratum == 'all' and "
                         f"regime == 'joint' and unit == 'points' and comparator == 'F4' and router == '{router}'")
            values.append(round(float(row.gain), 3))
        require(tuple(values) == expected, f"Within-accounting router gains differ for {mode}")
        gains[mode] = values
    receipt = json.loads((ROOT / "audit/m4_receipt.json").read_text(encoding="utf-8"))
    drift = receipt["nested"]["max_abs_permuted_prediction_drift"]
    require(drift == 0.0 and len(receipt["nested"]["exclusion_sets"]) == 15 and
            all(row["max_abs_prediction_drift"] == drift
                for row in receipt["nested"]["exclusion_sets"]), "Nested prediction drift differs")
    require(len(tables["M4_all_revenue_vs_tail_risk"]) == 138 and
            len(tables["M4_matched_population_contract_decomposition"]) == 42,
            "M4 revenue or matched-population inventory differs")
    tail = 100 * (p4.full_issued_CVaR95 / p4.raw_issued_CVaR95 - 1)
    require(abs(tail - (-88.3)) < 0.05, "Global tail CVaR95 reduction differs")
    return {"tables": len(paths), "dams": 180, "water_full_menu": "163/180",
            "water_pairwise": "177/180", "P1": "500/6050", "P2": "48/88",
            "within_accounting_router_gains": gains, "nested_prediction_drift": drift,
            "m4_revenue_tail_rows": 138, "m4_matched_population_rows": 42,
            "water_placebo_p": round(float(placebo.omnibus_bonf2), 4),
            "neon_unique_plots": 804, "neon_winners": ["M4"] * 3,
            "neon_fwer95": "0/660", "global_blocks": 395,
            "global_router_gain_points": round(float(p4.F4_points_gain), 3),
            "global_tail_cvar95_change_pct": round(tail, 1), "label_flip_drift": 0}


def verify_assets():
    figures = ROOT / "figure_candidates"
    decks = ROOT / "editable_pptx"
    require((figures / "STYLE_PROVENANCE.md").is_file(), "Missing figure provenance")
    for number in range(1, 5):
        for variant in "ABC":
            candidates = list(figures.glob(f"Fig{number}_*_Variant_{variant}.pdf"))
            require(len(candidates) == 1, f"Missing or duplicate figure {number} variant {variant}")
            pdf_path = candidates[0]
            with pymupdf.open(pdf_path) as document:
                page = document[0]
                require(len(document) == 1 and abs(page.rect.width - BODY_WIDTH) <= 0.001
                        and not page.get_images() and not page.get_image_info(),
                        f"Figure size or vector check failed in {pdf_path.name}")
                require(page.get_fonts() and all(document.extract_font(font[0])[1] == "ttf"
                        and document.extract_font(font[0])[3] for font in page.get_fonts()),
                        f"Figure fonts are missing in {pdf_path.name}")
                expected_height = page.rect.height * 600 / 72
            with Image.open(pdf_path.with_suffix(".png")) as png:
                require(png.format == "PNG" and png.mode == "RGB" and
                        all(abs(dpi - 600) < 0.02 for dpi in png.info.get("dpi", (0, 0))) and
                        abs(png.width - BODY_WIDTH * 600 / 72) <= 1 and
                        abs(png.height - expected_height) <= 1, f"Invalid preview for {pdf_path.name}")
                png.verify()
            with ZipFile(decks / f"{pdf_path.stem}_editable_theme.pptx") as deck:
                slide = ElementTree.fromstring(deck.read("ppt/slides/slide1.xml"))
                require(slide.findall(".//{*}custGeom") and slide.findall(".//{*}schemeClr") and
                        slide.findall(".//{*}t") and not slide.findall(".//{*}pic") and
                        not any(n.startswith("ppt/media/") for n in deck.namelist()),
                        f"Expected a native theme-bound deck for {pdf_path.name}")
    require(len(list(figures.glob("*.pdf"))) == len(list(figures.glob("*.png"))) ==
            len(list(decks.glob("*.pptx"))) == 12, "Unexpected figure or deck count")
    manuscript = ROOT / "manuscript"
    expected = {f"{stem}.{suffix}" for stem in STEMS for suffix in ("md", "docx", "pdf", "tex")}
    require({p.name for p in manuscript.iterdir()} == expected | {"references.bib"},
            "Incorrect manuscript inventory")
    for stem in STEMS:
        verify_pdf(manuscript / f"{stem}.pdf")
    verify_citations((manuscript / "Main_Manuscript.tex").read_text(encoding="utf-8"),
                     (manuscript / "references.bib").read_text(encoding="utf-8"))
    return {"figure_pdfs": 12, "figure_pngs": 12, "editable_pptx": 12, "manuscript_files": 9}


def publication_text(path):
    """Read body text and preserve table rows where the format exposes them."""
    if path.suffix == ".pdf":
        with pymupdf.open(path) as document:
            pages = [page.get_text() for page in document]
        table = next((page for page in pages if "Table 4. Global 395-block" in page), "")
        rows = re.split(r"(?=^(?:Frozen P4|Nested HGBR|Nested Ridge)\s*\()", table, flags=re.M)
        return "\n".join(pages), rows
    if path.suffix == ".docx":
        with ZipFile(path) as document:
            body = ElementTree.fromstring(document.read("word/document.xml"))

        def paragraph_text(paragraph):
            return "".join(node.text or "" for node in paragraph.findall(".//{*}t"))

        text = "\n".join(map(paragraph_text, body.findall(".//{*}p")))
        rows = [" | ".join(map(paragraph_text, row.findall(".//{*}p")))
                for row in body.findall(".//{*}tr")]
        return text, rows
    text = path.read_text("utf-8-sig")
    return text, text.splitlines()


def verify_manuscript_claims():
    def table(stem):
        return pd.read_csv(ROOT / "tables" / (stem + ".csv"), float_precision="round_trip")

    water = table("M2_within_dam_cross_contract_contrasts").query(
        "cohort=='storage_complete' and first=='W4' and second=='W5' "
        "and from_contract=='R_W1' and to_contract=='R_W3'").iloc[0]
    storage = (f"{water.full_menu_exact_ab_transition_count}/{water.N}",
               f"{water.full_menu_exact_ab_transition_pct:.1f}%")
    require(storage == ("101/110", "91.8%"), "Storage-complete transition changed")

    frontier = table("M4_conformal_s3_pareto_frontier").query(
        "portfolio=='F4' and scheme=='Conformal_S3' and tail=='training_M90'")
    frontier = frontier.assign(multiplier=pd.to_numeric(frontier.multiplier))

    def buffer_endpoints(model):
        rows = frontier.loc[frontier.model == model].set_index("multiplier")
        require(rows.index.is_unique, f"Duplicate F4 conformal multipliers for {model}")
        return rows.loc[[0.0, 1.0]]

    issued_claims = {}
    for model, expected in (
        ("P4", ("51.59%", "2.49%")),
        ("Nested_HGBR", ("52.40%", "2.26%")),
        ("Nested_Ridge", ("50.96%", "4.69%")),
    ):
        rates = tuple(f"{value:.2f}%" for value in buffer_endpoints(model).issued_trig_pct)
        require(rates == expected, f"Issued {model} trigger-rate endpoints changed")
        issued_claims[model] = "→".join(rates)

    signed = buffer_endpoints("P4")
    signed_claim = tuple(f"{v:.2f}%" for v in signed.default_pct) + tuple(
        f"${v:,.2f}" for v in signed.signed_clawback_CVaR95)
    require(signed_claim == ("72.03%", "62.94%", "$1,360.72", "$1,251.60"),
            "Signed P4 tail-risk row changed")

    matched = table("M4_matched_population_contract_decomposition").query(
        "model=='Nested_Ridge' and area_ha==10000 and accounting=='issued'")
    ridge = matched.query("rule=='ART_TREES_pooled' and buffer=='Unbuffered'").set_index(
        "population").loc[["positive_sinks_375", "all_blocks_395"]]
    require((ridge.winner == "F2").all() and (ridge.runner_up == "F3").all()
            and (ridge.F2_ENGS > ridge.F3_ENGS).all(), "Matched unbuffered Ridge ranking changed")
    conformal = matched.query("population=='all_blocks_395' and buffer=='Conformal_S3_lam1'").iloc[0]
    require((conformal.winner, conformal.runner_up, conformal.F0_ENGS) == ("F0", "F2", 0.0),
            "Matched full-conformal Ridge ranking changed")
    ridge_claim = tuple(f"{v:.4f}" for v in ridge.F2_ENGS)
    margins = tuple(f"{v:.4f}".replace("-", "−") for v in (conformal.F2_ENGS, conformal.F4_ENGS))
    require(ridge_claim == ("27.9212", "26.8448") and margins == ("−0.0500", "−0.0850"),
            "Matched Ridge ENGS values changed")

    phase = table("M3_neon_phase_grid_continuous")
    p = phase.loc[~phase.same, "all_pairs_max_p_RW"].min()
    confirmation = f"{phase.all_pairs_confirmed.sum()}/{len(phase)}"
    require((f"{p:.3f}", f"{p:.4f}", confirmation) == ("0.547", "0.5469", "0/660"),
            "Primary NEON confirmation changed")
    issued = table("M4_nested_cpu_refit_comparison").query("accounting=='issued'").set_index("model")
    reductions = tuple(f"{100*(1-issued.loc[m,'full_issued_CVaR95']/issued.loc[m,'raw_issued_CVaR95']):.1f}%"
                       for m in ("P4", "Nested_HGBR", "Nested_Ridge"))
    require(reductions == ("88.3%", "89.3%", "78.3%"), "Mortality-tail reductions changed")

    def normalize(text):
        text = re.sub(r"\$\\rightarrow\$|\\\(\\rightarrow\\\)", "→", text)
        text = text.replace(r"\rightarrow", "→").replace(r"\textbf", "")
        text = text.replace(r"\(-\)", "−")
        return re.sub(r"[\s`*{}\\]+", "", text).replace("−$", "−")

    def check(text, values, target):
        missing = [value for value in values if normalize(value) not in normalize(text)]
        require(not missing, f"Missing table values in {target}: {missing}")

    manuscript = ROOT / "manuscript"
    for stem in STEMS:
        for extension in ("md", "tex", "docx", "pdf"):
            path = manuscript / f"{stem}.{extension}"
            text, rows = publication_text(path)
            normalized = normalize(text)
            require("102/110" not in normalized, f"Stale storage count in {path.name}")
            if stem == "Main_Manuscript":
                check(text, (f"{storage[0]} ({storage[1]})", f"{p:.3f}", confirmation), path.name)
                table_rows = list(map(normalize, rows))
                for label, model in (("FrozenP4", "P4"), ("NestedHGBR", "Nested_HGBR"),
                                     ("NestedRidge", "Nested_Ridge")):
                    issued_rows = [row for row in table_rows if f"{label}(issued" in row]
                    require(len(issued_rows) == 1 and
                            re.findall(r"trig\s*([\d.]+%→[\d.]+%)", issued_rows[0]) ==
                            [issued_claims[model]],
                            f"Issued {model} Table 4 trigger-rate pair differs in {path.name}")
                signed_pairs = ("→".join(signed_claim[:2]), "→".join(signed_claim[2:]))
                require(any("FrozenP4(signed)" in row and all(pair in row for pair in signed_pairs)
                            for row in table_rows), f"Signed P4 Table 4 row differs in {path.name}")
                check(text, reductions, f"{path.name} body")
                abstract = re.split(r"(?i)Keywords|Introduction", text, maxsplit=1)[0]
                check(abstract, (reductions[2], reductions[1]), f"{path.name} abstract")
            else:
                check(text, (*ridge_claim, *margins, f"{p:.4f}", confirmation), path.name)
    return {"table_to_manuscript_formats_verified": 8,
            "table_4_formats_verified": 4, "issued_trigger_pairs": issued_claims}


def main():
    release = ROOT if (ROOT / MANIFEST).is_file() else ROOT / "zenodo_github_v1_0_0_ready"
    workspace = release != ROOT
    results = {"status": "PASS", "prohibited_terms": 0}
    simulator_name = "code/simulate_resopsus_settlement.py"
    simulator = ROOT / simulator_name
    require(simulator.is_file(), f"Missing {simulator_name}")
    scan(simulator, simulator_name)
    if workspace:
        require(simulator.read_bytes() == (release / simulator_name).read_bytes(),
                "Workspace and release simulator copies differ")
    manifest = json.loads((release / "EXTERNAL_INPUT_MANIFEST.json").read_text(encoding="utf-8"))
    twin_name = "inputs/water/tables/T_W4_hangzhou_twin_and_arbitration_risk.csv"
    twin_dois = [item.get("source_doi") for item in manifest["inputs"]
                 if item["logical_path"] == twin_name]
    require(twin_dois == ["10.5281/zenodo.25378971"], "Hangzhou arbitration twin DOI differs")
    results.update({"settlement_simulator_verified": True, "hangzhou_twin_source_doi": twin_dois[0]})
    if workspace:
        for path in (ROOT / "manuscript").iterdir():
            scan(path, path.relative_to(ROOT).as_posix())
    else:
        from common_config import verify_external_inputs

        inventory = files()
        results["matching_sha256"] = verify_manifest(inventory)
        for name, path in inventory.items():
            scan(path, name)
        results.update(verify_external_inputs())
    results.update(verify_tables())
    results.update(verify_assets())
    results.update(verify_manuscript_claims())
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
