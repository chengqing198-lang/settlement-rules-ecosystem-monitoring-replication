# Settlement rules govern optimal ecosystem monitoring purchases

Replication materials for *Settlement rules govern optimal ecosystem monitoring purchases*, release 1.0.0.

## Tier-1 Self-Contained Clean-Environment Verification & Full Offline Rebuild

Use the Python dependencies specified in `environment.yml`. Figure auditing and native PowerPoint export also require the `rg-audit` CLI installed in the Python environment, and the figures and manuscript use Times New Roman and Segoe UI Symbol. The release contains 28 bundled input files, 39 analysis tables, 12 vector figure PDFs, 12 PNGs at 600 DPI, 12 native editable PowerPoint decks, and nine manuscript files.

From the archive root, run both checks before rebuilding.

    python -B code/verify_replication.py
    python -B code/verify_m4.py

The first command verifies checksums and manuscript claims. The second reconstructs the 42 matched rankings across F0–F5 and their paired bootstrap intervals from `audit/m4_matched_block_losses.csv.gz`. It also recomputes the 138-row revenue and tail-risk merge and checks the recorded drift results.

Run the rebuild commands in a working copy. M1 regenerates theory tables, and M3 rebuilds all 19 NEON and 57-unit LOSO outputs from the bundled inputs. The figure builders read the analysis tables, and the manuscript builder reads the Markdown sources and embeds vector plates. On Windows, set `$env:PYTHONMALLOC = "malloc"` before starting the Figures 1 and 2 builder.

    python -B code/m1_theory_numerics.py
    python -B code/m3_neon_colocated_and_loso.py
    python -B code/make_figs_12.py
    python -B code/make_figs_34.py
    python -B code/build_manuscript_and_si.py --variants A,A,A,A

## Tier-2A Public ResOpsUS Daily Replay

Download `ResOpsUS 2.zip` (307,542,558 bytes, MD5 `d0684cbacf6196c246c73b858ab5b752`) from [ResOpsUS v2 on Zenodo](https://doi.org/10.5281/zenodo.6612040) under CC BY 4.0. Extract the 180 daily CSVs listed in the manifest into `inputs/resopsus/time_series_all/` in a working copy. The manifest lists each CSV filename, byte size, and SHA-256 digest.

`code/simulate_resopsus_settlement.py` uses the daily CSVs, the bundled dam splits, and the annual sensor cost schedule to reproduce the six-option settlement losses for all 180 dams. This command compares the 52,146 annual rows and 3,240 dam means in memory.

    python -B code/simulate_resopsus_settlement.py --verify-against-bundled

Run the following commands from the working-copy root to regenerate the settlement tables and all six M2 tables.

    python -B code/simulate_resopsus_settlement.py --out-dir inputs/water/tables
    python -B code/m2_water_detrended_voi.py

`code/m2_water_detrended_voi.py` uses the regenerated `dam_year.csv` and `dam_mean.csv` and computes training-period trend diagnostics from the daily CSVs. Add `--include-noisy` to the settlement output command to generate an additional 8,691 annual rows in `W2_noisy5_dam_year.csv`. The municipal watershed arbitration twin input is bundled and comes from the [delivery identifiability record](https://doi.org/10.5281/zenodo.25378971).

## Tier-2B Original-Source Raw-Plot Nested Refit

The raw-plot nested CPU refit requires only the two raw GFB3 Parquets and the bundled frozen neural out-of-fold predictions. Obtain both Parquets from the original source and place them under `inputs/flux/data/`. The [flux benchmark record](https://doi.org/10.5281/zenodo.25381900) supplies the benchmark provenance.

    python -B code/m4_flux_abstention_and_nested.py
    python -B code/verify_m4.py --raw-refit

## Upstream Neural Retraining

For fresh upstream neural retraining, `run_paper11_v1_4_0_unified_retrain.py` from the [flux benchmark record](https://doi.org/10.5281/zenodo.25381900) initializes new weights from random seeds using only the same two raw GFB3 Parquets. Pre-existing weight checkpoints are optional and are omitted from that record. They are needed only to resume a checkpoint or run frozen-checkpoint inference without retraining.

[The input manifest](EXTERNAL_INPUT_MANIFEST.json) records each logical path and its availability. The NEON inputs come from the [forest carbon replication record](https://doi.org/10.5281/zenodo.25380924).

| Default input path | Environment override |
| --- | --- |
| `inputs/water/tables` | `WATER_TABLES` |
| `inputs/resopsus/time_series_all` | `RESOPSUS_DAILY` |
| `inputs/funnel` | `FUNNEL_INPUTS` |
| `inputs/neon` | `NEON_INPUTS` |
| `inputs/neon/multiscale_smallholder_pooling.csv` | `POOLING_INPUT` |
| `inputs/flux/scenario` | `FLUX_SCENARIO` |
| `inputs/flux` | `FLUX_PROJECT` |
| `inputs/flux/results` | `FLUX_RESULTS` |
| `inputs/flux/oof` | `FLUX_OOF` |

## Licensing

Code is licensed under MIT. The release tables, figures, and documentation are licensed under CC BY 4.0. Source deposits retain their stated licenses.
