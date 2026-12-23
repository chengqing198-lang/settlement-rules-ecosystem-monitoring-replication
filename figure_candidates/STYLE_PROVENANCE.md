# Figure Style Provenance & Human-First Selection Record

**Aesthetic Winner Selection:** `DEFERRED_TO_HUMAN` (strictly NO machine scoring or autonomous winner selection; all three publication-native variants `A`, `B`, and `C` for each of Figures 1–4 are retained cleanly at exact `159.20 mm` ISO A4 print width for author selection, including per-figure mix-and-match).

## Mined Open-License Replication Visual Grammars

1. **Variant A — Econometrics / JEEM–PNAS Minimalist**
   - *Provenance inspirations*: Open-license forest/econometric dot-whisker layouts (`LSYS/forestplot`, MIT; `graebnerc/DegrowthTwinProblem`, MIT).
   - *Palette (Okabe–Ito / high-contrast archival)*: `#1E242B`, `#2D6B82`, `#990000`, `#656565`, `#B07D2B` on `#FFFFFF`.
   - *Visual grammar*: Open/filled crisp markers (`o`, `s`, `D`), horizontal dot-whisker 95% intervals, `(a)/(b)/(c)` panel tags, zero vertical grids, ultra-clean white canvas.

2. **Variant B — Nature Sustainability Editorial Precision**
   - *Provenance inspirations*: *Nature*-family direct-labeled multi-panel editorial plates (`steffelbauer/swm_sdtw`, MIT; Crameri perceptually uniform color sets).
   - *Palette*: `#2D4696`, `#E05A37`, `#3A82AD`, `#A88625`, `#5B6470` on `#FFFFFF`.
   - *Visual grammar*: Bold lowercase `a, b, c` left-aligned panel tags, shaded 95% confidence ribbons (`alpha = 0.18`), vertical-stem/lollipop contrasts, direct inline curve labels.

3. **Variant C — WRR / MEE / NCC Multi-Scale Classic**
   - *Provenance inspirations*: Hydrological & Earth-system multi-scale plates (`steffelbauer/swm_sdtw`, MIT; Crameri batlow/roma-compatible distinct hue set).
   - *Palette*: `#0B1C71`, `#1E7A66`, `#9F001D`, `#AD8300`, `#545454` on `#FFFFFF`.
   - *Visual grammar*: Subtle `#F4F5F7` panel header bands (zero dark frames), distinct marker geometries with white inner strokes, tabular-aligned numeric callouts, crisp zero/threshold rules.

## Objective Technical Hygiene (All 12 Candidate Figures)

- **Physical width**: Exact `159.20 mm` (ISO A4 `210 mm - 2 × 25.4 mm` printable column width; zero `bbox_inches="tight"` distortion).
- **Typography**: 100% TrueType embedded **Times New Roman** (`pdf.fonttype = 42`, `mathtext.fontset = "stix"`), zero Type-3 fonts, physical minimum text size $\ge 7.5\text{ pt}$ (hard floor `6.5 pt`).
- **Vector fidelity**: `--pure-vector` (`0` embedded raster images across all 12 PDFs); accompanying 600-DPI RGB PNG previews and 12 native full-vector theme-bound editable `.pptx` decks (`editable_pptx/`).
- **Automated compliance**: All 12 individual PDFs (`Fig1..Fig4` × `A, B, C`) and all three 4-figure strict series checks (`series_4figs_Variant_A/B/C.json`) returned **`PASS` (`0 errors / 0 warnings`)** under `rg-audit fig-audit`.
- **Numerical fidelity**: All plotted estimates, intervals, switching loci, and test statistics are read directly from audited CSV/JSON outputs in `tables/` (`M1_*`–`M4_*`). Figure 3a computes switching prices for the single-archive and duplicated-row frames directly from the shared fee difference and linear loss slope verified against the three published switching prices; Figure 4b explicitly notes `375` positive-sink blocks for $R_{F1}$ and $R_{F2}$ versus all `395` blocks for $R_{F3} + S_3$.

Figure 4a preserves within-accounting router comparisons. Figure 4b reports the bundled settlement ranking with its cohort sizes. The separate matched-population decomposition fixes the population within each comparison before varying area, the rule, the penalty, or the buffer.
