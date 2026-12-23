# Ablation studies

Each study is its own folder with its own script and README. Studies run **one at a time**, starting from a plain baseline. Each study starts from the setting the previous one carried forward, and adds one kind of change.

**Main metric: Active-fire recall.** A missed fire is the dangerous error. Recall is always reported next to Active precision, mIoU and Dice, so a recall gain bought with false alarms shows up. Choices use validation scores only.

**Scoring rules for every study:**
- **Checkpoint:** each run keeps the checkpoint with the best validation Active recall, as long as Active precision is at least 0.3.
- **Two recalls:** pixel recall (how much of the fire is outlined) and frame recall (was the fire noticed).
- **Seeds:** each setting can be trained with several seeds (`studies.seeds` / `--seeds`), and tables show the mean ± spread.
- **Directions:** each study can run in both directions (`--split both`), with a separate record per held-out site.

See [`A1_baseline/README.md`](A1_baseline/README.md#how-the-runs-are-scored-and-chosen).

| Study | Folder | Status |
|---|---|---|
| A1 | [`A1_baseline/`](A1_baseline/README.md): vanilla RGB-only baseline, vanilla RGB + thermal (stacked), XoFTR matching pairs | **done** ([results](A1_baseline/results/RESULTS.md)); re-analysed with `reanalyse.py`, smoke-tested with `smoke_test.py` |
| A2 | [`A2_smoke_aware_fusion/`](A2_smoke_aware_fusion/README.md): RGB CLAHE, pooled XoFTR alignment, smoke/darkness/scale training, CMX with a smoke-supervised visibility gate (`cmx_vis`) | **done; claim not met** (gate ignored the smoke map; see [`PLAN_V3.md`](A2_smoke_aware_fusion/PLAN_V3.md)) |
| Phase 0 | `phase0_measure.py`: decoding rules, test-time scale, per-clip recall, where missed fire goes (no training) | **done**: low recall comes from the site change, label style and argmax decoding |
| A3 | [`A3_recall_recipe/`](A3_recall_recipe/README.md): class-weighted CE + focal-Tversky on Active, scale 0.4–1.4, 30 epochs, EMA | **done; helps** (validation recall +0.046 clean, +0.040 under smoke) |
| Thermal check | `phase2_thermal_check.py`: thermal-only model on a relative-heat channel | **done; continue** (validation AP 0.198 against a stop rule of 0.12) |
| A4 | [`A4_phase2_fusion/`](A4_phase2_fusion/README.md): heat thermal, modality dropout, thermal auxiliary loss, no thermal leak, smoke-aware gate, on the A3 recipe | **implemented and tested, not trained yet** |
| A5 | [`A5_warm_diversity/`](A5_warm_diversity/README.md): balanced Warm crops, varied RGB appearance, varied heat, on the A1 models | **implemented and tested, full-length runs pending** |

The plan behind A3 and A4 (causes of low recall, the literature, stop rules) is in [`RECALL_PLAN.md`](RECALL_PLAN.md).

Later studies are added one at a time, each in its own folder and commit, once the previous study's results have been checked.

Outputs go to `<results>/studies/<split>/` (`<split>` is the held-out site: `graminoid` or `canopy`):

| File | What it holds |
|---|---|
| `studies_state.json` | What each study ran and carried forward, for this held-out site |
| `<study folder>/comparison_table.md` and `.csv` | One comparison table per study |

The trained runs themselves stay in `<results>/<run name>/`. Run names contain the seed (`_s42_`) and end in a digest of the training settings, so an identical setting with the same seed is trained only once. Results from the first A1 run (before seeds and per-split folders) sit directly in `<results>/studies/` and are not read any more.

The shared code is in [`../wildfire/studies.py`](../wildfire/studies.py). The older one-shot ablation steps (`steps/10`–`17`) are unchanged and separate.
