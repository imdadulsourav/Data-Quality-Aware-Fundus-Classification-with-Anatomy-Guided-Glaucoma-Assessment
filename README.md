# Data-Quality-Aware Fundus Classification with Anatomy-Guided Glaucoma Assessment and Cross-Dataset Evaluation

Code, pre-registration and result tables for the paper

> I. H. Sourav, M. J. Miti, M. J. I. Mony. *Data-Quality-Aware Fundus Classification with Anatomy-Guided Glaucoma Assessment and Cross-Dataset Evaluation.* Submitted to *Computers in Biology and Medicine*.

The study trains nine-class fundus classifiers (ConvNeXt-Small, EfficientNetV2-Small, DenseNet-169; three seeds) on the
Faridpur colour-fundus collection after auditing it for duplicates and cross-label conflicts. It adds an anatomy-guided
glaucoma specialist (disc-centred crop, vessel map, disc/cup segmentation, cup-to-disc features) and evaluates the
**frozen** models on RFMiD and JSIEC and, in a pre-registered comparison, on REFUGE, with replication on G1020, ORIGA
and PAPILA.

---

## Repository layout

```
notebooks/                 the five Kaggle notebooks exactly as they were run (the record behind the reported numbers)
  01_v3_main_pipeline.ipynb              audit, segmenter, experts, specialist, fusion, RFMiD/JSIEC, seeds, label shift, selective prediction
  02_A_mechanism_ablation.ipynb          which specialist input carries the external gain (Table 8, Figure 5, Suppl. S7)
  03_B_confirmatory_preregistered.ipynb  the pre-registered REFUGE test and its replications (Suppl. S2)
  04_C_headline_reanalysis.ipynb         de-duplicated re-analysis, PAPILA by patient, operating points (Tables 3, 7; Figures 4, 7; Suppl. S1.5, S6)
  05_D_retfound_baseline.ipynb           RETFound fine-tuned on the same split; REFUGE = 800 labelled photographs (Section 4.5, Suppl. S9)

src/                       the same code, one file per phase, with the repeated cells written once
  common/                  Phases 0-10.3, shared by all five notebooks
  v3/                      Phases 10.4-14 (notebook 01 only)
  followup/                cells shared by notebooks 02-05 (state restore, guards, Phase 15.0 machinery)
  ablation_A/ confirmatory_B/ headline_C/ retfound_D/   the phases specific to each follow-up notebook
  pipelines.json           the order in which each notebook executes the files above

run.py                     runs any notebook's pipeline from src/ as a script (same code, same order, one namespace)
tools/verify_notebooks.py  checks that src/ reproduces every notebook's code cells exactly
preregistration/           the locked protocol of the confirmatory test and how to verify its hash
results/                   the result tables behind the paper and the supplement (CSV)
figures/                   scripts that redraw Figures 4-7 from results/ or from the saved model state
```

### Why there are both `notebooks/` and `src/`

All experiments were run as Kaggle notebooks. The four follow-up notebooks (02-05) each repeat the 52 cells of the main
pipeline so that they can rebuild the frozen state, and then add their own phases. `src/` holds that code once, split by
phase into readable files. Every code block in `src/` is a notebook cell copied **verbatim**; nothing was re-implemented,
so the numbers in the paper are the output of exactly this code. To confirm it, run

```bash
python tools/verify_notebooks.py
```

The script rebuilds each notebook's sequence of code cells from `src/` and compares it, character for character, with
`notebooks/`. The only difference is that the `!pip install` line is stored as a comment (the pins are in
`requirements.txt`).

```
v3  01_v3_main_pipeline.ipynb: 49 notebook code cells, 49 from src/ -> IDENTICAL
A   02_A_mechanism_ablation.ipynb: 43 notebook code cells, 43 from src/ -> IDENTICAL
B   03_B_confirmatory_preregistered.ipynb: 46 notebook code cells, 46 from src/ -> IDENTICAL
C   04_C_headline_reanalysis.ipynb: 45 notebook code cells, 45 from src/ -> IDENTICAL
D   05_D_retfound_baseline.ipynb: 51 notebook code cells, 51 from src/ -> IDENTICAL
```

The files in `src/` use the "percent" cell format (`# %%`), so they open as notebooks in VS Code, PyCharm or Jupytext.

---

## Where each result comes from

| Paper item | Code | Released table / script |
|---|---|---|
| Table 2 (training configuration); Suppl. S1.3-S1.4 (auxiliary losses) | `src/common/s01_config.py`, `s10_models_losses.py`, `s11_training.py` | - |
| Table 3 (external corpora, renamed copies removed); Suppl. S1.5 | `src/headline_C/c17_headline.py` | - |
| Table 4 (label mapping) | `src/common/s18_external_data.py` | written to `external/tables/label_mapping.csv` |
| Table 5 (duplicate and label-conflict audit) | `src/common/s07_dedup.py` | written to `tables/conflict_pairs.csv`, `conflict_class_losses.csv` |
| Table 6 (internal and external performance) | `src/common/s13_metrics.py`, `src/v3/r10_external_report.py`, `src/retfound_D/` | `results/supplementary_tables/main_dedup.csv`, `retfound_table.csv` |
| Table 7 (glaucoma-versus-normal contrasts) | `src/headline_C/c17_headline.py` | `results/supplementary_tables/contrasts_dedup.csv`, `seeds_dedup.csv` |
| Table 8, Figure 5 (mechanism ablation) | `src/ablation_A/a15_ablation.py` | `results/figure_data/mechanism_fixed_mix.csv`, `per_seed_all_methods.csv`; `figures/make_fig4_fig5_pub.py` |
| Figure 4 (forest plot) | `src/headline_C/c17_headline.py` | `results/figure_data/contrasts_dedup.csv`; `figures/make_fig4_fig5_pub.py` |
| Figure 6 (Grad-CAM) | - | `figures/gradcam_from_state.py` (reads the state tar written by notebook 02) |
| Figure 7 (ROC curves, operating points) | `src/headline_C/c17_headline.py` | `results/figure_data/per_image_scores.csv`, `operating_points.csv`; `figures/make_fig7_roc.py` |
| Suppl. S2 / Table S1 (pre-registration) | `src/confirmatory_B/b16_prereg.py` | `preregistration/PREREG_LOCK.json` |
| Suppl. S3 (disc/cup segmentation, Dice) | `src/common/s05_segmenter.py` | - |
| Suppl. S4 / Table S2 (per-class F1) | `src/v3/r10_external_report.py` | `rfmid_per_class_f1_ladder.csv`, `jsiec_per_class_f1_ladder.csv` |
| Suppl. S5 / Table S3 (seed variance) | `src/v3/r11_seeds.py` | `seed_variance_summary.csv` |
| Suppl. S6 / Table S4 (glaucoma replication) | `src/confirmatory_B/b16_confirmatory.py`, `src/headline_C/c17_headline.py` | `contrasts.csv`, `contrasts_dedup.csv` |
| Suppl. S7 / Table S5 (mix-weight sensitivity) | `src/ablation_A/a15_ablation.py` | `weight_sensitivity.csv` |
| Suppl. S8 / Table S6 (selective prediction) | `src/v3/r13_selective.py` | `selective_prediction_full.csv` (MSP, margin and negative-entropy scores), `selective_eaurc_prior_effect.csv` |
| Suppl. S9 / Table S7 (RETFound contrasts) | `src/retfound_D/d18_retfound.py` | `retfound_contrasts.csv` |

Unless a path says otherwise, the CSV files are in `results/supplementary_tables/`. Files described as "written to"
are produced in the output folder of a run.

Two settings reviewers often ask about:

* **AUC.** Multi-class AUC is the macro-average of one-vs-rest AUCs computed from the softmax probabilities
  (`roc_auc_score(y, p, multi_class="ovr", average="macro")`, `src/common/s13_metrics.py`); on the external corpora it
  is averaged over the classes present in the corpus. Glaucoma-versus-normal AUC uses the score P(G) / (P(G) + P(H)).
* **Margin loss pairs.** `build_confuser_mask` (`src/common/s10_models_losses.py`) takes the validation confusion
  matrix at the end of the frozen-backbone phase, row-normalises it, scores each class pair by rec[i, j] + rec[j, i]
  and keeps the top four (`n_confusable_pairs = 4` in `CONFIG`).

---

## Running the code

### Order

```
01 main pipeline (~6 h on a T4)  ->  writes the v3 state (checkpoints, logits, frozen bundle, image cache)
    |-> 02 mechanism ablation     restores the state; trains 15 specialist variants (~2.5 h)
    |-> 03 confirmatory test      restores the state; refuses to retrain anything
    |-> 04 headline re-analysis   restores the state
    '-> 05 RETFound baseline      restores the state; fine-tunes ViT-L/16 (~1-2 h)
```

Notebooks 02-05 find the state automatically when the output of notebook 01 (or the `v3_state.tar` that notebook 02
writes) is attached; `FUNDUS_V3_STATE` points at it explicitly.

### On Kaggle (as in the paper)

Import the notebook, attach the datasets listed below, choose a GPU (T4) with internet on, and use *Save & Run All*.
The default paths in `CONFIG` are the Kaggle dataset paths used for the paper.

### Locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export FUNDUS_DATA_DIR="/data/faridpur/Original Dataset"
export FUNDUS_SEG_ROOT=/data/drishti-gs
export FUNDUS_RFMID_ROOT="/data/rfmid/A. RFMiD_All_Classes_Dataset"
export FUNDUS_JSIEC_ROOT=/data/jsiec/1000images
export FUNDUS_SAVE_DIR=$PWD/work/fundus_v3 FUNDUS_CACHE_DIR=$PWD/work/cache_v3 FUNDUS_OUT_DIR=$PWD/work

python run.py --list            # the steps of every pipeline
python run.py v3                # notebook 01
python run.py B                 # notebook 03 (needs the state written by `run.py v3`)
```

The glaucoma corpora are found with `FUNDUS_REFUGE_ROOT`, `FUNDUS_G1020_ROOT`, `FUNDUS_ORIGA_ROOT` and
`FUNDUS_PAPILA_ROOT`. `FUNDUS_SMOKE=1` shrinks every model, image size, epoch count and bootstrap so a pipeline runs
end to end in minutes, which checks that every path resolves before a full run (`FUNDUS_SMOKE_PRETRAINED=0` also skips
the ImageNet downloads). `--until <step>` and `--from <step>` run part of a pipeline. Notebook 05 needs a Hugging Face
token (`HF_TOKEN`) with access to `YukunZhou/RETFound_mae_natureCFP`.

### Figures from the released tables, without retraining

```bash
python figures/make_fig4_fig5_pub.py --dir results/figure_data --out out/
python figures/make_fig7_roc.py --scores results/figure_data/per_image_scores.csv \
                                --ops results/figure_data/operating_points.csv --out out/fig7_roc
```

---

## Data

The images are not redistributed here; each dataset has its own terms (paper, Section 3.8).

| Role | Dataset | Copy used |
|---|---|---|
| Development (nine classes) | Faridpur eye-disease collection, Sharmin et al., *Data in Brief* 57:110979 (2024), CC BY 4.0 | Kaggle `saadrafi81/eye-disease` |
| Disc/cup segmenter | Drishti-GS (MIP group, IIIT Hyderabad; academic use) | Kaggle `lokeshsaipureddi/drishtigs-retina-dataset-for-onh-segmentation` |
| External, multi-disease | RFMiD v1, CC BY 4.0 | Kaggle `saadrafi81/rfmid-retinal-colour-fundus` |
| External, multi-disease | JSIEC 1,000-image subset, ODbL | Kaggle `linchundan/fundusimage1000` |
| Pre-registered primary | REFUGE | Kaggle `arnavjain1/glaucoma-datasets` |
| Replication | G1020, ORIGA | Kaggle `arnavjain1/glaucoma-datasets` |
| Replication | PAPILA (data on figshare) | Kaggle `orvile/papila-retinal-fundus-images` |

The protocol expected the 1,200 REFUGE challenge images. The Kaggle copy carries labels only for the training and
validation parts, so the analysed set is those 800 labelled photographs (80 glaucoma), a deviation reported in
Section 3.6 of the paper.

---

## Pre-registration

The confirmatory comparison (fixed 50/50 anatomy mix versus equal soft vote, balanced accuracy on REFUGE, success if the
lower bound of the 95% paired bootstrap interval is above 0) was fixed before any confirmatory image was read. The
protocol is in `preregistration/PREREG_LOCK.json` (locked 2026-10-26 05:38 UTC). Its SHA-256 is

```
96c235010e5fbb58df52a5f61c77bce32b0f00f90a315f9831c153c2e32a2bf5
```

and notebook 03 stops if the protocol in its Phase 16.0 cell does not hash to this value. `preregistration/README.md`
shows how to check the hash.

---

## Environment and checks

Python 3 with PyTorch (the paper's runs used PyTorch 2.10 on Kaggle with an NVIDIA Tesla T4), `timm==0.9.2` and
`huggingface-hub==0.23.4`. The two pins matter: newer `huggingface-hub` releases break `timm` 0.9.2. See
`requirements.txt`.

Checked for this release:

* `tools/verify_notebooks.py`: `src/` matches all five notebooks, cell for cell.
* `FUNDUS_SMOKE=1 python run.py v3` on a small synthetic image set (CPU): Phases 0-13 ran through `run.py` (segmenter,
  ingest, audit, split, training of the experts and the specialist for two seeds, fusion, metrics, frozen bundle, seed
  analysis, label shift, selective prediction). Without RFMiD and JSIEC the final report step (Phase 14) stops, because
  it reads their tables.
* The figure scripts redraw Figures 4, 5 and 7 from `results/`.

The full experiments were not re-run for this release; the reported numbers come from the Kaggle runs of the notebooks.

---

## Citation

See `CITATION.cff`.

## License

Code: MIT (see `LICENSE`). The datasets keep their own licences (see the Data table).
