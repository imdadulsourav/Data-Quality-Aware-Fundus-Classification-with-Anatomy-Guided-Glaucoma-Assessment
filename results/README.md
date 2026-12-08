# Result tables

CSV files exported from the Kaggle runs of the notebooks. They are the tables behind the paper and the supplementary
material; the README at the top of the repository maps each file to its table or figure.

`supplementary_tables/`

| File | Content |
|---|---|
| `main_dedup.csv` | Glaucoma-versus-normal results per corpus and method after removal of renamed copies (sensitivity, specificity, balanced accuracy, AUC, open-set accuracy) |
| `contrasts_dedup.csv` | Paired, class-stratified bootstrap contrasts against the equal vote, de-duplicated corpora, with Holm adjustment |
| `contrasts.csv` | The same contrasts as first run (before removal of renamed copies) |
| `seeds_dedup.csv` | Gain in balanced accuracy per training seed |
| `seed_variance_summary.csv` | Internal accuracy and macro-F1 over the three seeds |
| `rfmid_per_class_f1_ladder.csv`, `jsiec_per_class_f1_ladder.csv` | Per-class F1 of every expert and combiner on the shared classes |
| `weight_sensitivity.csv` | Gain of the anatomy mix for mixing weights 0.25-1.0 |
| `selective_prediction_full.csv` | Selective prediction for every corpus, protocol, method, label-shift variant and confidence score (MSP, margin, negative entropy) |
| `selective_eaurc_prior_effect.csv` | Change in E-AURC after label-shift correction (BCTS + EM) |
| `retfound_table.csv`, `retfound_contrasts.csv` | RETFound baseline rows and paired contrasts |

`figure_data/` (inputs of the scripts in `figures/`)

| File | Content |
|---|---|
| `per_image_scores.csv` | Per-image glaucoma scores P(G)/(P(G)+P(H)) on REFUGE, G1020, ORIGA and PAPILA for every seed and method |
| `operating_points.csv` | Sensitivity and specificity at the pre-registered rule and at thresholds fixed on internal validation |
| `contrasts_dedup.csv` | As above (Figure 4) |
| `mechanism_fixed_mix.csv`, `per_seed_all_methods.csv` | Mechanism ablation, summary and per seed (Figure 5, Table 8) |
| `primary_contrast.csv` | The pre-registered primary contrast |

Image paths in `per_image_scores.csv` are the Kaggle input paths of the public datasets.
