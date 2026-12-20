# Ensemble deep learning model of lake temperature profiles

Code of the article *Integrating Process-Based Knowledge with Interpretable Ensemble Deep Learning for Lake Temperature Prediction in the Midwestern United States*. The model predicts the water temperature of a waterbody on one day at up to 47 depth layers from 0 to 70 m. It reads the 30-day meteorological sequence from NLDAS that ends on that day (seven variables), 13 static lake attributes from HydroLAKES and a 64-dimensional AlphaEarth satellite embedding of the watershed for that year. Four base models, one for each temporal encoder (LSTM, Transformer, CNN-LSTM and Attention-LSTM), are pretrained on temperatures simulated by the General Lake Model (GLM) and then fine-tuned on observed temperatures. A depth-wise ensemble combines the four predictions with one weight per encoder and depth layer. The code also computes nominal 90% prediction intervals, grouped SHAP values, gap-filled daily temperature profiles, the refits with and without the satellite embeddings and the alternative SHAP groupings, and exports the tables and computed numbers of the paper.

**Terms.** A *waterbody* is one `site_id` of the input files (a *site* in the code). A *lake object* is one HydroLAKES object (`Hylak_id`); several waterbodies can be mapped to one lake object. The lake objects are divided into four disjoint subsets (roles in the code): R for model development, S for ensemble selection, C for prediction-interval calibration and T for final evaluation.

## Contents

| Path | Contents |
|---|---|
| `Colab_Run.ipynb` | Runs the workflow and the export on Google Colab |
| `requirements.txt` | Package versions other than PyTorch |
| `lake_model/config.py` | Input and output paths, data dimensions and training settings |
| `lake_model/data/` | Reading of the inputs and construction of the samples |
| `lake_model/models/` | The four temporal encoders, the FiLM conditioning on the static lake attributes and satellite embeddings, the temperature decoder and the masked mean squared error |
| `lake_model/training/` | Training of one model and the hyperparameter optimization |
| `lake_model/experiment/` | Subsets, fits, ensemble selection, GLM sampling rates and the workflow |
| `lake_model/ensembles/` | Weighted combination of the four predictions |
| `lake_model/evaluation/` | Predictions for C and T, metrics, prediction intervals and the model-comparison figures |
| `lake_model/interpretability/` | Input correlations, grouped SHAP values and their figures |
| `lake_model/simulation/` | Daily temperature profiles for every waterbody and their figures |
| `lake_model/visualization/` | Study-area map and histograms (`us_states.geojson`: state outlines from Natural Earth, public domain) |
| `lake_model/sensitivity/` | Grouped SHAP values under three groupings of the inputs, and the refits with and without the satellite embeddings |
| `lake_model/checkpoints.py`, `io_utils.py`, `plot_style.py` | Loading of saved models, file writing and the figure style |
| `analysis/` | One script per part of the paper, and `export.py`, which runs them all |

## Data

The repository holds no data apart from the state outlines. The inputs come from public sources:

- GLM simulations, temperature observations and NLDAS meteorological forcing: USGS data release, https://doi.org/10.5066/P9EQQER7
- Lake attributes: HydroLAKES, https://www.hydrosheds.org/products/hydrolakes
- Satellite embeddings: AlphaEarth Foundations Satellite Embedding dataset (Google and Google DeepMind), averaged over the watershed of each waterbody without its open water, https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL
- Watersheds: NHDPlus HR, https://www.usgs.gov/national-hydrography/nhdplus-high-resolution

The code starts from prepared files. The filtering of the observations, the matching to HydroLAKES and the extraction of the embeddings are described in the paper (sections "Data sources" and "Study area and data processing") and are not part of this repository; `observations_filtered.csv` holds the observed temperatures averaged per waterbody, date and depth layer and rounded to two decimals. Each path is a field of `FixedConfig` in `lake_model/config.py`; the environment variable `LAKE_<FIELD>` (for example `LAKE_BASE_PATH`) overrides it.

| Field | Files | Columns read |
|---|---|---|
| `base_path` | `lake_metadata.csv`; `lake_temp_preds_GLM_NLDAS_<state>.nc` for each of the 10 states; `lake_temperature_observations.csv` (raw records, read only by `analysis/`) | Metadata: `site_id`, `max_depth`, `state`, `driver_nldas_filepath`, `driver_nldas_zipfile` (if present). GLM: `temp`, `site_id`, `depth`, `time`. Raw records: `site_id`, `date` |
| `hydrolakes_path` | One CSV file with one row per waterbody | `site_id`, `Hylak_id`, `Lake_type`, `Lake_area`, `Shore_len`, `Shore_dev`, `Vol_total`, `Depth_avg`, `Dis_avg`, `Res_time`, `Elevation`, `Slope_100`, `Wshd_area`, `Pour_long`, `Pour_lat` |
| `observations_path` | One CSV file with one row per observed temperature | `site_id`, `date`, `depth` (m), `temp` |
| `embedding_path` | `lake_embeddings_<year>.csv` for 2017 to 2021 | `site_id`, `dim00` to `dim63` |
| `nldas_path` | `meteorological_inputs_NLDAS_1/` and `meteorological_inputs_NLDAS_2/` with the files `NLDAS_x[<x>]_y[<y>].csv` | `time` or `date`, `ShortWave`, `LongWave`, `AirTemp`, `RelHum`, `WindSpeed`, `Rain`, `Snow` |

Observations, GLM days and predictions are limited to June to October of 2017 to 2021. A waterbody is used if it appears in the metadata, the HydroLAKES file, the observations, all five embedding files and at least one GLM file.

## Running on Colab

1. Upload `lake_model/`, `analysis/` and `requirements.txt` to `MyDrive/Model Code` (`PROJECT_DIR` in the notebook).
2. Put the input files at the paths set in `lake_model/config.py`.
3. Open `Colab_Run.ipynb`, select a GPU runtime and set `RUN_ID` (`YYYYMMDD` or `YYYYMMDD_suffix`).
4. Choose **Runtime > Run all**.

The notebook installs the packages, checks the GPU and the inputs, and runs the seven modules into the run folder `MyDrive/Lake_Temperature_Models_Paper_<RUN_ID>`; once all are finished, it writes the tables and numbers into `MyDrive/Lake_Temperature_Analysis_<RUN_ID>`. The notebook explains how to resume an interrupted run and how to run single modules (`START_MODULE`, `END_MODULE`).

Without Colab, set `LAKE_OUTPUT_PATH` and the input paths, and run from the repository folder:

```
pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m lake_model.experiment.workflow [--start-at N] [--end-at M]
python -m analysis.export <run folder> --out <export folder>
```

## Workflow

`STAGES` in `lake_model/experiment/workflow.py` lists 16 commands in seven modules. Each command runs in its own process and saves its log under `logs/` in the run folder.

| Module | Commands (`python -m lake_model.<command>`) | What it does |
|---|---|---|
| 1 | `experiment.run prepare`, `experiment.run search` | Subsets of the lake objects, samples and `protocol.json`; hyperparameter optimization of each encoder with Optuna (50 trials) |
| 2 | `experiment.run oof`, `experiment.run final` | Five out-of-fold fits and one final fit per encoder on R |
| 3 | `experiment.run select`, `experiment.run sampling` | Selection of the ensemble among the six weighting methods on S; final fits at the GLM sampling rates 0, 1, 5, 25 and 50% (the primary analysis uses 10%) |
| 4 | `experiment.run evaluate` | Interval calibration on C, evaluation on T, the model-comparison figures, and the S and T predictions at all rates |
| 5 | `interpretability.analysis`, `interpretability.plotting` | Input correlations, grouped SHAP values and their figures |
| 6 | `simulation.pipeline`, `simulation.plotting`, `visualization.study_area` | Daily temperature profiles with prediction intervals for every waterbody, their figures, and the study-area map and histograms |
| 7 | `sensitivity.groupings`, `sensitivity.embedding with_embedding`, `sensitivity.embedding without_embedding`, `sensitivity.embedding predict` | Grouped SHAP values under three groupings of the inputs; refits with and without the satellite embeddings, and their predictions |

## Outputs

The run folder holds the saved models, predictions, grouped SHAP values and daily temperature profiles. `figures/` holds every figure as `.png` and `.pdf`: `01_study_area` (Figure 1), `02_model_comparison` (Figures 4 and S1), `03_interpretability` (Figures 5 and S2), `04_temperature_products` (Figures 6 to 8) and `05_prediction_intervals` (Figure 9). Figures 2 and 3 are diagrams and are not produced by the code.

The export reads a finished run folder and writes only into the export folder: the tables as CSV files, and `paper_numbers.json`, which gives each computed number of the text and tables with its printed text and the script that computes it. Row labels, row order, headers, number formats and the number of rows can differ from the paper.

| File | Paper table |
|---|---|
| `table_1.csv`, `table_2.csv`, `table_3.csv` | 1, 2, 3 |
| `table_S1.csv`, `table_states.csv` | S1(a), S1(b) |
| `table_S2.csv` | S2 |
| `table_selection_scores.csv`, `table_S3.csv` | S3(a) |
| `table_ensemble_weights.csv` | S3(b) |
| `table_S4.csv` | S4 |
| `table_S5.csv`, `table_pretraining_effect.csv` | S5(a)-(d), S5(e) |
| `table_S6.csv`, `table_interval_coverage.csv` | S6(a)-(b), S6(c) |
| `table_S7.csv`, `table_S8.csv` | S7, S8 |
| `table_shap_shares.csv`, `table_shap_groupings.csv` | S9 |
| `table_embedding_ablation.csv` | S10 |
| `table_search_space.csv` | S11 |

## Reproducibility

The notebook pins PyTorch `2.11.0+cu128` (CUDA 12.8, cuDNN 9.19), and `requirements.txt` pins the other packages. The results of the paper were computed on Google Colab: modules 1 to 6 with Python 3.13.15 on the G4 runtime (NVIDIA RTX PRO 6000 Blackwell Server Edition), and module 7 with Python 3.13.16 on an NVIDIA L4. To repeat this, run with `END_MODULE = 6` on G4, then switch to an L4 runtime and run with `START_MODULE = 7` and `END_MODULE = 7`. Seeds are fixed and cuDNN uses deterministic algorithms, but repeated runs are not guaranteed to give identical numbers, and other GPUs or software versions can give slightly different ones.

## License

MIT License (`LICENSE`).
