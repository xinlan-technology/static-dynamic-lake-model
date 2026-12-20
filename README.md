# Ensemble deep learning model of lake temperature profiles

Code of the study "Integrating Process-Based Knowledge with Interpretable Ensemble Deep Learning for Lake Temperature Prediction in the Midwestern United States".

The model predicts the water temperature of a waterbody on one day at 47 depth layers from 0 to 70 m. It reads the daily weather of the 30 days that end on that day (7 variables), 13 static lake attributes, and a 64-dimensional satellite embedding of the watershed for that year. Four models are trained, one for each encoder (LSTM, Transformer, CNN-LSTM and Attention-LSTM); the encoder is the part of the network that reads the weather sequence. Each model is pretrained on temperatures simulated by the General Lake Model (GLM) and then fine-tuned on observed temperatures. An ensemble combines the four predictions with one weight per encoder and depth layer. The code also computes 90% prediction intervals, grouped SHAP values, daily profiles for June to October of 2017 to 2021, and the sensitivity analyses of the paper. The scripts in `analysis/` then compute the tables and numbers of the paper.

## Terms

- **Waterbody**: one `site_id` of the input files (a *site* in much of the code and in file names).
- **Lake object**: one HydroLAKES lake (`Hylak_id`). Several waterbodies can belong to one lake object; they always share its role.
- **Roles**: R (model development), S (ensemble selection), C (interval calibration) and T (final evaluation). S, C and T each hold 10% of the lake objects (76 in the paper): they are chosen together, stratified by three classes of the metadata maximum depth (the largest `max_depth` among the waterbodies of a lake object: below 10 m, 10 to below 20 m, 20 m and more), and then allocated at random to the three roles. Within R, 20% of the lake objects, chosen in the same way, form the tuning subset of the hyperparameter search (107 in the paper, split at random into 80 for training and 27 for validation); the other R lake objects are divided into five folds within each class.
- **Fit**: one training of one model, first on GLM temperatures (pretraining), then on observations (fine-tuning). A fit with the selected hyperparameters keeps 10% of its lake objects for early stopping (53 of the 533 R lake objects for the final models); in the hyperparameter search, the validation lake objects of the tuning subset serve for early stopping and for the objective.
- **GLM sampling rate**: the share of the GLM days of each R waterbody that pretraining uses. The main models use 10% (the primary rate in the code); 0% means no pretraining.
- **Pooled RMSE**: the RMSE over all observations. **Lake-weighted RMSE**: the square root of the mean over lake objects of their mean squared errors, so that every lake object has the same weight.

## Repository

| Path | Content |
|---|---|
| `Colab_Run.ipynb` | Runs the workflow and the export on Google Colab. |
| `requirements.txt` | Package versions; the notebook installs PyTorch separately. |
| `lake_model/config.py` | Input and output paths, data dimensions and training settings. |
| `lake_model/data/` | Reading of the inputs and construction of the samples. |
| `lake_model/models/` | The four encoders, the FiLM conditioning on the static lake attributes and the embedding, the depth decoder and the masked loss. |
| `lake_model/training/` | Training of one model and the hyperparameter search. |
| `lake_model/experiment/` | Roles, fits, ensemble candidates and their selection, GLM sampling rates, and the workflow. |
| `lake_model/ensembles/` | The weighted combination of the four predictions. |
| `lake_model/evaluation/` | Predictions for C and T, metrics, prediction intervals and the model-comparison figures. |
| `lake_model/interpretability/` | Input correlations, grouped SHAP values and their figures. |
| `lake_model/simulation/` | Daily predictions for every waterbody and their figures. |
| `lake_model/visualization/` | Study-area map and histograms. `us_states.geojson` holds the state outlines (Natural Earth, 1:110m Admin 1, public domain). |
| `lake_model/sensitivity/` | SHAP values under three groupings of the inputs, and the final fits with and without the embedding. |
| `lake_model/checkpoints.py`, `io_utils.py`, `plot_style.py` | Loading and checking of saved models, file writing, and the figure style. |
| `analysis/` | One script per part of the paper, the shared helpers (`common.py`) and `export.py`, which runs them all (see [Tables and numbers](#tables-and-numbers)). |

## Data

Apart from the state outlines in `us_states.geojson`, the repository holds no data. The inputs come from public sources:

- GLM simulations, temperature observations and NLDAS daily weather: the USGS data release on Midwest lake temperatures, https://doi.org/10.5066/P9EQQER7
- Lake attributes: HydroLAKES, https://www.hydrosheds.org/products/hydrolakes
- Satellite embeddings: the AlphaEarth Foundations Satellite Embedding dataset (Google and Google DeepMind), https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL, averaged over the NHDPlus HR watershed of each waterbody without its open water, https://www.usgs.gov/national-hydrography/nhdplus-high-resolution

The code starts from prepared files. The steps that filter the observations, match the waterbodies to HydroLAKES and extract the embeddings are not part of this repository; the paper describes them in the sections "Data sources" and "Study area and data processing". Each path below is a field of `FixedConfig` in `lake_model/config.py`; the environment variable `LAKE_<FIELD>` (for example `LAKE_BASE_PATH`) overrides it.

| Field | Files | Columns read |
|---|---|---|
| `base_path` | `lake_metadata.csv`; `lake_temp_preds_GLM_NLDAS_<state>.nc` for each of the 10 states; `lake_temperature_observations.csv` (raw records, read only by `analysis/`) | metadata: `site_id`, `max_depth`, `state`, `driver_nldas_filepath`, `driver_nldas_zipfile` (if present). GLM: `temp` (depth, site, time), `site_id`, `depth` (m), `time`. Raw records: `site_id`, `date`. |
| `hydrolakes_path` | one CSV, one row per waterbody | `site_id`, `Hylak_id` and 13 attributes: `Lake_type`, `Lake_area`, `Shore_len`, `Shore_dev`, `Vol_total`, `Depth_avg`, `Dis_avg`, `Res_time`, `Elevation`, `Slope_100`, `Wshd_area`, `Pour_long`, `Pour_lat` |
| `observations_path` | one CSV, one row per observed temperature | `site_id`, `date`, `depth` (m), `temp` |
| `embedding_path` | `lake_embeddings_<year>.csv` for 2017 to 2021 | `site_id`, `dim00` to `dim63` |
| `nldas_path` | `meteorological_inputs_NLDAS_1/` and `meteorological_inputs_NLDAS_2/` with the files `NLDAS_x[<x>]_y[<y>].csv` | `time` or `date`, `ShortWave`, `LongWave`, `AirTemp`, `RelHum`, `WindSpeed`, `Rain`, `Snow` |
| `output_path` | the run folder, written by the code | |

- Observations, GLM days and predictions are limited to June to October of 2017 to 2021. A waterbody is used if it appears in the metadata, the HydroLAKES file, the observations, all five embedding files and at least one GLM file.
- The weather file of a waterbody is `NLDAS_x[<x>]_y[<y>].csv` with the `x[..]_y[..]` part of `driver_nldas_filepath`. It is read from `meteorological_inputs_NLDAS_<k>/`, where `NLDAS_<k>` (1 or 2) occurs in `driver_nldas_filepath` or `driver_nldas_zipfile` (folder 1 if neither names one), or else directly from `nldas_path`; the notebook stops if either folder is missing. A sample needs the weather of the 30 days that end on its date, all present in the file; missing values within these days are filled forward, then backward. Observation and GLM dates without such a window are skipped, while the daily predictions of `lake_model.simulation.pipeline` stop with an error.
- The first 47 depth layers of each GLM file are read (all of them if a file has fewer). The depths read must agree across the files within 1e-8; a shorter grid must match the first layers of the longest. GLM temperatures outside -10 to 50 °C are treated as missing.
- Each observation is assigned to the nearest layer of the grid (the shallower one at a tie). The prepared observation file holds at most one temperature per waterbody, date and layer; if a layer received several, the code would keep the deepest. The export stops if the observations lie off the grid or give other numbers of profiles and observations than `protocol.json` (as when dates without a weather window were skipped).
- `observations_filtered.csv` was prepared from `lake_temperature_observations.csv` of the data release: the observations of May to October 2017 to 2021 were assigned to the nearest layer of the depth grid of the GLM file of their state (the shallower one at a tie). The screening layers of a waterbody were the layers down to the layer of its deepest observation, and a waterbody needed at least five. A waterbody date was kept if at least 70% of these layers held an observation; the temperatures of one waterbody, date and layer were averaged, and each row gives the grid depth and the temperature rounded to two decimals.

## Running on Colab

1. Upload `lake_model/`, `analysis/` and `requirements.txt` to `MyDrive/Model Code` (`PROJECT_DIR` in the notebook).
2. Put the input files at the paths of `lake_model/config.py`.
3. Open `Colab_Run.ipynb`, select a GPU runtime and set `RUN_ID`: eight digits (YYYYMMDD), optionally followed by `_` and letters, digits or hyphens. To repeat the published results, select the G4 runtime and also set `END_MODULE = 6` (see [Reproducibility](#reproducibility)).
4. Choose **Runtime > Run all**.

The cell installs PyTorch `2.11.0+cu128` and the packages of `requirements.txt`; checks the PyTorch and cuDNN versions, the GPU, the input files and the imports; and runs the workflow into the run folder `MyDrive/Lake_Temperature_Models_Paper_<RUN_ID>`. Once all seven modules are finished, it runs the export into a new folder on the local disk of the runtime and then replaces `table_*.csv` and `paper_numbers.json` in the analysis folder `MyDrive/Lake_Temperature_Analysis_<RUN_ID>` with its files; until then, the analysis folder keeps the earlier export. The cell stops at the start if the analysis folder holds any other file.

Elsewhere, install PyTorch `2.11.0+cu128` (`pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128`) and the packages of `requirements.txt`, set `LAKE_OUTPUT_PATH` and the input paths, and run from the repository folder:

```
python -m lake_model.experiment.workflow [--start-at N] [--end-at M]
python -m analysis.export RUN --out OUT
```

`--start-at` and `--end-at` work like `START_MODULE` and `END_MODULE` (the modules before `--start-at` must be finished), but without `--start-at` the modules run again from module 1 (saved models and search trials are reused; once module 7 has started, see the run records below), and the export has to be started separately.

## Workflow

`STAGES` in `lake_model/experiment/workflow.py` lists 16 commands in seven modules. Each command runs as `python -m <command>` in its own process; its output is printed and saved under `logs/` in the run folder. The workflow stops at the first command that fails.

| Module | Command | What it does |
|---|---|---|
| 1 | `lake_model.experiment.run prepare` | Builds the samples, assigns the roles and writes `protocol.json`. |
| 1 | `lake_model.experiment.run search` | Searches the hyperparameters of each encoder with Optuna on the tuning subset: 50 completed trials over the layer sizes, dropout, batch size, learning rate, weight decay and gradient-clipping norm. |
| 2 | `lake_model.experiment.run oof` | Trains the four models on R without each of the five folds (20 fits). |
| 2 | `lake_model.experiment.run final` | Trains the four final models on R at the GLM sampling rate 10% (4 fits). |
| 3 | `lake_model.experiment.run select` | Predicts each fold with the models fitted without it, sets the weights of six ensemble candidates (equal weights or weights fitted to these predictions) and selects the one with the lowest lake-weighted RMSE on S. |
| 3 | `lake_model.experiment.run sampling` | Trains the four final models at the rates 0, 1, 5, 25 and 50% (20 fits). |
| 4 | `lake_model.experiment.run evaluate` | Predicts C and T, calibrates the prediction intervals on C and applies them to T, adds the GLM temperatures to T, draws the model-comparison figures, and predicts S and T at all six rates. |
| 5 | `lake_model.interpretability.analysis` | Correlations among the 84 inputs and SHAP values of 8 input groups for the four final models on T. |
| 5 | `lake_model.interpretability.plotting` | Combines the SHAP values with the ensemble weights and draws the correlation and SHAP figures. |
| 6 | `lake_model.simulation.pipeline` | Predicts every waterbody on every day of June to October, 2017 to 2021, with prediction intervals. |
| 6 | `lake_model.simulation.plotting` | Draws the figures of these predictions and intervals. |
| 6 | `lake_model.visualization.study_area` | Draws the study-area map and the two histograms. |
| 7 | `lake_model.sensitivity.groupings` | SHAP values of the four final models on T under three groupings: the 8 groups again, these groups merged where inputs of different groups have \|r\| >= 0.7, and one group per input source. |
| 7 | `lake_model.sensitivity.embedding with_embedding` | Trains the four final models again (4 fits). |
| 7 | `lake_model.sensitivity.embedding without_embedding` | Trains them with the standardized embedding (called normalized in the code) set to zero in pretraining, fine-tuning, early stopping and prediction (4 fits); everything else as in `final`. |
| 7 | `lake_model.sensitivity.embedding predict` | Predicts S and T with both sets of models and combines them with the weights of the selected ensemble. |

## Resuming

- `workflow_status.json` in the run folder lists the finished commands, always the first ones in workflow order. A command requires that all earlier commands are listed, takes itself and the later ones off the list when it starts, and adds itself when it ends without an error.
- After an interruption, restart the runtime and choose **Run all** with the same `RUN_ID`. Saved models (`model_<encoder>.pth`) are checked and reused, and an interrupted search continues from its stored trials; everything else is computed again. A continued search can draw other trials than an uninterrupted one. To start an interrupted search again from its first trial, delete its folder `search/<encoder>/` before resuming; once module 1 is finished, use a new run folder instead.
- `START_MODULE = N` skips modules 1 to N-1, which must be finished (the cell stops otherwise), and `END_MODULE = M` stops after module M. On a finished run, **Run all** with `START_MODULE = 1` runs only the export. If modules 1 to 6 are finished and module 7 is not, the cell stops with `START_MODULE = 1`, so that modules 1 to 6 are not computed again: set `START_MODULE = 7` and `END_MODULE = 7`, or set `START_MODULE` to the first module to run again.
- The first start of modules 1 to 6 writes `run_record.json` into the run folder: the GPU, the CUDA, cuDNN and package versions, and SHA-256 checksums of the code in `lake_model/` and of the observation, HydroLAKES, metadata and embedding files. Every command stops if its start differs from the record, or if the record is missing although its commands have run. Module 7 keeps its own record in `sensitivity/run_record.json`, so it can run on another GPU than modules 1 to 6, but it needs their code and inputs; its record also keeps checksums of the 17 results of modules 1 to 6 that it reads (`RESULTS` in `lake_model/experiment/workflow.py`), and module 7 and the export stop if they change. Once module 7 has started, a start before module 7 has to end at module 6; if that changes one of these results, delete `sensitivity/` and run module 7 again.
- Use one runtime per run folder at a time. The GLM, weather and raw observation files are not checksummed; the code stops if the settings, roles, sample counts or depth grid differ from `protocol.json`.
- A run folder whose `workflow_status.json` does not list the 16 commands of this version was written by another version of the code; the notebook, the workflow and the export stop without changing it.
- A single command can be run by itself, for example `python -m lake_model.experiment.run evaluate` with `LAKE_OUTPUT_PATH` set; the later commands then have to run again. Such a command checks and writes the records as in the workflow. To redraw figures without changing the status, call `main()` of `lake_model.visualization.study_area`, `lake_model.interpretability.plotting` or `lake_model.simulation.plotting` from Python.

## Outputs

| Entry in the run folder | Content | Written by |
|---|---|---|
| `workflow_status.json`, `run_record.json`, `logs/` | The commands of the workflow and the finished ones; the GPU, versions and checksums of the first start; one log `<time>-<command>.log` per run of a command and one `environment-<time>.json` (versions and hardware) per start. | the workflow |
| `protocol.json`, `selection/site_roles.csv` | Settings, depth grid, sample counts and the role, tuning role and fold of every waterbody. | `prepare` |
| `search/<encoder>/` | `study.log` (Optuna journal), `trials.csv`, `best_params.json`. | `search` |
| `model_<encoder>.pth`, `fit_objects.csv`, `histories/` | The four final models, the lake objects of the fit and the loss per epoch. | `final` |
| `selection/fold_<k>/` | Models, `fit_objects.csv` and `histories/` of each fold. | `oof` |
| `selection/*.csv` except `site_roles.csv`, `ensemble_results/ensemble_model.pth` | Out-of-fold predictions (`oof_predictions.csv`); the lake objects, observations and shrinkage behind the weights of each depth layer (`weight_support.csv`); the weights of the six candidates (`weights_<candidate>.csv`); the S predictions and the scores of the four encoders and six candidates (`selection_predictions.csv`, `selection_scores.csv`); the weights refitted without each fold (`fold_weights.csv`); and the selected ensemble. | `select` |
| `sampling/rate_<nnn>/` | Models of the rates 0, 1, 5, 25 and 50%. | `sampling` |
| `sampling/predictions_<S or T>_<nnn>.csv` | Predictions of the encoders and the ensemble on S and T at each rate. | `evaluate` |
| `performance_tables/` | Predictions on T and C, T with GLM temperatures, prediction intervals and their calibration; `interval_case_selection.csv` is written by `simulation.plotting`. | `evaluate` |
| `shap_analysis/` | Input correlations, SHAP values per encoder and `ensemble_grouped_shap.csv`. | `interpretability` |
| `simulation/` | Daily predictions with intervals (`simulation_results.csv`), regional and monthly means, waterbody attributes, depth grid. | `simulation.pipeline` |
| `figures/` | The figures (see below), and `04_temperature_products/representative_profile_selection.csv` (the waterbodies of Figure 7), which the export reads. | modules 4 to 6 |
| `sensitivity/` | `shap/` (a folder of SHAP values per grouping, `ensemble_grouped_shap_<grouping>.csv`, `groupings.json`, `checks.csv`), `with_embedding/` and `without_embedding/` (models, `fit_objects.csv`, `histories/`), `predictions_<S or T>_<fit>.csv`, `run_record.json`. | module 7 |

## Figures

Every figure is written as `.png` and `.pdf` under `figures/`. Figures 2 and 3 of the paper are diagrams and are not produced by the code.

| File (without extension) | Paper figure |
|---|---|
| `01_study_area/study_area_map`, `lake_average_depth_distribution`, `lake_area_distribution` | Figure 1a, 1b, 1c |
| `02_model_comparison/sample_distribution`, `ensemble_weights`, `depth_rmse` | Figure 4a, 4b, 4c |
| `03_interpretability/ensemble_grouped_shap_heatmap` | Figure 5 |
| `04_temperature_products/thermal_stratification_heatmap` | Figure 6 |
| `04_temperature_products/lake_profile_<D>m_<site_id>` (one per class of maximum observed depth: up to 5 m, above 5 to 15 m, above 15 to 30 m, above 30 m) | Figure 7a-d |
| `04_temperature_products/spatial_july_<0, 5, 10, 20>m_n_sites<N>` | Figure 8a-d |
| `05_prediction_intervals/prediction_interval_<site_id>_<year>_<d>m` (one per depth band of the observations: 0 to below 5 m, 5 to below 10 m, 10 to below 20 m, 20 m and more) | Figure 9a-d |
| `02_model_comparison/scatter_latitude`, `scatter_depth_avg`, `scatter_lake_area`, `scatter_elevation`, `scatter_vol_total`, `scatter_res_time` | Figure S1a-f |
| `03_interpretability/correlation_met`, `correlation_static` | Figure S2a, S2b |

The profile of Figure 7 is the waterbody nearest the median maximum observed depth of its class (ties go to the first site ID in string order); the case of Figure 9 is the waterbody, year and depth with the most T observations in its band. `<N>` is the number of waterbodies with a prediction at that depth.

## Tables and numbers

```
python -m analysis.export RUN --out OUT [--base DIR] [--observations FILE] [--hydrolakes FILE]
```

`RUN` is a finished run folder (its `workflow_status.json` lists all 16 commands as finished), and `OUT` a new or empty folder outside it; the other options default to the paths of `lake_model/config.py`, and the export stops if `run_record.json` or `sensitivity/run_record.json` is missing, or if the code in `lake_model/`, the observation, HydroLAKES or metadata file, or one of the 17 results of modules 1 to 6 differs from its checksum there. The export reads the run files listed in `analysis/common.py` and writes only into `OUT`: the tables as CSV files with every number rounded as printed (row labels, row order, headers and number formats can differ from the paper; some tables add rows or columns, such as counts, and Table S3(b) prints the unfitted layers 38 to 70 m as one row), and `paper_numbers.json`. Confidence intervals are 90% intervals from 10,000 bootstrap replicates of the lake objects; paired differences use the same replicates. The brackets of `table_ensemble_weights.csv` are not intervals but the smallest and largest value of each weight over the five refits of the weights, each without one fold. Table S3(b) is written only if the weights of the selected ensemble are fitted by layer (inverse-MSE, as in the paper, depth-wise or shrunk depth-wise); otherwise the export prints a note.

| File | Paper table |
|---|---|
| `table_1.csv`, `table_2.csv`, `table_3.csv` | Tables 1, 2 and 3 |
| `table_S1.csv`, `table_states.csv` | Table S1(a), S1(b) |
| `table_S2.csv` | Table S2 |
| `table_selection_scores.csv`, `table_S3.csv` | Table S3(a): RMSE on S, and weight ranges |
| `table_ensemble_weights.csv` | Table S3(b) |
| `table_S4.csv` | Table S4 |
| `table_S5.csv`, `table_pretraining_effect.csv` | Table S5(a)-(d), S5(e) |
| `table_S6.csv`, `table_interval_coverage.csv` | Table S6(a)-(b), S6(c) |
| `table_S7.csv`, `table_S8.csv` | Tables S7 and S8 |
| `table_shap_shares.csv` (groups of Table 1, profiles and waterbodies), `table_shap_groupings.csv` (merged groups, input types) | Table S9 |
| `table_embedding_ablation.csv` | Table S10 |
| `table_search_space.csv` | Table S11 |

`paper_numbers.json` holds, sorted by `id`, the numbers quoted in the text and the numbers in the cells of the tables. Each entry gives the value, its printed `text` and `decimals`, the `unit`, the `sample` and `stat_unit` it refers to, the counts `n` behind it, the `rule` of its computation, its `inputs` and the `script` of `analysis/` that writes it. An undefined number has the value `null` and the text `NA`; a value that is a list (for example the order of the predictors) has the text `null`. The text of the paper sometimes rounds these numbers further.

## Reproducibility

The notebook pins PyTorch `2.11.0+cu128` (CUDA 12.8, cuDNN 9.19), and `requirements.txt` pins the other packages; each start records the versions and the GPU in `logs/environment-<time>.json`. The results of the paper were obtained on Google Colab: modules 1 to 6 with Python 3.13.15 on an NVIDIA RTX PRO 6000 Blackwell Server Edition (runtime G4), and module 7 with Python 3.13.16 on an NVIDIA L4. To repeat this split, run with `END_MODULE = 6` on G4, then switch to an L4 runtime and run with `START_MODULE = 7` and `END_MODULE = 7`. Module 7 must run on one GPU: if it has already started on another GPU, delete `sensitivity/` in the run folder before running it again. Other GPUs or software versions can give slightly different numbers. The seeds are fixed and training sets cuDNN to deterministic algorithms, but `torch.use_deterministic_algorithms` is not enabled (the published results were computed without it), so repeated runs on the same GPU and versions are not guaranteed to give identical numbers.

## License

MIT License, see `LICENSE`.
