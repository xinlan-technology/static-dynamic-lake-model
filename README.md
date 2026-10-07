# Ensemble deep learning model of lake temperature profiles

Code of the study "Integrating Process-Based Knowledge with Interpretable Ensemble Deep Learning for Lake Temperature Prediction in the Midwestern United States".

The code predicts the water temperature of a lake on one day at 47 depth layers from 0 to 70 m. A prediction uses three inputs: the daily weather of the 30 days that end on that day (7 variables), 13 static attributes of the lake, and a vector of 64 numbers for the lake and that year (the *embedding*). Four models are trained, one for each of four encoders: LSTM, Transformer, CNN-LSTM and Attention-LSTM. The encoder is the part of a model that reads the weather sequence. A search selects the layer sizes and the dropout rate for each encoder. The rest of the design is the same. Each model is trained first on temperatures simulated by the General Lake Model (GLM) and then on observed temperatures. An ensemble combines the four predictions with one weight per encoder and depth layer. The code also computes 90% prediction intervals, the importance of groups of inputs (SHAP values), and daily predictions for June to October of 2017 to 2021.

## Terms

- *Waterbody*: one `site_id` of the input files. The console output and some file names call a waterbody a *site*.
- *Lake object*: one lake of the HydroLAKES database, identified by `Hylak_id`. Several waterbodies can belong to one lake object.
- *Role*: every lake object has one of four roles: R (model development), S (ensemble selection), C (interval calibration) or T (final evaluation). See [Lake roles and metrics](#lake-roles-and-metrics).
- *Encoder*: the part of a model that reads the weather sequence. In file names, `<encoder>` is `lstm`, `transformer`, `cnn_lstm` or `attention_lstm`.
- *Fit*: one training of one model. It has two stages: the first on temperatures simulated by GLM (pretraining), the second on observed temperatures (fine-tuning).
- *GLM sampling rate*: the share of the days simulated by GLM that the first training stage uses. The share is taken for each waterbody of R, from its simulated days in June to October of 2017 to 2021. At 0% there is no first stage.
- *RMSE*: root-mean-square error.
- *Sample*: one waterbody on one date, with the three inputs and the temperatures at the depth layers.
- *Workflow*: the 12 commands of the main program, grouped in six modules and run one after the other. [Workflow](#workflow) lists them. Some messages of the code call a command a *stage*.
- *Run folder*: the folder into which the main program (`lake_model/`) writes its outputs (`output_path` in `lake_model/config.py`, `OUTPUT_DIR` in the notebook `Colab_Run.ipynb`).
- *Analysis folder*: the folder into which the export (`python -m analysis.export`, see [Analysis](#analysis)) writes the tables of the paper and `paper_numbers.json` (`ANALYSIS_DIR` in the notebook).

## Repository layout

| Path | Content |
|---|---|
| `Colab_Run.ipynb` | Notebook that starts the main program and the analysis on Google Colab. |
| `requirements.txt` | Python packages, each with its version, that the notebook installs in addition to PyTorch. |
| `lake_model/` | Main program. It writes one run folder. |
| `analysis/` | Computes the tables and numbers of the paper from a run folder. |

`lake_model/`

| Path | Content |
|---|---|
| `config.py` | Paths, data dimensions and training settings. |
| `data/` | Reads the input files and builds the samples. |
| `models/` | The four encoders, the decoder and the loss. |
| `training/` | Two-stage training of one model, and the hyperparameter search. |
| `experiment/` | Lake roles, the fits, the ensemble candidates and their selection, the GLM sampling-rate experiment, the workflow and its status file. |
| `ensembles/` | The weighted combination of the four predictions, and a check of the input normalization. |
| `evaluation/` | Predictions for the lake objects of C and T, error metrics, prediction intervals and the model-comparison figures. |
| `interpretability/` | Correlations among the inputs, grouped SHAP values and their figures. |
| `simulation/` | Daily predictions for all waterbodies and their figures. |
| `visualization/` | Study-area map and histograms, and the state outlines `us_states.geojson` used in the maps (from Natural Earth, 1:110m Admin 1; public domain). |
| `checkpoints.py`, `io_utils.py`, `plot_style.py` | Loading of saved models, file writers, figure style and figure export. |

`analysis/`

| Script | Computes |
|---|---|
| `export.py` | Runs the scripts below and writes the tables and `paper_numbers.json`. |
| `common.py` | Helpers shared by the scripts. |
| `population.py` | Table S1, and the numbers of Figure 1 and of Sections 2.2, 3.1 and 4 on the waterbodies and lake objects, the roles, the depth grid and the raw observation records. |
| `ensemble.py` | Tables 2, S2 and S3, and the numbers of Section 3.1.1 on Figure 4b and 4c. |
| `robustness.py` | Tables 3 and S8, and their numbers in Sections 3.1.1 and 4: errors of the selected ensemble on T by group (thirds of a lake attribute, groups of states, months, depth bands). |
| `pretraining.py` | Tables S4 and S5, and their numbers in Sections 3.1.2, 3.2 and 4. |
| `intervals.py` | Tables S6 and S7, and the numbers of Section 3.1.3 and Figure 9. |
| `extremes.py` | The numbers of Section 3.1.1 on the errors of the selected ensemble, and `table_highest_rmse_profiles.csv`. |
| `shap_correlation.py` | Table 1, and the numbers of Figure 5, Figure S2 and Sections 2.6 and 3.2. |
| `product.py` | The numbers of Sections 2.7 and 3.3 and of Figures 6, 7 and 8. |

## Inputs

Each input path is a field of `FixedConfig` in `lake_model/config.py`. The environment variable `LAKE_` plus the field name in capitals (for example `LAKE_BASE_PATH`) replaces the default.

| Config field | Expected | Read by the code |
|---|---|---|
| `base_path` | A folder with `lake_metadata.csv` (one row per waterbody), one GLM file `lake_temp_preds_GLM_NLDAS_<state>.nc` for each of the 10 states in `states`, and `lake_temperature_observations.csv` (the raw observation records; only `analysis/` reads it). | `lake_metadata.csv`: `site_id`, `max_depth`, `driver_nldas_filepath`, and `driver_nldas_zipfile` if present. GLM files (NetCDF): `temp` with the dimensions depth, site and time, and `site_id`, `depth` (m), `time`. `analysis/` also reads `state` and `lake_name` of `lake_metadata.csv`. `lake_temperature_observations.csv`: `site_id`, `date`. |
| `hydrolakes_path` | A CSV file with one row per waterbody. | `site_id`, `Hylak_id` and the 13 attributes `Lake_type`, `Lake_area`, `Shore_len`, `Shore_dev`, `Vol_total`, `Depth_avg`, `Dis_avg`, `Res_time`, `Elevation`, `Slope_100`, `Wshd_area`, `Pour_long`, `Pour_lat`. |
| `observations_path` | A CSV file with one row per observed temperature (the observations that the main program uses). | `site_id`, `date`, `depth` (m), `temp`. |
| `embedding_path` | A folder with `lake_embeddings_<year>.csv` for 2017 to 2021. | `site_id`, `dim00` to `dim63`. |
| `nldas_path` | A folder with the daily weather files `NLDAS_x[<x>]_y[<y>].csv` in the subfolders `meteorological_inputs_NLDAS_1` and `meteorological_inputs_NLDAS_2`. | `time` or `date`, and `ShortWave`, `LongWave`, `AirTemp`, `RelHum`, `WindSpeed`, `Rain`, `Snow`. |
| `output_path` | The run folder. The code writes it. | |

- The weather file of a waterbody is the one whose `x[..]_y[..]` part occurs in `driver_nldas_filepath`. Its subfolder is the one named by `NLDAS_1` or `NLDAS_2` in `driver_nldas_filepath` or `driver_nldas_zipfile` (`meteorological_inputs_NLDAS_1` if neither occurs; the code stops if both occur). A file that is missing there is looked for directly in `nldas_path`.
- The code uses only observations, GLM days and prediction days in June to October (`analysis_months`) of 2017 to 2021. It uses the waterbodies that occur in the metadata file, the HydroLAKES file, these observations, each of the five embedding files and at least one GLM file.
- All GLM files must use one depth grid: the depth values of each file must equal the first values of the longest grid among the files. Each observation is assigned to the nearest layer of this grid.
- Each weather file must hold unique daily dates. A prediction needs the complete 30-day window that ends on its day: an observation date without a complete window is left out, and the code of the daily predictions (`lake_model/simulation/`) stops with an error at an incomplete window.
- The code stops if a waterbody that it uses has no observation date with a complete weather window, no `Hylak_id` or no `max_depth`, or if there are fewer than 50 lake objects.
- In each GLM file the `site_id` values and the dates must be unique, and a `units` attribute of `depth`, if present, must name meters. The code reads the first 47 depth layers (`max_n_depths`). GLM temperatures below -10 or above 50 are treated as missing. The code does not check the unit of a temperature; the figures label temperatures in °C.
- The main program does not read `lake_temperature_observations.csv`. The notebook checks that this file exists before it starts the workflow.

The code starts from these prepared files. The repository does not contain the steps that produce the files of `observations_path`, `hydrolakes_path` and `embedding_path`.

## Running on Colab

1. Upload `lake_model/`, `analysis/` and `requirements.txt` to the Google Drive folder `MyDrive/Model Code` (`PROJECT_DIR` in the notebook).
2. Put the input files on Google Drive at the default paths of `lake_model/config.py`. The notebook lists these paths; [Inputs](#inputs) describes the files.
3. Open `Colab_Run.ipynb` in Colab and select a GPU runtime (see [Software and hardware](#software-and-hardware)).
4. Set `RUN_ID` in the code cell: eight digits (a date, YYYYMMDD), optionally followed by `_` and letters, digits or hyphens. The run folder is `MyDrive/Lake_Temperature_Models_Paper_<RUN_ID>`.
5. Choose **Runtime > Run all**.

The cell mounts Google Drive, installs the PyTorch build `TORCH_BUILD` and the packages of `requirements.txt`, and sets `LAKE_OUTPUT_PATH` to the run folder. It checks that this PyTorch build and the cuDNN version `CUDNN` are loaded, that a computation on the GPU gives the right result, that the packages load, that the input files are present and that `analysis.export` loads. It deletes the `table_*.csv` files and `paper_numbers.json` in the analysis folder, `MyDrive/Lake_Temperature_Analysis_<RUN_ID>`. It then starts the workflow, `python -m lake_model.experiment.workflow --start-at <START_MODULE>` (see [Workflow](#workflow)), and, after it, the export, `python -m analysis.export` (see [Analysis](#analysis)). `START_MODULE` is set in the code cell; its default 1 runs all modules (see [Progress, resuming and re-running](#progress-resuming-and-re-running)). The cell shows the output of the workflow and of the export. The workflow prints the run time of each finished command and, at its end, the total run time. At its end the cell prints `The workflow and the export completed.` and the two folders.

### Software and hardware

`requirements.txt` gives the exact version of each Python package that it lists. PyTorch is not in that file. The notebook installs the PyTorch build `2.11.0+cu128` (`TORCH_BUILD` in the code cell), which uses CUDA 12.8 and cuDNN 9.19. The cell stops if another PyTorch build or another cuDNN version is loaded. Before the workflow starts, the cell prints the GPU model and the versions of PyTorch, CUDA and cuDNN (it prints cuDNN 9.19 as `91900`).

At each start, the workflow writes these versions and the GPU model to `logs/environment-<time>.json` in the run folder.

With the versions above and Python 3.13.15 on the Colab GPU runtime G4 (GPU `NVIDIA RTX PRO 6000 Blackwell Server Edition`), a run gives the results reported in the paper.

Results may differ with other software or hardware configurations.

## Workflow

The workflow runs six modules with 12 commands (`STAGES` in `lake_model/experiment/workflow.py`). Each command runs as `python -m <command>` in its own process. Its output goes to the console and to a file in `logs/`. The workflow stops at the first command that fails.

The table below uses terms that [Lake roles and metrics](#lake-roles-and-metrics) describes: the roles, the tuning subset of R, the folds of R and the lake-weighted RMSE.

| Module | Command | What it does |
|---|---|---|
| 1 | `lake_model.experiment.run prepare` | Reads the inputs, builds the observation samples, assigns the roles and writes `protocol.json`. |
| 1 | `lake_model.experiment.run search` | Searches the hyperparameters of each of the 4 encoders (layer sizes, dropout rate, batch size and optimizer settings) with the Optuna library on the tuning subset of R. Each search has 50 trials; a trial trains and scores one setting. |
| 2 | `lake_model.experiment.run oof` | For each of 5 folds of R, trains the 4 models without that fold (20 fits). `oof` stands for out-of-fold. |
| 2 | `lake_model.experiment.run final` | Trains the 4 final models on all of R at the GLM sampling rate 10% (4 fits). |
| 3 | `lake_model.experiment.run select` | Predicts each fold with the models trained without it, sets the weights of 6 ensemble candidates (equal weights, or weights computed from these predictions), and selects the candidate with the lowest lake-weighted RMSE on S. |
| 3 | `lake_model.experiment.run sampling` | Trains the 4 final models at the GLM sampling rates 0, 1, 5, 25 and 50% (20 fits). The models at 10% are those of `final`. |
| 4 | `lake_model.experiment.run evaluate` | Predicts C and T with the final models and the selected ensemble. Calibrates the prediction intervals on C and applies them to T. Adds the GLM temperature to the T observations. Draws the model-comparison figures. Predicts S and T with the models of all six sampling rates. |
| 5 | `lake_model.interpretability.analysis` | Computes the correlations among the 84 inputs and the SHAP values of 8 groups of inputs for the 4 final models on T. |
| 5 | `lake_model.interpretability.plotting` | Combines the SHAP values with the ensemble weights and draws the correlation and SHAP figures. |
| 6 | `lake_model.simulation.pipeline` | Predicts every waterbody on every day of June to October, 2017 to 2021, with prediction intervals. |
| 6 | `lake_model.simulation.plotting` | Draws the figures of these predictions and of the prediction intervals. |
| 6 | `lake_model.visualization.study_area` | Draws the study-area map and the two histograms of lake attributes. |

## Progress, resuming and re-running

**Status file.** `workflow_status.json` in the run folder lists the finished commands under `completed`. The list always holds the first commands of the 12, in workflow order, with none left out. Each command updates the file itself. At its start it requires that all commands before it are listed, and it takes itself and all later commands off the list. It is added when it ends without an error. The status file records only which commands finished. The check at the start of a command reads only this list; it does not look at the output files of the listed commands.

**Run folders.** The workflow and each command accept a folder that does not exist, is empty or holds only hidden files, and a folder with a `workflow_status.json`. They refuse a folder that holds other files but no status file. Use another `RUN_ID` in that case.

**One RUN_ID.** Use one `RUN_ID` for one unchanged set of input files and one unchanged copy of the code. The code compares the settings, the roles, the depth grid and two sample counts with those stored in `protocol.json` and stops if they differ. These comparisons do not catch every change, for example another value of an observed temperature. After any change of the inputs or the code, use another `RUN_ID`.

**One runtime.** Use only one Colab runtime per run folder at a time. The code does not lock the folder.

**After an interruption or a failed command.** Restart the runtime, keep `RUN_ID` and choose Run all again. With `START_MODULE = 1` all commands run again from the first module:

- A model file `model_<encoder>.pth` that exists is loaded, checked and reused. A fit without this file is trained from its start. If a saved model does not hold the hyperparameters of the search result, the command stops and names the file. It does not overwrite the model.
- A search keeps its finished trials in `search/<encoder>/study.log` and continues to 50. A continued search is seeded with the seed plus the number of stored trials, so its remaining trials can differ from those of an uninterrupted search. To run the interrupted search without a continuation, delete its folder `search/<encoder>/` (the one without `best_params.json`) before Run all; that search then starts at its first trial.
- `prepare` computes the roles again and compares them with the stored ones. Selection, evaluation, SHAP values, daily predictions and figures are computed again.

**`START_MODULE`.** To skip finished modules after an interruption, set `START_MODULE` in the code cell to the module that was interrupted (the output shows `Module N/6`). `START_MODULE = N` skips the modules before N and runs modules N to 6. If a command of a module before N is not listed in `workflow_status.json`, the first command of module N stops with an error that names the first command that is not listed.

**Single commands.** A command can also be run by itself from the repository folder, with `LAKE_OUTPUT_PATH` set to the run folder, for example `python -m lake_model.experiment.run evaluate`. This computes that command again and takes the later commands off the list, so they have to be run again. No log file is written. To draw figures again in a finished run, do not run a command. Call the plotting functions from Python in the repository folder; they leave the status file as it is:

```python
import os
os.environ['LAKE_OUTPUT_PATH'] = '/path/to/run_folder'

from lake_model.visualization import study_area
from lake_model.interpretability import plotting as interpretation_figures
from lake_model.simulation import plotting as prediction_figures

study_area.main()              # figures/01_study_area
interpretation_figures.main()  # figures/03_interpretability
prediction_figures.main()      # figures/04_temperature_products, figures/05_prediction_intervals
```

These functions read saved files of the run folder. Besides the figures they write `shap_analysis/ensemble_grouped_shap.csv`, `figures/04_temperature_products/representative_profile_selection.csv` and `performance_tables/interval_case_selection.csv` again. The figures of `02_model_comparison` have no such function: the `evaluate` command draws them from the predictions it computes.

## Lake roles and metrics

`prepare` gives every lake object one of four roles: R for model development, S for the selection of the ensemble, C for the calibration of the prediction intervals, T for the final evaluation. All waterbodies of a lake object get the same role. S, C and T each hold 10% of the lake objects, spread over three classes of maximum depth (below 10 m, 10 to below 20 m, 20 m and more); the rest is R.

Inside R, 20% of the lake objects form the tuning subset, which the hyperparameter search uses (split into a training part and a validation part). The other lake objects of R are divided into 5 folds. The roles are stored in `protocol.json` and in `selection/site_roles.csv` (columns `role`, `tuning_role`, `fold`).

The code uses two RMSE values (`error_summary` in `lake_model/evaluation/metrics.py`). An observation is one observed temperature of a waterbody on one date at one depth layer.

- *Pooled RMSE* (`rmse`; `pooled_rmse` in `selection/selection_scores.csv`): the square root of the mean squared error over all observations. Every observation has the same weight.
- *Lake-weighted RMSE* (`lake_weighted_rmse`; `object_weighted_rmse` in `selection/selection_scores.csv`): the mean squared error is computed for each lake object, these values are averaged, and the square root is taken. Every lake object has the same weight.

## Outputs

The run folder holds the entries below. In the last column, `prepare` to `evaluate` stand for `lake_model.experiment.run <name>`, and the other names for `lake_model.<name>`. The tables of the paper are not in the run folder: `analysis.export` writes them to the analysis folder (see [Analysis](#analysis)).

| Entry | Content | Written by |
|---|---|---|
| `workflow_status.json` | The list of finished commands. | the workflow and every command |
| `protocol.json` | Settings, depth grid, two sample counts, and the role, tuning role and fold of every waterbody. | `prepare` |
| `logs/` | One log file for each run of a command by the workflow (`<time>-<command>.log`, for example `<time>-lake_model_experiment_run-prepare.log`), and one `environment-<time>.json` for each start of the workflow (versions of Python, the packages, CUDA and cuDNN; GPU and CPU model). Every start adds files; none is overwritten. | the workflow |
| `search/<encoder>/` | `study.log` (Optuna journal), `trials.csv` and `best_params.json` (the hyperparameters used by all fits). | `search` |
| `model_<encoder>.pth` | The four final models (GLM sampling rate 10%). | `final` |
| `fit_objects.csv`, `histories/<encoder>/` | The lake objects of the final fit by use (`fit_role`: `gradient_objects` for training, `early_stop_objects` for early stopping), and the loss of each epoch (`pretrain_history.csv`, `finetune_history.csv`). | `final`; `sampling` writes `fit_objects.csv` again |
| `selection/site_roles.csv` | The role table, one row per waterbody. | `prepare` |
| `selection/fold_<1-5>/` | The models, `fit_objects.csv` and `histories/` of each fold. Here `fit_objects.csv` also lists the left-out lake objects (`heldout_objects`). | `oof` |
| `selection/*.csv` (other files) | `oof_predictions.csv` (predictions for the left-out folds), `weights_<candidate>.csv` for the 6 candidates, `weight_support.csv`, `fold_weights.csv`, `selection_scores.csv`, `selection_predictions.csv` (predictions on S). | `select` |
| `ensemble_results/ensemble_model.pth` | The selected ensemble: its name and its weights (47 depth layers x 4 encoders), the weights of all candidates, the selection scores, the depth grid and the ranges of the training inputs. | `select` |
| `sampling/rate_<nnn>/` | The models, `fit_objects.csv` and `histories/` at the rates 0, 1, 5, 25 and 50% (`rate_000`, `rate_001`, `rate_005`, `rate_025`, `rate_050`). `rate_000` has no `pretrain_history.csv`. | `sampling` |
| `sampling/predictions_<S or T>_<nnn>.csv` | Predictions of the four encoders and the ensemble on S and on T at each of the six rates (`<nnn>` is the rate in percent: `000`, `001`, `005`, `010`, `025`, `050`). | `evaluate` |
| `performance_tables/` | `test_predictions.csv` (T), `validation_predictions.csv` (C), `glm_matched_predictions.csv` (T with the GLM temperature), `prediction_intervals.csv`, `prediction_interval_calibration.csv`. | `evaluate` |
| `performance_tables/interval_case_selection.csv` | The cases shown in the prediction-interval figures. | `simulation.plotting` |
| `shap_analysis/` | `correlation_features.csv`, `correlation_static.csv`, `correlation_met.csv`, `shap_grouped_samples_<encoder>.npz`. | `interpretability.analysis` |
| `shap_analysis/ensemble_grouped_shap.csv` | Mean absolute SHAP value of the ensemble by group and depth. | `interpretability.plotting` |
| `simulation/` | `simulation_results.csv` (one row per waterbody and day: prediction, lower and upper bound at each depth layer), `daily_mean.csv`, `monthly_spatial.csv`, `site_metadata.csv`, `depth_grid.npy`. | `simulation.pipeline` |
| `figures/` | Five subfolders with the figures (see [Figures](#figures)), and `04_temperature_products/representative_profile_selection.csv`. | `evaluate`, `interpretability.plotting`, `simulation.plotting`, `visualization.study_area` |

`max_depth` in `selection/site_roles.csv` is the value of `lake_metadata.csv`. `max_depth` in `simulation/site_metadata.csv` and `simulation/simulation_results.csv` is the deepest observed depth of the waterbody, taken from the observations that the code uses (June to October of 2017 to 2021); `simulation_results.csv` is empty below it.

## Figures

The main program writes the 28 panels below under `figures/`, each as `.png` and `.pdf`. Figures 2 and 3 of the paper are diagrams and are not written by the code. `visualization.study_area` writes `01_study_area`, `evaluate` writes `02_model_comparison`, `interpretability.plotting` writes `03_interpretability`, and `simulation.plotting` writes `04_temperature_products` and `05_prediction_intervals`.

| Output file (without extension) | Paper figure |
|---|---|
| `01_study_area/study_area_map` | Figure 1a |
| `01_study_area/lake_average_depth_distribution` | Figure 1b |
| `01_study_area/lake_area_distribution` | Figure 1c |
| `02_model_comparison/sample_distribution` | Figure 4a |
| `02_model_comparison/ensemble_weights` | Figure 4b |
| `02_model_comparison/depth_rmse` | Figure 4c |
| `02_model_comparison/scatter_latitude` | Figure S1a |
| `02_model_comparison/scatter_depth_avg` | Figure S1b |
| `02_model_comparison/scatter_lake_area` | Figure S1c |
| `02_model_comparison/scatter_elevation` | Figure S1d |
| `02_model_comparison/scatter_vol_total` | Figure S1e |
| `02_model_comparison/scatter_res_time` | Figure S1f |
| `03_interpretability/correlation_met` | Figure S2a |
| `03_interpretability/correlation_static` | Figure S2b |
| `03_interpretability/ensemble_grouped_shap_heatmap` | Figure 5 |
| `04_temperature_products/thermal_stratification_heatmap` | Figure 6 |
| `04_temperature_products/lake_profile_<D>m_<site_id>`, depth class up to 5 m | Figure 7a |
| `04_temperature_products/lake_profile_<D>m_<site_id>`, depth class above 5 to 15 m | Figure 7b |
| `04_temperature_products/lake_profile_<D>m_<site_id>`, depth class above 15 to 30 m | Figure 7c |
| `04_temperature_products/lake_profile_<D>m_<site_id>`, depth class above 30 m | Figure 7d |
| `04_temperature_products/spatial_july_0m_n_sites<N>` | Figure 8a |
| `04_temperature_products/spatial_july_5m_n_sites<N>` | Figure 8b |
| `04_temperature_products/spatial_july_10m_n_sites<N>` | Figure 8c |
| `04_temperature_products/spatial_july_20m_n_sites<N>` | Figure 8d |
| `05_prediction_intervals/prediction_interval_<site_id>_<year>_<d>m`, depth band below 5 m | Figure 9a |
| `05_prediction_intervals/prediction_interval_<site_id>_<year>_<d>m`, depth band 5 to below 10 m | Figure 9b |
| `05_prediction_intervals/prediction_interval_<site_id>_<year>_<d>m`, depth band 10 to below 20 m | Figure 9c |
| `05_prediction_intervals/prediction_interval_<site_id>_<year>_<d>m`, depth band 20 m and more | Figure 9d |

The names of the last twelve panels depend on the run:

- `lake_profile`: one waterbody per class of deepest observed depth, the one closest to the median of its class (ties by ascending `site_id`). `<D>` is its deepest observed depth.
- `spatial_july`: `<N>` is the number of waterbodies with a prediction at that depth.
- `prediction_interval`: for each depth band, the waterbody, year and depth `<d>` with the most observations in T (ties by ascending `site_id`, year and depth).

A panel is written only if its depth class, depth or depth band has data.

## Analysis

Run from the repository folder:

```
python -m analysis.export RUN --out OUT [--base DIR] [--observations FILE]
```

- `RUN` is the run folder. If it holds a `workflow_status.json`, the file must list all 12 commands.
- `--out OUT` is the analysis folder. It must not exist or must be empty.
- `--base` is the folder with `lake_metadata.csv` and `lake_temperature_observations.csv`. The default is `base_path` of the config.
- `--observations` is the observation file. The default is `observations_path` of the config.

The export reads the files of the run folder that are listed in `RUN_FILES` of `analysis/common.py`. It writes only into `OUT`:

- 12 CSV tables: `table_1.csv`, `table_2.csv`, `table_3.csv` and `table_S1.csv` to `table_S8.csv` (the tables of the paper and its supplement with these numbers), and `table_highest_rmse_profiles.csv` (the 10 profiles of T with the highest RMSE of the selected ensemble; a profile is one waterbody on one date). Every cell is text: a number is written in its rounded, printed form. A number that is not defined, for example a percentage of zero observations, is written as `NA`.
- `paper_numbers.json`: the numbers of the paper, as a list sorted by `id`. Each entry has 11 fields. `id`, `value`, `decimals`, `unit` and `text` (the printed form) give the number. A number that is not defined has the `value` `null` and the `text` `NA`. `sample` (the data it refers to), `stat_unit` (what is counted or averaged) and `n` (the counts behind it) give its basis. `rule` (how it is computed), `inputs` (the files it is computed from) and `script` (the analysis script) give its origin. To find a number of the paper, take the script of its section from the `analysis/` table in [Repository layout](#repository-layout) and look at the entries with that `script`.

The export writes `paper_numbers.json` last. If it stops before that, the tables written so far stay in `OUT`; empty `OUT` before running the command again. At its end the export prints how many tables and numbers it wrote and, if there are any, the ids of the numbers that are not defined.

The notebook runs the export after the workflow and writes to the analysis folder `MyDrive/Lake_Temperature_Analysis_<RUN_ID>`. Before it starts the workflow, it deletes the `table_*.csv` files and `paper_numbers.json` in that folder. Any other file in that folder makes the export stop. If only the export stops, correct the cause, set `START_MODULE = 6` and choose Run all: module 6 runs again and then the export.

## License

MIT License, see `LICENSE`.
