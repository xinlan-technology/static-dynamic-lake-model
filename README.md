# Lake-aware deep learning for multi-state lake water temperature

This repository contains the code used to predict daily water temperature profiles (up to 70 m depth, 47 depth layers) across lakes in 11 U.S. states (MN, WI, MI, IL, IN, IA, OH, SD, ND, MO, AR) using deep learning models that combine static lake attributes, satellite embeddings, and dynamic meteorological forcing.

## Overview

The project combines four complementary data sources to produce lake-aware temperature predictions:

1. **Static features** — 13 HydroLAKES attributes (morphometry, watershed, location) describing each lake's intrinsic properties.
2. **Satellite embeddings** — 64-dimensional yearly embeddings derived from remote sensing, capturing lake-specific seasonal behavior.
3. **Dynamic meteorological forcing** — 30-day lookback of 7 NLDAS variables (shortwave, longwave, air temperature, humidity, wind, rain, snow).
4. **GLM simulation data** — used for pretraining before fine-tuning on observations.

The model architecture features:

- **Lake-type classification** from static features + embeddings (soft assignment over 11 latent lake types).
- **FiLM modulation** of weather-encoded features based on lake-type probabilities, enabling lake-aware temperature prediction.
- **Four encoder variants** for the meteorological sequence (LSTM, Transformer, CNN-LSTM, Attention-LSTM).
- **Depth-wise weighted ensemble** that learns per-depth blending weights across the four encoders.
- **SHAP analysis** (individual and physics-grouped) for feature importance attribution.
- **Full spatiotemporal simulation** across all common lakes for 2017–2021 (May–October).

## Repository Structure

```
static-dynamic-lake-model/
├── config.py                  # All configuration (paths, hyperparameters, training setup)
├── data_loader.py             # Multi-state data loading (GLM, observations, embeddings, metadata)
├── preprocessor.py            # NLDAS meteorological data processing with caching
├── dataset.py                 # PyTorch Dataset/DataLoader + normalization + train/val/test split
├── model.py                   # LakeTemperatureModel + 4 encoder variants + MaskedMSELoss
├── trainer.py                 # Two-stage training (GLM pretrain → observation fine-tune)
├── model_optimizer.py         # Optuna hyperparameter search (per encoder type)
├── ensemble.py                # DepthWiseEnsemble module
├── ensemble_data_prep.py      # Collect base-model predictions into ensemble inputs
├── ensemble_train.py          # Train the depth-wise ensemble
├── simulation.py              # Full spatiotemporal simulation pipeline
├── shap_analysis.py           # Individual (84-feature) + grouped (8-group) SHAP analyses
├── plot_performance.py        # Depth-RMSE, ensemble weights, lake-attribute scatter plots
├── plot_shap.py               # SHAP heatmaps + correlation matrices
├── plot_simulation.py         # Thermal stratification heatmap, spatial maps, lake profiles
└── visualization.py           # Study-area map and attribute histograms
```

## Environment and Data Setup

This repository was developed primarily for Google Colab + Google Drive.

Required input data (all paths are configured in [config.py](config.py)):

- **Lake metadata** — `lake_metadata.csv` with NLDAS filepath references
- **HydroLAKES attributes** — `lakes_matched_hydrolakes.csv`
- **GLM predictions** — per-state netCDF files `lake_temp_preds_GLM_NLDAS_<STATE>.nc`
- **NLDAS meteorological data** — `NLDAS_x[...]_y[...].csv` files under `meteorological_inputs_NLDAS_1/2`
- **Satellite embeddings** — yearly CSV files `lake_embeddings_<YEAR>.csv` (2017–2021)
- **Observations** — `observations_filtered.csv` (70% coverage, no interpolation)

Before running the scripts:

1. Mount Google Drive in Colab.
2. Update the hard-coded paths in [config.py](config.py) to match your Drive structure:
   - `base_path`, `embedding_path`, `nldas_path`, `output_path`
   - `hydrolakes_path`, `interpolated_data_path`

## Requirements

- Python 3.8+
- PyTorch
- Optuna
- SHAP
- xarray (for NetCDF GLM files)
- numpy, pandas
- matplotlib
- geopandas, contextily (for spatial plots)
- tqdm

## Recommended Execution Order

### 1. Base model training (Optuna + full training per encoder)

Run the four encoders one by one in the same notebook/script, or launch them as separate Colab jobs:

```python
from config import Config
from model_optimizer import HyperparameterOptimizer

for encoder in ['lstm', 'transformer', 'cnn_lstm', 'attention_lstm']:
    config = Config()
    optimizer = HyperparameterOptimizer(config, encoder_type=encoder, n_trials=50)
    best_params = optimizer.optimize()
    optimizer.train_best_model(best_params)
```

This produces:
- `best_params_<encoder>.json` — Optuna-selected hyperparameters
- `model_<encoder>.pth` — trained checkpoint (final weights at training termination; if early stopping is triggered, this is the last checkpoint before stopping)

### 2. Depth-wise ensemble

```bash
python ensemble_train.py
```

Produces `ensemble_results/ensemble_model.pth` and `learned_weights.csv`.

### 3. Performance visualization

```bash
python plot_performance.py
```

Produces `depth_rmse.png`, `ensemble_weights.png`, `sample_distribution.png`, and 6 scatter plots (by latitude, depth, area, elevation, volume, residence time).

### 4. SHAP analysis and plots

```bash
python shap_analysis.py
python plot_shap.py
```

Produces per-encoder SHAP CSVs (84 features × 11 depths + 8 physics-grouped), correlation matrices, and heatmaps.

### 5. Spatiotemporal simulation and plots

```bash
python simulation.py
python plot_simulation.py
```

Produces daily predictions for all common lakes (2017–2021, May–October), plus thermal stratification heatmap, monthly spatial maps, individual lake profiles, and delta-T vs. lake-attribute plots.

### 6. Study area map

```bash
python visualization.py
```

Produces `study_area_combined.png`.

## Notes

- **Data splitting**: 80/10/10 train/val/test split by lake (not by date), ensuring the test set contains lakes never seen during training.

- **Validation usage**: The validation set is used for early stopping and hyperparameter selection. Saved model checkpoints correspond to the final weights at training termination rather than a separately reloaded "best epoch" checkpoint.

- **Depth grid**: The 47-layer grid is non-uniform: 0–10 m at 0.5 m spacing (21 layers), 10–20 m at 1 m (10 layers), 20–40 m at 2 m (10 layers), 40–70 m at 5 m (6 layers). Code that references depth values should always use `data['depth_grid'][idx]` rather than assuming uniform spacing.
