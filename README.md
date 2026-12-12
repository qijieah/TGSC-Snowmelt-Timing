# TGSC Snowmelt Timing

Research-support code for temperature-gated signed-curvature (TGSC) landmark identification and snowmelt timing prediction.

## Files

- `tgsc.py`: TGSC landmark identification, parameter selection and five-fold out-of-fold evaluation.
- `classical_local.py` and `neural_models.py`: six predictor implementations.
- `analysis.py`: association statistics, prediction and adaptation helpers, and joint conformal intervals.
- `model_config.json`: selected model hyperparameters.
- `smoke.py`: small-scale synthetic data test.

## Installation and testing

Use Python 3.10 and install the base dependencies:

```bash
python -m pip install -r requirements.txt
python smoke.py
```

The MLP module and MLP inference require a compatible PyTorch installation. XGBoost training requires xgboost. See the official PyTorch installation instructions for the appropriate CPU/GPU build.

Tested dependency versions: numpy 1.24.4, pandas 2.0.3, scipy 1.10.1, scikit-learn 1.3.2, joblib 1.4.2, torch 2.4.1.

## Data and models

This repository supports the main research methods. The public download archive contains synthetic examples and selected frozen seed-0 models. Research data are available subject to author authorization.

After extracting the public download, call `analysis.predict_frozen(model_path, x)` with an N-by-3 numeric feature array.

Model inputs are ordered as follows:

| Feature | Unit / scale |
| --- | --- |
| `ambient_C` | Ambient temperature (°C) |
| `heating_input` | Model-scale heating input, approximately 1.91 times the numerical HPD value in W/m² |
| `film_coefficient` | Convective heat-transfer coefficient (W/(m²·K)) |

For the primary-domain HPD levels, use the exact mapping below.

| HPD (W/m²) | 150 | 300 | 400 | 500 | 600 | 750 | 850 | 1000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `heating_input` | 286 | 573 | 764 | 955 | 1146 | 1433 | 1624 | 1910 |

Model outputs are Start and End times in minutes.

The companion model archive contains six frozen predictors for each supervision label. XGBoost model loading was tested with version 2.1.4.

## Downloads

- [Demonstration data and trained prediction models](https://github.com/qijieah/TGSC-Snowmelt-Timing/releases/tag/v1.0.0)
- [Research data](https://pan.baidu.com/s/1hf7S6PLTsRM0oR7NQF9ryA?pwd=97d4) (Access code: 97d4)

The research data archive password is available from the corresponding author upon request.
