# TimesFM notebooks

Open [05_timesfm_anomaly_detection.ipynb](05_timesfm_anomaly_detection.ipynb) for historical detrended Z-scores and zero-shot TimesFM forecast interval detection, plots, synthetic-event evaluation, and CSV/JSON/PNG export.

Use a separate Python 3.10 or 3.11 environment and install `requirements-timesfm.txt`. Select that environment as the notebook kernel. The notebook uses the legacy TimesFM 1.0 checkpoint/API to match the [upstream example](https://github.com/google-research/timesfm/blob/ea457bd17a31c7df4d392ceef30bcb170ae1272a/timesfm-forecasting/examples/anomaly-detection/detect_anomalies.py); `timesfm-forecasting` is an upstream directory, not a pip package. Model weights download from Hugging Face on first load. CPU is the default.

The notebook loads temperature data directly from the commit-pinned [upstream example dataset](https://github.com/google-research/timesfm/blob/ea457bd17a31c7df4d392ceef30bcb170ae1272a/timesfm-forecasting/examples/global-temperature/temperature_anomaly.csv) at commit `ea457bd17a31c7df4d392ceef30bcb170ae1272a`. Upstream describes these as NOAA monthly temperature anomalies for 2022–2024; the original repository is [Apache-2.0 licensed](https://github.com/google-research/timesfm/blob/ea457bd17a31c7df4d392ceef30bcb170ae1272a/LICENSE). Internet access is required to load the example data. Future observations in this notebook are synthetic, with three injected events. Dataset files and generated CSV, PNG, and JSON artifacts are excluded from this change; notebook execution outputs are cleared.

Historical Z-scores use the entire historical window and are retrospective. Forecast alerts use nominal 60% and 80% intervals and require validation/calibration for a real application. The notebook uses monthly frequency category 1 and identifies q10–q90 correctly as an 80% interval.

## Native covariate forecasting (TimesFM 3)

[06_timesfm_covariate_forecasting.ipynb](06_timesfm_covariate_forecasting.ipynb) adapts the [upstream retail covariate example](https://github.com/google-research/timesfm/blob/ea457bd17a31c7df4d392ceef30bcb170ae1272a/timesfm-forecasting/examples/covariates-forecasting/demo_covariates.py) into executable baseline and covariate forecasts. It includes synthetic weekly sales, past-only traffic, known future plans/calendar, one-hot store attributes, held-out metrics, plots, an optional promotion scenario, and exports. The synthetic components are not model explanations, and the scenario comparison is not causal inference.

Use **Python (TimesFM 3)** and install `requirements-timesfm3.txt` in a separate Python 3.11 environment. Do not upgrade the anomaly notebook's legacy environment to run this notebook. The 3.0 package exposes `TimesFM3Forecaster` through `timesfm3`; it does not use the legacy `TimesFm` constructor. Kernel creation commands are included in the notebook.

TimesFM 3.0 downloaded weights have a [separate non-commercial, non-production license](https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE). Checkpoint weights download on first load; generated CSV/JSON/PNG files go into `output/timesfm_covariates/`. Future target values are held out from inference and future traffic is excluded; prices/promotions are assumed known at the cutoff.

## Promotion plans and long horizons (TimesFM 3)

[08_timesfm_promotion_long_horizon.ipynb](08_timesfm_promotion_long_horizon.ipynb) borrows the scenarios in the [upstream promotion and synthetic curve demo](https://github.com/google-research/timesfm/blob/45fea6d91a83bdfdb15dfd536d6937c4d54d2568/timesfm3-usage/notebooks/promotion_and_synthetic_parity_demo.ipynb) and adds tests: no plan vs. correct vs. misdated promotion plans, zero to five past promotions, and 128-step forecasts against simple baselines. It uses the same **Python (TimesFM 3)** kernel as notebook 06 and the same non-commercial weights license. All data are synthetic, and it writes no files. Outputs are saved in the notebook.

## LoRA fine-tuning (TimesFM 2.5, Transformers + PEFT)

[07_timesfm_lora_finetuning.ipynb](07_timesfm_lora_finetuning.ipynb) adapts the [upstream fine-tuning example](https://github.com/google-research/timesfm/blob/ea457bd17a31c7df4d392ceef30bcb170ae1272a/timesfm-forecasting/examples/finetuning/finetune_lora.py). Use **Python (TimesFM LoRA)** and `requirements-timesfm-lora.txt` in a separate Python 3.11 environment. It uses `TimesFm2_5ModelForPrediction` from Transformers and PEFT rather than either installed `timesfm` API.

The default mode downloads the TimesFM 2.5 Transformers checkpoint and retail data, samples windows only from chronological training prefixes, selects an adapter on a separate validation horizon, reloads it, and compares it with the adapter-disabled base on independent test targets. CUDA is recommended; float32 CPU training is supported. Checkpoint revision and Transformers/PEFT versions are pinned. Outputs are limited to local adapter files under the ignored `output/timesfm_lora/` directory.

Set `SMOKE_TEST = True` for an offline check with a tiny randomly initialized TimesFM model and synthetic data. It exercises real LoRA training, validation, saving/reloading, and test forecasting; it does not measure pretrained checkpoint performance. Notebook execution outputs and generated CSV/PNG/JSON files are not committed.
