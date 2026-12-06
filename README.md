# AI Smart Home Energy Optimizer

An academic machine-learning prototype for estimating household electrical power consumption and generating practical energy-saving recommendations. The motivation was to explore whether data-driven predictions could help users understand consumption patterns in addition to simply monitoring electricity readings.

## Approach

- Combine household energy datasets and prepare time, lag, appliance and occupancy-related features.
- Explore LightGBM and XGBoost regression and conditional variational autoencoder (VAE) data augmentation.
- Combine the saved predictors using ensemble weights.
- Expose a Flask POST /predict endpoint and generate context-dependent suggestions through Gemini.

## Repository contents

| File | Purpose |
| --- | --- |
| [AI_model.ipynb](ENERGY_CONSERVATION_MODEL/AI_model.ipynb) | Data processing, feature engineering, training, augmentation and evaluation experiments |
| [app.py](ENERGY_CONSERVATION_MODEL/app.py) | Inference preprocessing, ensemble prediction and recommendation API |
| [Mini Project Report](Mini%20Project%20-%20Report.pdf) | Academic project documentation |
| [Mini Project PPT](Mini%20Project%20-%20PPT.pdf) | Presentation |

## Reproduction and current status

The notebook uses Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost and TensorFlow. The API additionally uses Flask, Flask-CORS and the Gemini SDK. Data and trained artifacts referenced by local paths are not included in this repository. To reproduce, obtain the datasets, adapt paths, rebuild the trained models and configure your own service credentials securely.

This is a prototype, not a deployed or independently validated energy-management system. Model predictions and generated advice do not by themselves establish measured household energy savings.
