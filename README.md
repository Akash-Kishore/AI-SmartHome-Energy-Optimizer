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

## Data, models, and services

The training notebook reads the [UCI Individual Household Electric Power Consumption dataset](https://doi.org/10.24432/C58K54) by Georges Hebrail and Alice Berard through household_power_consumption.txt. The exact distribution of the separate numbered residential CSV files and the provenance of the local sensor logs are not pinned in the checkout. Later notebook cells call [OpenWeather](https://openweathermap.org/current) and [WorldTimeAPI](https://worldtimeapi.org/) for context. The Flask entry point calls the [Gemini API](https://ai.google.dev/gemini-api/docs) through google-generativeai and requests gemini-2.0-flash. Model availability and a compatible SDK are external prerequisites. The training notebook uses the methods described by Chen and Guestrin in [XGBoost](https://doi.org/10.1145/2939672.2939785) and Ke et al. in [LightGBM](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). The project report and notebook preserve evaluation examples.

## Run the prototype

Use Jupyter for the training notebook and review its local paths and exploratory cells before running them. Training also uses Matplotlib and requests. The repository has no environment manifest, lockfile, or automated test suite. The API expects trusted local copies of lightgbm_augmented_model.txt, xgboost_model.json, ensemble_weights.json and metadata.pkl. Configure a private Gemini key such as <GEMINI_API_KEY> in a local copy of the API configuration. From the model directory, run `python app.py` and exercise POST /predict with a payload matching the handler. POST /reset clears the recommendation state. See the notebook for the prototype request flow. Neither training nor API commands were executed for this documentation audit.
