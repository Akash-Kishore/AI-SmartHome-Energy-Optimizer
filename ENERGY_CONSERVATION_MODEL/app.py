# -*- coding: utf-8 -*-
from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
import pickle
import json
import os
import google.generativeai as genai
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# === Load Paths ===
models_dir = r'C:\\Users\\akash\\Downloads\\ENERGY_CONSERVATION_MODEL\\models'
lgb_model_path = os.path.join(models_dir, 'lightgbm_augmented_model.txt')
xgb_model_path = os.path.join(models_dir, 'xgboost_model.json')
ensemble_weights_path = os.path.join(models_dir, 'ensemble_weights.json')
metadata_path = os.path.join(models_dir, 'metadata.pkl')
flag_file = os.path.join(models_dir, 'recommendation_flag.txt')
initial_recommendation_file = os.path.join(models_dir, 'initial_recommendation.txt')

# === Load Metadata ===
with open(metadata_path, 'rb') as f:
    metadata = pickle.load(f)
lgb_features = metadata['lgb_features']
categorical_features = metadata['categorical_features']
type_categories = metadata['type_categories']
appliance_label_categories = metadata['appliance_label_categories']
print(f"Type Categories: {type_categories}")
print(f"Appliance_Label Categories: {appliance_label_categories}")

# === Load Ensemble Weights ===
with open(ensemble_weights_path, 'r') as f:
    ensemble_weights = json.load(f)
best_weight_lgb = ensemble_weights['best_weight_lgb']
best_weight_xgb = ensemble_weights['best_weight_xgb']

# === Load Models ===
lgb_model = lgb.Booster(model_file=lgb_model_path)
xgb_model = xgb.Booster()
xgb_model.load_model(xgb_model_path)

# === Configure Gemini ===
genai.configure(api_key='AIzaSyBL65HemnjsMuqF6iMGAmyEck1HVWH7s7A')
gemini_model = genai.GenerativeModel('gemini-2.0-flash')

# === Preprocessing ===
def preprocess_data(df):
    df['TS'] = pd.to_datetime(df['TS'])
    df['hour'] = df['TS'].dt.hour
    df['day_of_week'] = df['TS'].dt.dayofweek
    df['month'] = df['TS'].dt.month
    df['is_winter'] = df['month'].isin([12, 1, 2]).astype(int)
    df['is_summer'] = df['month'].isin([3, 4, 5]).astype(int)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

    df['prev_global_active_power_1'] = df['Global_active_power'].shift(1).fillna(df['Global_active_power'].mean())
    df['prev_global_active_power_2'] = df['Global_active_power'].shift(2).fillna(df['Global_active_power'].mean())
    df['prev_global_active_power_3'] = df['Global_active_power'].shift(3).fillna(df['Global_active_power'].mean())
    df['rolling_avg_global_active_power'] = df['Global_active_power'].rolling(window=3, min_periods=1).mean()

    df['voltage_occupancy'] = df['Voltage'] * df['Occupancy']
    df['sub2_sub3_ratio'] = df['Sub_metering_2'] / (df['Sub_metering_3'] + 1e-6)
    df['temp_humidity'] = df['Temp_C'] * df['Humidity_%'] / 100
    df['temp_occupancy'] = df['Temp_C'] * df['Occupancy']
    df['sub1_outage'] = df['Sub_metering_1'] * df['Outage']
    df['Festival'] = df['Festival'].astype(int)

    # === Categories ===
    df['Type'] = pd.Categorical(df['Type'], categories=type_categories)
    df['Appliance_Label'] = pd.Categorical(df['Appliance_Label'], categories=appliance_label_categories)
    print(df[['Type', 'Appliance_Label']].head())
    return df

# === Prediction ===
def predict_energy(df):
    expected_features = lgb_features + categorical_features
    X_lgb = df[expected_features]
    y_pred_lgb = lgb_model.predict(X_lgb)

    # XGBoost needs int codes!
    X_xgb = df[lgb_features].copy()
    X_xgb['Type'] = df['Type'].cat.codes
    X_xgb['Appliance_Label'] = df['Appliance_Label'].cat.codes
    print(X_xgb[['Type', 'Appliance_Label']].head())

    X_xgb_dmatrix = xgb.DMatrix(X_xgb)
    y_pred_xgb = xgb_model.predict(X_xgb_dmatrix)

    return best_weight_lgb * y_pred_lgb + best_weight_xgb * y_pred_xgb

# === Endpoint ===
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1️⃣ Get JSON input and parse
        data = request.get_json(force=True)
        df = pd.DataFrame(data)

        # 2️⃣ Preprocess input data
        df = preprocess_data(df)

        # 3️⃣ Run prediction
        predictions = predict_energy(df)

        # 4️⃣ Compute sub_meter_sum robustly
        sub_meter_sum = (
            df['Sub_metering_1'].iloc[0]
            + df['Sub_metering_2'].iloc[0]
            + df['Sub_metering_3'].iloc[0]
        )
        if 'Sub_metering_4' in df.columns:
            sub_meter_sum += df['Sub_metering_4'].iloc[0]

        # 5️⃣ ✅ Build Gemini prompt
        prompt = (
            f"Timestamp: {df['TS'].iloc[0]}\n"
            f"Predicted Global Active Power: {predictions[0]:.3f} kW.\n"
            f"Sub-meter sum: {sub_meter_sum:.3f} kW.\n\n"
            f"Details:\n"
            f"- Voltage: {df['Voltage'].iloc[0]} V\n"
            f"- Sub_metering_1 (Refrigerator): {df['Sub_metering_1'].iloc[0]:.3f} kW\n"
            f"- Sub_metering_2 (Lighting): {df['Sub_metering_2'].iloc[0]:.3f} kW\n"
            f"- Sub_metering_3 (AC/Fan): {df['Sub_metering_3'].iloc[0]:.3f} kW\n"
            f"- Temperature: {df['Temp_C'].iloc[0]} °C\n"
            f"- Humidity: {df['Humidity_%'].iloc[0]} %\n"
            f"- Occupancy: {df['Occupancy'].iloc[0]}\n"
            f"- Outage: {'Yes' if df['Outage'].iloc[0] == 1 else 'No'}\n"
            f"- Festival: {'Yes' if df['Festival'].iloc[0] == 1 else 'No'}\n"
            f"- Type: {df['Type'].iloc[0]}\n"
            f"- Appliance Label: {df['Appliance_Label'].iloc[0]}\n"
            f"- Time of Day: {df['TS'].iloc[0].hour if 'TS' in df.columns else 'Unknown'}\n"
            f"- House Size: {data[0].get('house_size', 1500)} sq ft\n"
            f"- Number of Occupants: {data[0].get('num_occupants', 4)}\n"
            f"- Previous Usage: {data[0].get('previous_usage', 'Not available')}\n\n"
            f"Please provide a clear, practical, household-friendly recommendation to reduce the predicted energy usage. "
            f"Address how the user can adjust usage of the AC/Fan, refrigerator, lights, or TV, "
            f"and consider weather, occupancy, time of day, and festival context. "
            f"Keep it easy to follow and relevant for an average household."
        )

        # 6️⃣ ✅ Call Gemini
        response = gemini_model.generate_content(prompt)
        recommendation = response.text.strip()

        # 7️⃣ Return final response
        return jsonify({
            'predictions': predictions.tolist(),
            'sub_meter_sum': float(sub_meter_sum),
            'recommendation': recommendation
        })

    except Exception as e:
        print(str(e))
        return jsonify({'error': str(e)}), 500


# === Reset ===
@app.route('/reset', methods=['POST'])
def reset():
    if os.path.exists(flag_file):
        os.remove(flag_file)
    if os.path.exists(initial_recommendation_file):
        os.remove(initial_recommendation_file)
    return jsonify({'message': 'Reset successful'})

# === Run ===
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
