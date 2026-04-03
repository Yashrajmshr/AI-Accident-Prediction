import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ── Risk mappings (must match src/train.py) ──────────────────────────────────
ROAD_RISK    = {'National Highway': 3, 'State Highway': 2, 'Rural Road': 2, 'City/Urban Road': 1}
WEATHER_RISK = {'Foggy': 3, 'Rainy': 2, 'Cloudy': 1, 'Clear': 0}
TIME_RISK    = {'Night (12AM-6AM)': 3, 'Evening (6PM-12AM)': 2,
                'Afternoon (12PM-6PM)': 1, 'Morning (6AM-12PM)': 0}
VEHICLE_RISK = {'Two-Wheeler': 3, 'Truck/Lorry': 2, 'Auto-Rickshaw': 2,
                'Pedestrian': 2, 'Car': 1, 'Bus': 1}
AGE_RISK     = {'18-25': 3, '60+': 2, '26-35': 2, '36-45': 1, '46-60': 1}

def engineer_features(df):
    df = df.copy()
    df['Road_Risk']    = df['Road_Type'].map(ROAD_RISK)
    df['Weather_Risk'] = df['Weather_Conditions'].map(WEATHER_RISK)
    df['Time_Risk']    = df['Time_of_Day'].map(TIME_RISK)
    df['Vehicle_Risk'] = df['Primary_Vehicle'].map(VEHICLE_RISK)
    df['Age_Risk']     = df['Driver_Age_Group'].map(AGE_RISK)
    df['Speeding_Num'] = (df['Speeding'] == 'Overspeeding').astype(int)
    df['Total_Risk_Score'] = (
        df['Road_Risk'] +
        df['Weather_Risk'] * 1.5 +
        df['Time_Risk']  * 1.2 +
        df['Vehicle_Risk'] * 2 +
        df['Age_Risk']   * 0.8 +
        df['Speeding_Num'] * 2.5
    )
    return df

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="India AI Accident Predictor", page_icon="🚦", layout="centered")

st.title("🚦 AI Accident Severity Predictor (India)")
st.markdown("Predict the **severity** of road accidents based on real Indian traffic conditions.")

# ── Load model ────────────────────────────────────────────────────────────────
model_path   = 'models/accident_model.pkl'
encoder_path = 'models/preprocessing.pkl'

if os.path.exists(model_path) and os.path.exists(encoder_path):
    model          = joblib.load(model_path)
    label_encoders = joblib.load(encoder_path)
    all_features   = label_encoders['feature_order']
    categorical_features = ['State', 'Time_of_Day', 'Weather_Conditions',
                            'Road_Type', 'Primary_Vehicle', 'Driver_Age_Group', 'Speeding']

    # ── Input form ────────────────────────────────────────────────────────────
    st.subheader("Select Incident Parameters")
    col1, col2 = st.columns(2)

    with col1:
        state      = st.selectbox("🗺️ State",                  label_encoders['State'].classes_)
        time_of_day= st.selectbox("🕐 Time of Day",            label_encoders['Time_of_Day'].classes_)
        weather    = st.selectbox("🌦️ Weather Conditions",     label_encoders['Weather_Conditions'].classes_)
        road       = st.selectbox("🛣️ Road Type",              label_encoders['Road_Type'].classes_)

    with col2:
        vehicle    = st.selectbox("🚗 Primary Vehicle Involved",label_encoders['Primary_Vehicle'].classes_)
        age_group  = st.selectbox("👤 Driver Age Group",        label_encoders['Driver_Age_Group'].classes_)
        speeding   = st.radio("⚡ Speeding Status",             label_encoders['Speeding'].classes_)

    if st.button("🔍 Predict Severity", type="primary", use_container_width=True):
        # Build raw input row
        raw = pd.DataFrame({
            'State':               [state],
            'Time_of_Day':         [time_of_day],
            'Weather_Conditions':  [weather],
            'Road_Type':           [road],
            'Primary_Vehicle':     [vehicle],
            'Driver_Age_Group':    [age_group],
            'Speeding':            [speeding],
        })

        # Apply same feature engineering as training
        raw = engineer_features(raw)

        # Encode categoricals
        for col in categorical_features:
            raw[col] = label_encoders[col].transform(raw[col])

        # Reorder columns to match training
        X_input = raw[all_features]

        # Predict
        prediction      = model.predict(X_input)[0]
        prediction_prob = model.predict_proba(X_input)[0]
        predicted_class = label_encoders['Target'].inverse_transform([prediction])[0]
        classes         = label_encoders['Target'].classes_

        st.divider()
        st.subheader("📊 Prediction Result")

        if predicted_class == 'Minor':
            st.success(f"## ✅ Predicted Severity: **{predicted_class}**")
        elif predicted_class == 'Grievous':
            st.warning(f"## ⚠️ Predicted Severity: **{predicted_class}**")
        else:
            st.error(f"## ‼️ Predicted Severity: **{predicted_class}**")

        st.markdown("**Confidence Breakdown:**")
        for i, class_name in enumerate(classes):
            pct = float(prediction_prob[i]) * 100
            st.progress(float(prediction_prob[i]), text=f"{class_name}: {pct:.1f}%")

        # Show risk score breakdown
        st.divider()
        st.markdown("**Risk Score Breakdown:**")
        risk_col1, risk_col2 = st.columns(3)
        raw_display = pd.DataFrame({
            'Factor': ['Road Type', 'Weather', 'Time of Day', 'Vehicle', 'Driver Age', 'Speeding', '⭐ Total Risk'],
            'Score':  [
                ROAD_RISK[road], WEATHER_RISK[weather], TIME_RISK[time_of_day],
                VEHICLE_RISK[vehicle], AGE_RISK[age_group],
                2.5 if speeding == 'Overspeeding' else 0,
                round(float(raw['Total_Risk_Score'].values[0]), 2)
            ]
        })
        st.dataframe(raw_display, use_container_width=True, hide_index=True)

else:
    st.warning("⚠️ Model not found. Please run `python src/train.py` first.")

st.markdown("---")
st.caption("Based on Indian Ministry of Road Transport & Highways (MoRTH) accident statistics patterns.")

