import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

# Resolve project root directory
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Risk mappings (domain knowledge about Indian accidents) ──────────────────
ROAD_RISK    = {'National Highway': 3, 'State Highway': 2, 'Rural Road': 2, 'City/Urban Road': 1}
WEATHER_RISK = {'Foggy': 3, 'Rainy': 2, 'Cloudy': 1, 'Clear': 0}
TIME_RISK    = {'Night (12AM-6AM)': 3, 'Evening (6PM-12AM)': 2,
                'Afternoon (12PM-6PM)': 1, 'Morning (6AM-12PM)': 0}
VEHICLE_RISK = {'Two-Wheeler': 3, 'Truck/Lorry': 2, 'Auto-Rickshaw': 2,
                'Pedestrian': 2, 'Car': 1, 'Bus': 1}
AGE_RISK     = {'18-25': 3, '60+': 2, '26-35': 2, '36-45': 1, '46-60': 1}

def engineer_features(df):
    """Add numeric risk-score features derived from domain knowledge."""
    df = df.copy()
    df['Road_Risk']    = df['Road_Type'].map(ROAD_RISK)
    df['Weather_Risk'] = df['Weather_Conditions'].map(WEATHER_RISK)
    df['Time_Risk']    = df['Time_of_Day'].map(TIME_RISK)
    df['Vehicle_Risk'] = df['Primary_Vehicle'].map(VEHICLE_RISK)
    df['Age_Risk']     = df['Driver_Age_Group'].map(AGE_RISK)
    df['Speeding_Num'] = (df['Speeding'] == 'Overspeeding').astype(int)

    # Composite risk score — key discriminating feature
    df['Total_Risk_Score'] = (
        df['Road_Risk'] +
        df['Weather_Risk'] * 1.5 +
        df['Time_Risk']  * 1.2 +
        df['Vehicle_Risk'] * 2 +
        df['Age_Risk']   * 0.8 +
        df['Speeding_Num'] * 2.5
    )
    return df


def train_model():
    print("Loading dataset...")
    df = pd.read_csv(os.path.join(ROOT_DIR, 'data', 'indian_road_accidents.csv'))

    print(f"Dataset shape: {df.shape}")
    print("\nSeverity Distribution:")
    print(df['Accident_Severity'].value_counts())

    # ── Feature engineering ──────────────────────────────────────────────────
    print("\nEngineering features...")
    df = engineer_features(df)

    categorical_features = ['State', 'Time_of_Day', 'Weather_Conditions',
                            'Road_Type', 'Primary_Vehicle', 'Driver_Age_Group', 'Speeding']
    numeric_features = ['Road_Risk', 'Weather_Risk', 'Time_Risk',
                        'Vehicle_Risk', 'Age_Risk', 'Speeding_Num', 'Total_Risk_Score']
    all_features = categorical_features + numeric_features
    target = 'Accident_Severity'

    X = df[all_features].copy()
    y = df[target]

    # ── Encode categoricals ──────────────────────────────────────────────────
    print("Encoding features...")
    label_encoders = {}
    for col in categorical_features:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le

    y_le = LabelEncoder()
    y_enc = y_le.fit_transform(y)
    label_encoders['Target'] = y_le
    # Save feature list so app.py can replicate the same columns
    label_encoders['feature_order'] = all_features
    label_encoders['numeric_features'] = numeric_features

    # ── Train / Test split ───────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

    # ── XGBoost with scale_pos_weight equivalent via sample_weight ───────────
    print("\nTraining XGBoost Classifier...")
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              verbose=False)

    # ── Evaluation ───────────────────────────────────────────────────────────
    print("\n" + "="*55)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"  Overall Accuracy : {acc*100:.2f}%")
    target_names = list(y_le.inverse_transform(np.unique(y_enc)))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("="*55)

    # ── Feature importance ───────────────────────────────────────────────────
    importances = pd.Series(model.feature_importances_, index=all_features)
    print("\nTop-10 Feature Importances:")
    print(importances.nlargest(10).to_string())

    # ── Save artifacts ───────────────────────────────────────────────────────
    models_dir = os.path.join(ROOT_DIR, 'models')
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(model, os.path.join(models_dir, 'accident_model.pkl'))
    joblib.dump(label_encoders, os.path.join(models_dir, 'preprocessing.pkl'))
    print(f"\n✅ Model saved to '{models_dir}'.")

if __name__ == "__main__":
    train_model()
