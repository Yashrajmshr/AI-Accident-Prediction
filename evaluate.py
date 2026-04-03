import pandas as pd, numpy as np, os, joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

ROOT_DIR = r'd:\AI Accident Prediction'
ROAD_RISK    = {'National Highway': 3, 'State Highway': 2, 'Rural Road': 2, 'City/Urban Road': 1}
WEATHER_RISK = {'Foggy': 3, 'Rainy': 2, 'Cloudy': 1, 'Clear': 0}
TIME_RISK    = {'Night (12AM-6AM)': 3, 'Evening (6PM-12AM)': 2, 'Afternoon (12PM-6PM)': 1, 'Morning (6AM-12PM)': 0}
VEHICLE_RISK = {'Two-Wheeler': 3, 'Truck/Lorry': 2, 'Auto-Rickshaw': 2, 'Pedestrian': 2, 'Car': 1, 'Bus': 1}
AGE_RISK     = {'18-25': 3, '60+': 2, '26-35': 2, '36-45': 1, '46-60': 1}

df = pd.read_csv(os.path.join(ROOT_DIR, 'data', 'indian_road_accidents.csv'))
df['Road_Risk']        = df['Road_Type'].map(ROAD_RISK)
df['Weather_Risk']     = df['Weather_Conditions'].map(WEATHER_RISK)
df['Time_Risk']        = df['Time_of_Day'].map(TIME_RISK)
df['Vehicle_Risk']     = df['Primary_Vehicle'].map(VEHICLE_RISK)
df['Age_Risk']         = df['Driver_Age_Group'].map(AGE_RISK)
df['Speeding_Num']     = (df['Speeding'] == 'Overspeeding').astype(int)
df['Total_Risk_Score'] = (df['Road_Risk'] + df['Weather_Risk']*1.5 +
                          df['Time_Risk']*1.2 + df['Vehicle_Risk']*2 +
                          df['Age_Risk']*0.8 + df['Speeding_Num']*2.5)

le_dict      = joblib.load(os.path.join(ROOT_DIR, 'models', 'preprocessing.pkl'))
all_features = le_dict['feature_order']
cat_features = ['State','Time_of_Day','Weather_Conditions','Road_Type',
                'Primary_Vehicle','Driver_Age_Group','Speeding']

X = df[all_features].copy()
for col in cat_features:
    X[col] = le_dict[col].transform(X[col])
y = le_dict['Target'].transform(df['Accident_Severity'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model  = joblib.load(os.path.join(ROOT_DIR, 'models', 'accident_model.pkl'))
y_pred = model.predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%\n")
print(classification_report(y_test, y_pred, target_names=le_dict['Target'].classes_))
