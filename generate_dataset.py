import pandas as pd
import numpy as np
import os

def generate_indian_accident_data(num_records=50000):
    np.random.seed(42)

    # ── Indian traffic distributions (MoRTH-inspired) ────────────────────────
    states   = ['Tamil Nadu', 'Madhya Pradesh', 'Uttar Pradesh', 'Maharashtra',
                'Karnataka', 'Kerala', 'Rajasthan', 'Gujarat', 'Andhra Pradesh', 'Telangana']
    state_p  = [0.15, 0.12, 0.11, 0.10, 0.09, 0.09, 0.08, 0.07, 0.06, 0.13]

    times    = ['Morning (6AM-12PM)', 'Afternoon (12PM-6PM)', 'Evening (6PM-12AM)', 'Night (12AM-6AM)']
    time_p   = [0.20, 0.30, 0.35, 0.15]

    weathers = ['Clear', 'Rainy', 'Foggy', 'Cloudy']
    weather_p= [0.65, 0.15, 0.10, 0.10]

    roads    = ['National Highway', 'State Highway', 'City/Urban Road', 'Rural Road']
    road_p   = [0.35, 0.25, 0.25, 0.15]

    vehicles = ['Two-Wheeler', 'Car', 'Truck/Lorry', 'Bus', 'Auto-Rickshaw', 'Pedestrian']
    vehicle_p= [0.45, 0.25, 0.15, 0.05, 0.05, 0.05]

    ages     = ['18-25', '26-35', '36-45', '46-60', '60+']
    age_p    = [0.35, 0.35, 0.15, 0.10, 0.05]

    speedings = ['Overspeeding', 'Within Limit']
    speed_p   = [0.60, 0.40]

    # ── Risk score maps (same as train.py & app.py) ───────────────────────────
    ROAD_RISK    = {'National Highway': 3, 'State Highway': 2, 'Rural Road': 2, 'City/Urban Road': 1}
    WEATHER_RISK = {'Foggy': 3, 'Rainy': 2, 'Cloudy': 1, 'Clear': 0}
    TIME_RISK    = {'Night (12AM-6AM)': 3, 'Evening (6PM-12AM)': 2,
                    'Afternoon (12PM-6PM)': 1, 'Morning (6AM-12PM)': 0}
    VEHICLE_RISK = {'Two-Wheeler': 3, 'Truck/Lorry': 2, 'Auto-Rickshaw': 2,
                    'Pedestrian': 2, 'Car': 1, 'Bus': 1}
    AGE_RISK     = {'18-25': 3, '60+': 2, '26-35': 2, '36-45': 1, '46-60': 1}

    # ── Sample features ───────────────────────────────────────────────────────
    State               = np.random.choice(states,    num_records, p=state_p)
    Time_of_Day         = np.random.choice(times,     num_records, p=time_p)
    Weather_Conditions  = np.random.choice(weathers,  num_records, p=weather_p)
    Road_Type           = np.random.choice(roads,     num_records, p=road_p)
    Primary_Vehicle     = np.random.choice(vehicles,  num_records, p=vehicle_p)
    Driver_Age_Group    = np.random.choice(ages,      num_records, p=age_p)
    Speeding            = np.random.choice(speedings, num_records, p=speed_p)

    # ── Compute deterministic risk score ──────────────────────────────────────
    road_r    = np.array([ROAD_RISK[r]    for r in Road_Type])
    weather_r = np.array([WEATHER_RISK[w] for w in Weather_Conditions])
    time_r    = np.array([TIME_RISK[t]    for t in Time_of_Day])
    vehicle_r = np.array([VEHICLE_RISK[v] for v in Primary_Vehicle])
    age_r     = np.array([AGE_RISK[a]     for a in Driver_Age_Group])
    speed_r   = np.array([2.5 if s == 'Overspeeding' else 0 for s in Speeding])

    risk_score = (road_r +
                  weather_r * 1.5 +
                  time_r    * 1.2 +
                  vehicle_r * 2.0 +
                  age_r     * 0.8 +
                  speed_r)

    # Add small noise so boundary cases are realistic and not perfectly sharp
    noise      = np.random.normal(0, 0.8, num_records)
    risk_noisy = risk_score + noise

    # ── Map risk score → severity ─────────────────────────────────────────────
    # Thresholds tuned so ~30% Fatal / ~40% Grievous / ~30% Minor
    severity = np.where(risk_noisy >= 13.5, 'Fatal',
               np.where(risk_noisy >= 9.5,  'Grievous', 'Minor'))

    df = pd.DataFrame({
        'State':              State,
        'Time_of_Day':        Time_of_Day,
        'Weather_Conditions': Weather_Conditions,
        'Road_Type':          Road_Type,
        'Primary_Vehicle':    Primary_Vehicle,
        'Driver_Age_Group':   Driver_Age_Group,
        'Speeding':           Speeding,
        'Accident_Severity':  severity,
    })

    os.makedirs('data', exist_ok=True)
    df.to_csv('data/indian_road_accidents.csv', index=False)
    print(f"✅ Generated {num_records} records → 'data/indian_road_accidents.csv'")
    print("\nSeverity Distribution:")
    print(df['Accident_Severity'].value_counts())

if __name__ == "__main__":
    generate_indian_accident_data(50000)
