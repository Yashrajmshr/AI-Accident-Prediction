# 🚦 AI Accident Severity Predictor (India)

This project is a Machine Learning-based tool that predicts the severity of road accidents in India using authentic-looking synthetic data based on Indian Ministry of Road Transport and Highways (MoRTH) statistics.

## ✨ Features

- **XGBoost Classifier**: A high-accuracy model (86.08%) trained to identify accident trends.
- **Risk Score Analysis**: Incorporates domain expertise (Road Type, Weather, Time, Vehicle, Speeding, Driver Age) into numeric features for better signal.
- **Streamlit Web Application**: An interactive UI for real-time predictions and confidence breakdown.
- **Deterministic Data Synthesis**: A custom script to generate large-scale datasets with realistic correlations.

## 🏗️ Project Structure

```text
├── app.py                   # Streamlit web application
├── generate_dataset.py      # Dataset generation script
├── evaluate.py              # Model evaluation and metrics script
├── requirements.txt         # Project dependencies
├── models/                  # Trained model and encoders (ignored by Git)
├── data/                    # Generated datasets (ignored by Git)
└── src/
    └── train.py             # Advanced training pipeline using XGBoost
```

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- pip

### Installation

1. Clone the repository:
   ```bash
   git clone <repository_url>
   cd AI-Accident-Prediction
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Generate the dataset and train the model:
   ```bash
   python generate_dataset.py
   python src/train.py
   ```

### Running the App

```bash
streamlit run app.py
```

## 📊 Model Performance

- **Accuracy**: 86.08%
- **Metrics**: High precision and recall for all severity classes (Minor, Grievous, Fatal) due to specialized risk-scoring.

## ⚖️ Disclaimer

The dataset used is synthetically generated for educational purposes based on general trends. Real-world applications should be trained on verified government datasets.
