<div align="center">

<img src="./assets/banner.svg" alt="Aarogya Sahayak AI Animated Banner" width="100%" />

# Aarogya Sahayak AI

**AI-powered disease prediction, interactive symptom chatbot, regional outbreak tracking, and nearby hospital locator built with Streamlit and scikit-learn / XGBoost.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-006400?style=for-the-badge)
![Folium](https://img.shields.io/badge/Folium-Geo_Maps-77B829?style=for-the-badge)

</div>

---

## Features

- **Disease Prediction Engine (`train_disease_model.py`, `disease_predictor_v2.pkl`):** Trains and serves an ML classifier over `unified_disease_dataset.csv` and `disease_dataset_processed.csv`.
- **Interactive Symptom Chatbot (`chatbot.py`, `chat_features.py`):** Conversational symptom triage with high-risk condition warnings and follow-up guidance.
- **Regional Outbreak Visualization (`outbreaks.csv`, `hospital_reports.csv`):** Interactive Plotly analytics and Folium marker-cluster maps.
- **Nearby Hospital Finder (`hospitals.csv`):** Distance-ranked hospital lookup using Haversine coordinates.
- **Mobile PWA Support (`mobile_pwa.py`):** Responsive mobile-friendly wrapper for field health workers.

## Architecture

```mermaid
flowchart LR
    A[Patient / Health Worker] --> B[Streamlit Web & PWA UI]
    B --> C[Symptom Preprocessor]
    C --> D[XGBoost / Sklearn Model]
    B --> E[Symptom Chatbot]
    B --> F[Folium Outbreak & Hospital Map]
    D --> G[Prediction + Care Guidance]
```

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/jeromeprince777/aarogyasahayak-ai.git
cd aarogyasahayak-ai

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Re-preprocess data and retrain the model
python data_preprocessor.py
python train_disease_model.py

# 4. Launch the Streamlit application
streamlit run app.py
```

## Project Structure

| File | Purpose |
| :--- | :--- |
| `app.py` | Main Streamlit dashboard, dark UI theme, and geospatial map |
| `chatbot.py` / `chat_features.py` | Conversational symptom checker and triage logic |
| `data_preprocessor.py` | Cleans and encodes `unified_disease_dataset.csv` |
| `train_disease_model.py` | Trains and serializes `disease_predictor_v2.pkl` |
| `mobile_pwa.py` | Mobile PWA helpers |
| `*.csv` | Symptom, hospital, outbreak, and feedback datasets |

> **Disclaimer:** This project is an educational/hackathon prototype and must not be used as a substitute for professional medical diagnosis.
