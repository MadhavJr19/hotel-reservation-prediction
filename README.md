# Hotel Reservation Cancellation Prediction

A Streamlit web application that predicts whether a hotel reservation is likely to be canceled using a trained XGBoost machine learning model.

## What It Does
* **Single Booking Prediction:** Enter 17 booking details (stay length, lead time, price, meal plan, room type, market segment, etc.) to get a cancellation probability and predicted outcome.
* **Actionable Insights:** Displays the main factors driving the booking's risk score and gives tailored recommendations based on the risk level (Revenue Protection, Retention Levers, or Upsell Opportunities).
* **Batch CSV Prediction:** Upload a CSV of multiple bookings to score them all at once, view revenue-at-risk summaries, and download the results.

## Model Details
* **Pipeline:** scikit-learn `Pipeline` combining a fitted preprocessor (`OneHotEncoder` + numeric features) with an XGBoost classifier.
* **Decision Threshold:** `0.40` (bookings with cancellation probability $\ge 40\%$ are flagged as *Canceled*).

## Project Files
* `app.py` — Main Streamlit application
* `preprocessor.pkl` — Fitted preprocessing pipeline
* `xgb_model.json` — Trained XGBoost model
* `threshold.pkl` — Saved decision threshold (`0.40`)
* `metrics.json` — Model evaluation metrics (optional)

## How to Run
1. Install the required packages:
   ```bash
   pip install streamlit pandas numpy scikit-learn xgboost plotly
   ```
2. Start the app:
   ```bash
   streamlit run app.py
   ```