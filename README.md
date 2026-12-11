
# Hotel Reservation Cancellation Prediction

A machine learning-based application that predicts hotel booking
cancellations and provides actionable insights to support customer
retention and revenue protection.

The project combines supervised machine learning, model comparison,
hyperparameter tuning, decision threshold optimization, and an
interactive Streamlit application.

## Features

- **Single Booking Prediction:** Predict cancellation probability
  using 17 booking-related features.
- **Risk Assessment:** Identify bookings with a high cancellation risk.
- **Actionable Insights:** Display key risk factors and recommendations
  based on booking risk.
- **Batch Prediction:** Upload a CSV file to evaluate multiple bookings.
- **Revenue Analysis:** Estimate revenue at risk from potential
  cancellations.
- **Downloadable Results:** Export batch prediction results.

## Technology Stack

- Python
- NumPy and Pandas
- Scikit-learn
- XGBoost
- Streamlit
- Plotly

## Machine Learning Workflow

1. Data exploration and preprocessing
2. Categorical feature encoding using OneHotEncoder
3. Model training and comparison
4. Stratified cross-validation
5. Hyperparameter tuning
6. Decision threshold optimization
7. Streamlit application development

Multiple classification models were evaluated, including Random Forest
and XGBoost. XGBoost was selected as the final model.

## Model Performance

**Final Model:** XGBoost Classifier

| Metric | Score |
|---|---:|
| Accuracy | 89.16% |
| Precision (Canceled) | 82.60% |
| Recall (Canceled) | 84.77% |
| F1-Score (Canceled) | 0.8367 |
| ROC-AUC | 0.9530 |
| Decision Threshold | 0.40 |

## Decision Threshold Optimization

The classification threshold was adjusted to 0.40 to improve the
identification of potential booking cancellations.

Bookings with a predicted cancellation probability of 40% or higher
are classified as likely to be canceled.

The objective is to balance precision and recall while identifying
more at-risk bookings, allowing hotels to take proactive measures.

## Project Structure

```text
hotel-reservation-prediction/
├── data/
├── notebooks/
├── app.py
├── preprocessor.pkl
├── xgb_model.json
├── threshold.pkl
├── metrics.json
├── requirements.txt
├── .gitignore
└── README.md
```

The training notebook contains the model development, evaluation,
comparison, and optimization experiments.


## Application Preview

### Dashboard

![Dashboard](screenshots/dashboard.png)

### Single Booking Prediction

![Prediction](screenshots/predict.png)
![Results](screenshots/results.png)

### Batch Prediction and Revenue Analysis

![Batch Prediction](screenshots/batch_predict.png)
![Risk](screenshots/risk_analysis.png)

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/MadhavJr19/hotel-reservation-prediction.git
cd hotel-reservation-prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit application

```bash
streamlit run app.py
```

## Business Use Cases

- Identify bookings with a high probability of cancellation.
- Support targeted customer retention strategies.
- Estimate potential revenue loss.
- Assist hotel managers with booking and revenue planning.

## Future Improvements

- Incorporate additional booking and customer behavior features.
- Monitor model performance on new booking data.
- Improve prediction explainability.
- Deploy the application as an accessible web service.

## Author

**Madhav J**

- [GitHub](https://github.com/MadhavJr19)
- [LinkedIn](https://linkedin.com/in/madhav-jr)
