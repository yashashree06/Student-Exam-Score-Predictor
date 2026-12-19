# Student Exam Score Predictor: ML Model with FastAPI & Docker

An end-to-end machine learning project that predicts a student's **final exam score** from their study habits and how they use AI tools. The trained model is served through a **FastAPI** REST API and packaged with **Docker**.

## Overview

- **Task:** Regression, predicting `Final_Exam_Score` (0 to 100)
- **Dataset:** 5,000 student records (`student_study_habits_ai_impact.csv`)
- **Model:** scikit-learn Pipeline (`StandardScaler` + `LinearRegression`)
- **Serving:** FastAPI with Pydantic input validation
- **Deployment:** Docker container, Uvicorn on port `7860`

## Features Used

| Feature | Description | Valid range |
|---|---|---|
| `study_hours_per_day` | Hours studied daily | 0 to 24 |
| `attendance_percentage` | Class attendance | 0 to 100 |
| `ai_tools_usage_hours` | Daily hours spent on AI tools | 0 to 24 |
| `sleep_hours_per_night` | Average nightly sleep | 0 to 24 |
| `previous_gpa` | Previous GPA | 0 to 4 |
| `ai_usage_purpose` | Why the student uses AI | `Concept Understanding`, `Direct Assignment Solving`, `Summarization`, `Not Used` |

## Methodology

1. **Cleaning:** 75 missing values in each of five numeric columns were filled with the column median. No duplicate rows were found. `Student_ID` was dropped.
2. **Encoding:** `AI_Usage_Purpose` was one-hot encoded with `drop_first=True` (*Concept Understanding* is the baseline category).
3. **Split:** 80% train / 20% test (`random_state=42`).
4. **Model:** A Pipeline of `StandardScaler` and `LinearRegression`, so the same scaling is applied at prediction time.
5. **Export:** Saved with `joblib` as `model.pkl`.

## Results

| Metric | Value |
|---|---|
| 5-fold CV R² (train) | 0.842 (std 0.006) |
| Train R² | 0.8435 |
| Test R² | **0.8398** |
| Test RMSE | 4.78 |
| Test MAE | 3.80 |

Train and test R² are nearly identical and cross-validation variance is low, so the model generalizes well.

**Key insight:** study hours per day is by far the strongest predictor, followed by previous GPA and attendance. Using AI to directly solve assignments is associated with lower scores compared to using it for concept understanding. These are correlations in the dataset, not proof of causation.

## Project Structure

```
.
├── main.py            # FastAPI application
├── model.pkl          # Trained scikit-learn pipeline
├── Project_3.ipynb    # Data cleaning, training and evaluation
├── requirements.txt   # Python dependencies
├── Dockerfile         # Container image definition
└── .dockerignore      # Files excluded from the image
```

## Getting Started

### Requirements

Create a `requirements.txt` like this (pin `scikit-learn` to the version you trained with, since pickled models can break across versions):

```
fastapi
uvicorn
pydantic
pandas
scikit-learn
joblib
```

### Run locally

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 7860
```

### Run with Docker

```bash
docker build -t exam-score-api .
docker run -p 7860:7860 exam-score-api
```

The API is then available at `http://localhost:7860`, with interactive docs at `http://localhost:7860/docs`.

## API Reference

### `GET /`

Health check.

```json
{ "status": "ok" }
```

### `POST /predict`

**Request**

```json
{
  "study_hours_per_day": 5,
  "attendance_percentage": 85,
  "ai_tools_usage_hours": 1.5,
  "sleep_hours_per_night": 7,
  "previous_gpa": 3.2,
  "ai_usage_purpose": "Concept Understanding"
}
```

**Response**

```json
{ "predicted_final_exam_score": 78.42 }
```

**Example with curl**

```bash
curl -X POST http://localhost:7860/predict \
  -H "Content-Type: application/json" \
  -d '{"study_hours_per_day":5,"attendance_percentage":85,"ai_tools_usage_hours":1.5,"sleep_hours_per_night":7,"previous_gpa":3.2,"ai_usage_purpose":"Concept Understanding"}'
```

Invalid input (for example attendance above 100 or an unknown purpose) returns a `422` validation error.

## Limitations & Future Work

- Linear regression assumes linear relationships; tree-based models (Random Forest, Gradient Boosting) with hyperparameter tuning could improve accuracy.
- Missing values were imputed before the train/test split; moving imputation into the Pipeline (`SimpleImputer`) would avoid minor data leakage.
- Predictions are not clamped to the 0 to 100 range.
- Add automated tests, CI, and prediction monitoring.

## Tech Stack

Python, pandas, NumPy, scikit-learn, Seaborn, Matplotlib, FastAPI, Pydantic, Uvicorn, Docker
