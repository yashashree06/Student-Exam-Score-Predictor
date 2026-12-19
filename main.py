from enum import Enum
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd

app = FastAPI(title="Exam Score Prediction API", version="1.0")

# load once at startup
model = joblib.load("model.pkl")

# must match the training columns and their order exactly
COLUMNS = [
    "Study_Hours_Per_Day",
    "Attendance_Percentage",
    "AI_Tools_Usage_Hours",
    "Sleep_Hours_Per_Night",
    "Previous_GPA",
    "AI_Usage_Purpose_Direct Assignment Solving",
    "AI_Usage_Purpose_Not Used",
    "AI_Usage_Purpose_Summarization",
]


class Purpose(str, Enum):
    concept = "Concept Understanding"
    direct = "Direct Assignment Solving"
    not_used = "Not Used"
    summarization = "Summarization"


class StudentInput(BaseModel):
    study_hours_per_day: float = Field(..., ge=0, le=24)
    attendance_percentage: float = Field(..., ge=0, le=100)
    ai_tools_usage_hours: float = Field(..., ge=0, le=24)
    sleep_hours_per_night: float = Field(..., ge=0, le=24)
    previous_gpa: float = Field(..., ge=0, le=4)
    ai_usage_purpose: Purpose


class PredictionOut(BaseModel):
    predicted_final_exam_score: float


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOut)
def predict(d: StudentInput):
    try:
        row = {
            "Study_Hours_Per_Day": d.study_hours_per_day,
            "Attendance_Percentage": d.attendance_percentage,
            "AI_Tools_Usage_Hours": d.ai_tools_usage_hours,
            "Sleep_Hours_Per_Night": d.sleep_hours_per_night,
            "Previous_GPA": d.previous_gpa,
            "AI_Usage_Purpose_Direct Assignment Solving": int(d.ai_usage_purpose == Purpose.direct),
            "AI_Usage_Purpose_Not Used": int(d.ai_usage_purpose == Purpose.not_used),
            "AI_Usage_Purpose_Summarization": int(d.ai_usage_purpose == Purpose.summarization),
        }
        df = pd.DataFrame([row], columns=COLUMNS)  # enforces column order
        score = model.predict(df)[0]
        return {"predicted_final_exam_score": round(float(score), 2)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))