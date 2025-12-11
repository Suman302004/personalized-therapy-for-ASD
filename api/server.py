from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import uvicorn
import uuid
import os
from reportlab.pdfgen import canvas

app = FastAPI()

# Allow requests from React
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Make sure reports folder exists
os.makedirs("reports", exist_ok=True)


@app.get("/")
def home():
    return {"message": "ASD Therapy API running!"}


# ---------------------------
# Dummy ML endpoints
# ---------------------------

@app.post("/api/facial-emotion")
async def facial_emotion(video: UploadFile = File(...)):
    return {"emotion_scores": {"happy": 0.3, "sad": 0.2, "neutral": 0.5}}

@app.post("/api/engagement")
async def engagement(video: UploadFile = File(...)):
    return {"engagement": 0.42}

@app.post("/api/eeg")
async def eeg(csv: UploadFile = File(...)):
    return {"attention": 0.33, "stress": 0.67}

@app.post("/api/speech-emotion")
async def speech_emotion(audio: UploadFile = File(...)):
    return {"emotion": "happy", "intensity": 0.55}

@app.post("/api/behavior")
async def behavior(video: UploadFile = File(...)):
    return {"behavior_score": 0.71}

@app.post("/api/qchat")
async def qchat(answers: str = Form(...)):
    return {"risk_score": 0.45}


# ---------------------------
# FINAL — Generate PDF (correct field names)
# ---------------------------
@app.post("/api/therapy/recommend")
async def therapy_recommend(
    facial: str = Form(...),
    engagement: str = Form(...),
    eeg: str = Form(...),
    speech: str = Form(...),
    behavior: str = Form(...),
    qchat: str = Form(...)
):
    file_id = str(uuid.uuid4())
    pdf_path = f"reports/{file_id}.pdf"

    # Create PDF
    c = canvas.Canvas(pdf_path)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(40, 800, "Therapy Recommendation Report")
    c.setFont("Helvetica", 11)

    c.drawString(40, 770, f"Facial Emotion: {facial}")
    c.drawString(40, 750, f"Engagement: {engagement}")
    c.drawString(40, 730, f"EEG: {eeg}")
    c.drawString(40, 710, f"Speech Emotion: {speech}")
    c.drawString(40, 690, f"Behavior: {behavior}")
    c.drawString(40, 670, f"Q-CHAT: {qchat}")

    c.drawString(40, 640, "Therapy Recommendations:")
    c.drawString(60, 620, "- ABA Therapy")
    c.drawString(60, 600, "- Speech-Language Therapy")
    c.drawString(60, 580, "- Parent Training Program")
    c.drawString(60, 560, "- Social Skills Development")

    c.save()

    return {
        "status": "success",
        "pdf_url": f"http://localhost:8000/reports/{file_id}.pdf"
    }


@app.get("/reports/{file_name}")
async def get_pdf(file_name: str):
    return FileResponse(f"reports/{file_name}", media_type="application/pdf")


if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
