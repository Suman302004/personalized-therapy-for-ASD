# src/endpoints_ml.py

from fastapi import APIRouter, UploadFile, File, HTTPException

router = APIRouter()

# --------------------------------------------------------------------
# FACIAL EMOTION (DUMMY INFERENCE)
# --------------------------------------------------------------------
@router.post("/facial-emotion")
async def detect_facial_emotion(video: UploadFile = File(...)):
    """
    Dummy facial emotion endpoint.
    Returns a static prediction for testing.
    """
    _ = await video.read()  # ensure upload works

    return {
        "emotion": "happy",
        "confidence": 0.92
    }


# --------------------------------------------------------------------
# ENGAGEMENT (DUMMY INFERENCE)
# --------------------------------------------------------------------
@router.post("/engagement")
async def detect_engagement(video: UploadFile = File(...)):
    _ = await video.read()

    return {
        "engagement": 2,   # high engagement
        "confidence": 0.88
    }


# --------------------------------------------------------------------
# EEG STATE (DUMMY INFERENCE)
# --------------------------------------------------------------------
@router.post("/eeg")
async def detect_eeg(csv: UploadFile = File(...)):
    _ = await csv.read()

    return {
        "eeg_state": 1   # 1 = stressed, 0 = calm
    }


# --------------------------------------------------------------------
# QCHAT SCORE (DUMMY)
# --------------------------------------------------------------------
@router.post("/qchat")
async def qchat_predict(answers: str = ""):
    return {
        "score": 7,
        "risk": "medium"
    }


# --------------------------------------------------------------------
# SPEECH EMOTION (DUMMY)
# --------------------------------------------------------------------
@router.post("/speech-emotion")
async def speech_emotion(audio: UploadFile = File(...)):
    _ = await audio.read()

    return {
        "speech_emotion": "calm",
        "speech_intensity": 0.72
    }
