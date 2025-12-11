# src/endpoints_ml.py
"""
Lightweight ML inference endpoints.
Uses:
 - asd_vee_model.h5         (facial emotion)
 - daisee_model_fast.h5     (engagement)
 - eeg_simple_model.pkl     (eeg inference)
 - qchat_model.pkl + qchat_scaler.pkl (qchat scoring)
Models are expected in the project models/ directory.
If a model is missing the endpoint will return a helpful 501 error.
"""

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
import os, io, tempfile, numpy as np, joblib, json
from typing import Optional

# Optional heavy libs loaded only when needed
try:
    import cv2
except Exception:
    cv2 = None

try:
    import librosa
except Exception:
    librosa = None

try:
    from tensorflow.keras.models import load_model as keras_load_model
except Exception:
    keras_load_model = None

router = APIRouter()
ROOT = os.path.dirname(__file__)
MODEL_DIR = os.path.normpath(os.path.join(ROOT, "..", "models"))

os.makedirs(MODEL_DIR, exist_ok=True)

def model_path(name):
    return os.path.join(MODEL_DIR, name)

def check_file_exists(path):
    return os.path.exists(path)

# -------------------------
# Utility: save upload to temp file
# -------------------------
def save_upload_to_temp(upload: UploadFile):
    suffix = os.path.splitext(upload.filename)[1] or ""
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    with open(tmp_path, "wb") as f:
        f.write(upload.file.read())
    return tmp_path

# -------------------------
# Endpoint: list available models
# -------------------------
@router.get("/ml/available-models")
def available_models():
    found = []
    for r, _, files in os.walk(MODEL_DIR):
        for f in files:
            found.append(os.path.join(r, f))
    return {"models_found": found, "expected_dir": MODEL_DIR}

# -------------------------
# Facial emotion (video) - uses asd_vee_model.h5
# -------------------------
@router.post("/facial-emotion")
async def facial_emotion(video: UploadFile = File(...)):
    # Check prerequisites
    model_file = model_path("asd_vee_model.h5")
    if not check_file_exists(model_file):
        return JSONResponse(
            status_code=501,
            content={
                "error": "model_not_found",
                "required": model_file,
                "message": "Place your Keras .h5 facial emotion model at this path."
            }
        )

    if cv2 is None or keras_load_model is None:
        raise HTTPException(status_code=500, detail="Server missing dependencies (opencv-python, tensorflow).")

    # Save uploaded video to temp file
    tmp_video = save_upload_to_temp(video)

    # Load model
    model = keras_load_model(model_file)

    # Read frames (sample every Nth frame to keep inference light)
    cap = cv2.VideoCapture(tmp_video)
    frames = []
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sample_step = max(1, frame_count // 16) if frame_count>0 else 1
    idx = 0
    while True:
        ret, frm = cap.read()
        if not ret:
            break
        if idx % sample_step == 0:
            # expected model input may vary — we assume 48x48 grayscale or 64x64 RGB
            frm_small = cv2.resize(frm, (64,64))
            frm_rgb = cv2.cvtColor(frm_small, cv2.COLOR_BGR2RGB)
            frames.append(frm_rgb.astype(np.float32)/255.0)
        idx += 1
    cap.release()
    os.remove(tmp_video)

    if len(frames) == 0:
        raise HTTPException(status_code=400, detail="No usable frames in video")

    X = np.stack(frames, axis=0)  # (T, H, W, C)
    # If model expects batch of images, we will predict per-frame then average scores
    try:
        preds = model.predict(X, verbose=0)  # shape (T, num_classes) or (T, )
    except Exception as e:
        # fallback: try predicting on single resized frame
        preds = model.predict(np.expand_dims(X[0], axis=0), verbose=0)

    # Normalize preds to average score per class
    preds_arr = np.asarray(preds)
    if preds_arr.ndim == 1:
        # regression style output -> take mean
        score = float(np.mean(preds_arr))
        emotion = "score"
        return {"emotion": emotion, "score": score}
    else:
        mean_scores = preds_arr.mean(axis=0)
        top_idx = int(np.argmax(mean_scores))
        # we don't know class mapping. Return scores and top index.
        return {
            "top_index": top_idx,
            "scores": mean_scores.tolist(),
            "note": "Model returned class index — map indices to labels in your training pipeline"
        }

# -------------------------
# Engagement (video) - uses daisee_model_fast.h5
# -------------------------
@router.post("/engagement")
async def engagement(video: UploadFile = File(...)):
    model_file = model_path("daisee_model_fast.h5")
    if not check_file_exists(model_file):
        return JSONResponse(
            status_code=501,
            content={
                "error": "model_not_found",
                "required": model_file,
                "message": "Place your Keras DAiSEE model at this path for engagement inference."
            }
        )

    if cv2 is None or keras_load_model is None:
        raise HTTPException(status_code=500, detail="Server missing dependencies (opencv-python, tensorflow).")

    tmp_video = save_upload_to_temp(video)

    model = keras_load_model(model_file)

    cap = cv2.VideoCapture(tmp_video)
    frames = []
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sample_step = max(1, frame_count // 16) if frame_count>0 else 1
    idx = 0
    while True:
        ret, frm = cap.read()
        if not ret:
            break
        if idx % sample_step == 0:
            frm_small = cv2.resize(frm, (64,64))
            frm_rgb = cv2.cvtColor(frm_small, cv2.COLOR_BGR2RGB)
            frames.append(frm_rgb.astype(np.float32)/255.0)
        idx += 1
    cap.release()
    os.remove(tmp_video)

    if len(frames) == 0:
        raise HTTPException(status_code=400, detail="No usable frames in video")

    X = np.stack(frames, axis=0)
    try:
        preds = model.predict(X, verbose=0)
    except Exception:
        preds = model.predict(np.expand_dims(X[0], axis=0), verbose=0)

    preds_arr = np.asarray(preds)
    if preds_arr.ndim == 1:
        val = float(np.mean(preds_arr))
        return {"engagement_score": val}
    else:
        mean_scores = preds_arr.mean(axis=0).tolist()
        # DAiSEE usually has 4 classes: 0..3. Return averaged class probabilities and argmax.
        top_class = int(np.argmax(mean_scores))
        return {"engagement_class": top_class, "probs": mean_scores}

# -------------------------
# EEG CSV upload -> simple features -> predict using eeg_simple_model.pkl
# -------------------------
@router.post("/eeg")
async def eeg(csv_file: UploadFile = File(...)):
    model_file = model_path("eeg_simple_model.pkl")
    if not check_file_exists(model_file):
        return JSONResponse(
            status_code=501,
            content={
                "error": "model_not_found",
                "required": model_file,
                "message": "Place your EEG sklearn model at this path (eeg_simple_model.pkl)."
            }
        )

    # Read CSV into numpy array (assume header + numeric columns)
    content = await csv_file.read()
    try:
        import pandas as pd
    except Exception:
        raise HTTPException(status_code=500, detail="server missing pandas")

    df = pd.read_csv(io.BytesIO(content))
    # Simple features: per-column mean, std
    feats = []
    for col in df.columns:
        try:
            arr = pd.to_numeric(df[col], errors='coerce').fillna(0).values
            feats.append(arr.mean())
            feats.append(arr.std())
        except Exception:
            feats.append(0.0)
            feats.append(0.0)
    X = np.array(feats).reshape(1, -1)

    # Load model
    model = joblib.load(model_file)
    try:
        pred = model.predict(X)
        prob = None
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(X).tolist()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"model prediction failed: {e}")

    return {"prediction": pred.tolist() if hasattr(pred, "__iter__") else float(pred), "probabilities": prob}

# -------------------------
# QCHAT scoring endpoint (expects JSON answers or form data)
# -------------------------
@router.post("/qchat")
async def qchat(answers: Optional[str] = Form(None)):
    """
    Accepts 'answers' as JSON string (from frontend formData). Uses qchat_model.pkl + qchat_scaler.pkl if present.
    """
    model_file = model_path("qchat_model.pkl")
    scaler_file = model_path("qchat_scaler.pkl")

    if not check_file_exists(model_file) or not check_file_exists(scaler_file):
        return JSONResponse(
            status_code=501,
            content={
                "error": "model_not_found",
                "required": [model_file, scaler_file],
                "message": "Place qchat_model.pkl and qchat_scaler.pkl in models/ to enable QCHAT scoring."
            }
        )

    if answers is None:
        raise HTTPException(status_code=400, detail="answers field is required (JSON string)")

    try:
        answers_json = json.loads(answers)
    except Exception:
        raise HTTPException(status_code=400, detail="answers must be a JSON string")

    # Convert answers_json to feature vector — this depends on your training code.
    # We'll assume answers_json is a dict of numeric answers or a list of ints in order.
    if isinstance(answers_json, dict):
        vals = list(answers_json.values())
    elif isinstance(answers_json, list):
        vals = answers_json
    else:
        raise HTTPException(status_code=400, detail="answers JSON must be dict or list")

    X = np.array(vals, dtype=float).reshape(1, -1)

    scaler = joblib.load(scaler_file)
    model = joblib.load(model_file)

    try:
        Xs = scaler.transform(X)
        pred = model.predict(Xs)
        prob = model.predict_proba(Xs).tolist() if hasattr(model, "predict_proba") else None
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"QCHAT prediction failed: {e}")

    return {"prediction": pred.tolist() if hasattr(pred, "__iter__") else int(pred), "probabilities": prob}

# -------------------------
# Speech emotion - lightweight features + heuristic
# -------------------------
@router.post("/speech-emotion")
async def speech_emotion(audio: UploadFile = File(...)):
    if librosa is None:
        raise HTTPException(status_code=500, detail="server missing librosa")

    tmp_audio = save_upload_to_temp(audio)
    try:
        y, sr = librosa.load(tmp_audio, sr=16000)
        rms = float(np.mean(librosa.feature.rms(y=y)))
        spec_cent = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
        # simple heuristic:
        if rms < 0.01:
            intensity = "low"
        elif rms < 0.03:
            intensity = "medium"
        else:
            intensity = "high"

        # map spectral centroid to rough 'bright' vs 'dark' => proxy for arousal
        if spec_cent < 2000:
            arousal = "calm"
        elif spec_cent < 4000:
            arousal = "neutral"
        else:
            arousal = "excited"

        return {
            "rms": rms,
            "spectral_centroid": spec_cent,
            "zcr": zcr,
            "intensity": intensity,
            "arousal": arousal
        }
    finally:
        try:
            os.remove(tmp_audio)
        except Exception:
            pass
