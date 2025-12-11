from flask import Flask, render_template, request, jsonify, send_file
import numpy as np, pandas as pd, joblib, os, json

# feedback logger
from personalization import log_feedback

# NEW imports for therapy plan + PDF
from therapy_plans import plan_from_signals, save_plan
from pdf_report import generate_pdf_report

app = Flask(__name__)

# -----------------------------------------------------------
# OLD MODEL (keep it)
# -----------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "therapy_emotion_model.pkl")
ENC_PATH   = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "label_encoder.joblib")

model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(ENC_PATH)

# -----------------------------------------------------------
# OLD ROUTES (keep them)
# -----------------------------------------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    form = request.form.to_dict()

    # normalize common text inputs to numbers
    if 'Sex' in form:
        s = str(form['Sex']).strip().lower()
        form['Sex'] = 1 if s in ['1','female','f'] else 0
    for k in ['Jaundice', 'Family_mem_with_ASD']:
        if k in form:
            v = str(form[k]).strip().lower()
            form[k] = 1 if v in ['1','yes','y'] else 0

    # align features
    df_sample = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "ASD Dataset.csv"), nrows=1)
    drop_cols = {'class', 'Case_No'}
    feature_cols = [c for c in df_sample.columns if c not in drop_cols]

    feats = []
    for c in feature_cols:
        v = form.get(c, 0)
        try: feats.append(float(v))
        except: feats.append(0.0)
    feats = np.array(feats).reshape(1, -1)

    pred = model.predict(feats)[0]
    label_text = label_encoder.inverse_transform([pred])[0]
    confidence = float(np.max(model.predict_proba(feats)[0])) if hasattr(model, "predict_proba") else None

    qchat = None
    try: qchat = float(form.get("Qchat-10-Score", ""))
    except: pass

    label_norm = str(label_text).strip().lower()
    if label_norm in ["yes", "asd", "autism", "1", "positive"]:
        action = "Early Intervention (EIBI/ESDM) + Parent Training + Weekly Speech-Language Therapy" if (qchat is not None and qchat >= 8) \
                 else "Structured Parent Coaching + Weekly Speech-Language Sessions"
    else:
        action = "Further Assessment + Social Communication Supports" if (qchat is not None and qchat >= 8) \
                 else "General Support: Parent Guidance, Play-based Social Exercises"

    return render_template('index.html',
        recommendation=action,
        label=label_text,
        confidence=f"{confidence:.2f}" if confidence is not None else "N/A"
    )

@app.route('/feedback', methods=['POST'])
def feedback():
    payload = request.get_json(force=True)
    user   = payload.get("user_id", "anon")
    action = payload.get("action", "")
    try:
        reward = float(payload.get("reward", 0))
    except:
        reward = 0.0

    log_feedback(user, action, reward)
    print(f"[FEEDBACK] user={user} action={action} reward={reward}")
    return jsonify({"status":"ok"})

@app.route('/health')
def health():
    return jsonify({"ok": True})

# ===========================================================
# NEW ROUTES FOR FULL ML → THERAPY PLAN → PDF PIPELINE
# ===========================================================

# -----------------------------------------------------------
# 1️⃣ PROCESS ML SIGNALS → GENERATE therapy_plan_childX.json
# -----------------------------------------------------------
@app.route("/api/therapy/process-signals", methods=["POST"])
def process_signals():
    payload = request.get_json(force=True)

    child_id   = payload["child_id"]
    child_name = payload["child_name"]
    child_age  = payload["child_age"]

    child_info = {
        "id": child_id,
        "name": child_name,
        "age": child_age
    }

    signals = {
        "emotion": payload.get("emotion"),
        "engagement": payload.get("engagement"),
        "eeg_state": payload.get("eeg_state"),
        "speech_emotion": payload.get("speech_emotion"),
        "speech_intensity": payload.get("speech_intensity"),
        "behavior": payload.get("behavior"),
        "qchat_score": payload.get("qchat_score"),
        "qchat_risk": payload.get("qchat_risk"),
        "qchat_answers": payload.get("qchat_answers"),
    }

    # Generate therapy plan dictionary
    plan = plan_from_signals(signals, child_info=child_info)

    os.makedirs("data", exist_ok=True)

    save_path = f"data/therapy_plan_child{child_id}.json"
    save_plan(plan, save_path)

    return jsonify({"success": True, "saved": save_path})


# -----------------------------------------------------------
# 2️⃣ GENERATE PDF → RETURN AS FILE TO FRONTEND
# -----------------------------------------------------------
@app.route("/api/therapy/pdf/<int:child_id>", methods=["GET"])
def get_pdf(child_id):

    plan_path = f"data/therapy_plan_child{child_id}.json"
    output_dir = "generated_reports"

    os.makedirs(output_dir, exist_ok=True)

    pdf_path = f"{output_dir}/therapy_plan_child{child_id}.pdf"

    # Generate PDF
    generate_pdf_report(
        child_id=child_id,
        therapy_plan_path=plan_path,
        out_pdf_path=pdf_path
    )

    return send_file(
        pdf_path,
        mimetype="application/pdf",
        as_attachment=False,
        download_name=f"therapy_plan_child{child_id}.pdf"
    )


# ===========================================================
# RUN SERVER
# ===========================================================
if __name__ == "__main__":
    app.run(debug=True)
