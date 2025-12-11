# src/endpoints_therapy.py

from fastapi import APIRouter
from fastapi.responses import FileResponse
import os

# FIXED: use src.<module>
from src.therapy_plans import plan_from_signals, save_plan
from src.pdf_report import generate_pdf_report

router = APIRouter()

# ----------------------------------------------------------
# 1️⃣ PROCESS SIGNALS → Generate JSON therapy plan
# ----------------------------------------------------------
@router.post("/therapy/process-signals")
def process_signals(payload: dict):

    child_id = payload["child_id"]

    child_info = {
        "id": child_id,
        "name": payload["child_name"],
        "age": payload["child_age"]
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

    # Generate complete therapy plan based on ML signals
    plan = plan_from_signals(signals, child_info=child_info)

    os.makedirs("data", exist_ok=True)
    save_path = f"data/therapy_plan_child{child_id}.json"
    save_plan(plan, save_path)

    return {"success": True, "path": save_path}


# ----------------------------------------------------------
# 2️⃣ GENERATE PDF → Return as file
# ----------------------------------------------------------
@router.get("/therapy/pdf/{child_id}")
def get_pdf(child_id: int):

    plan_path = f"data/therapy_plan_child{child_id}.json"

    # output directory
    output_dir = "generated_reports"
    os.makedirs(output_dir, exist_ok=True)

    pdf_path = f"{output_dir}/therapy_plan_child{child_id}.pdf"

    # Generate PDF from plan JSON
    generate_pdf_report(
        child_id=child_id,
        therapy_plan_path=plan_path,
        out_pdf_path=pdf_path
    )

    return FileResponse(
        pdf_path,
        filename=f"therapy_plan_child{child_id}.pdf",
        media_type="application/pdf"
    )
