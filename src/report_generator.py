"""
src/report_generator.py

Usage:
  (venv activated)
  python src/report_generator.py --child-id 1

What it does:
 - Connects to src/therapy_progress.db
 - Loads child's most recent progress rows
 - Calls src/therapy_engine.recommend_therapy for a short plan
 - Generates a PDF report in ./reports/
"""

import os
import sqlite3
import argparse
from datetime import datetime

# Try to import therapy engine (it should be in src/)
try:
    from therapy_engine import recommend_therapy
except Exception as e:
    # if you run this script from repository root, python should find src on module path.
    # fallback: import via runpy if necessary
    print("[WARN] couldn't import therapy_engine:", e)
    def recommend_therapy(**kw):
        # basic fallback
        return ["(fallback) calming activity", "(fallback) engage with toy"]

# Try to import a PDF library. We'll use reportlab if available, otherwise fallback to simple text export.
PDF_LIB = "reportlab"
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib import colors
    HAS_REPORTLAB = True
except Exception:
    HAS_REPORTLAB = False

DB_PATHS = [
    "src/therapy_progress.db",
    "therapy_progress.db",
    "./therapy_progress.db"
]

def find_db():
    for p in DB_PATHS:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("therapy_progress.db not found in expected locations: {}".format(DB_PATHS))

def fetch_child_progress(db_path, child_id):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    # Basic sanitize
    c.execute("PRAGMA foreign_keys=ON")
    # child info
    c.execute("SELECT id, name, age FROM children WHERE id = ?", (child_id,))
    child = c.fetchone()
    if child is None:
        conn.close()
        raise ValueError(f"No child with id {child_id} in DB.")
    # fetch last 10 progress entries
    c.execute("SELECT id, date, skill, score, notes FROM progress WHERE child_id = ? ORDER BY date DESC LIMIT 20", (child_id,))
    rows = c.fetchall()
    conn.close()
    return {
        "child": {"id": child[0], "name": child[1], "age": child[2]},
        "progress": rows
    }

def build_report_text(data, recommendations):
    child = data["child"]
    rows = data["progress"]

    lines = []
    lines.append(f"Therapy Progress Report — {child['name']} (ID: {child['id']})")
    lines.append(f"Age: {child['age']} months" if child['age'] and int(child['age'])>0 else f"Age: {child['age']}")
    lines.append("Generated: " + datetime.now().strftime("%Y-%m-%d %H:%M"))
    lines.append("")
    lines.append("Recent progress entries (most recent first):")
    if not rows:
        lines.append("  — No progress entries found.")
    else:
        for r in rows:
            rid, date, skill, score, notes = r
            lines.append(f"  • [{date}] {skill} — score: {score} — notes: {notes or '-'}")

    lines.append("")
    lines.append("Therapy recommendations from engine:")
    for r in recommendations:
        lines.append("  • " + r)

    return "\n".join(lines)

def save_pdf_text(report_text, out_path):
    # If reportlab exists, create a nicer PDF; otherwise, save plain text file with .pdf extension (will still open as text)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    if HAS_REPORTLAB:
        doc = SimpleDocTemplate(out_path, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
        styles = getSampleStyleSheet()
        story = []
        for line in report_text.splitlines():
            if line.strip()=="":
                story.append(Spacer(1,8))
                continue
            # use bold for header line
            if line.startswith("Therapy Progress Report"):
                story.append(Paragraph("<b>{}</b>".format(line), styles["Title"]))
                story.append(Spacer(1,8))
                continue
            story.append(Paragraph(line.replace("&","&amp;"), styles["Normal"]))
        doc.build(story)
    else:
        # fallback: plain text
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report_text)

def main(child_id):
    db = find_db()
    data = fetch_child_progress(db, child_id)

    # For demo: pick simple signals from the last progress line (if present) to feed engine
    # This is heuristic — later we will feed real model outputs
    latest = data["progress"][0] if data["progress"] else None
    # dummy mapping:
    if latest:
        skill = latest[2].lower() if latest[2] else ""
        score = latest[3] if latest[3] is not None else 0
    else:
        skill, score = "", 0

    # Map to engine inputs (VERY simple)
    emotion = "neutral"
    engagement = 2
    eeg_state = 0
    hr_emotion = 0

    # simple heuristics (improve later)
    if "eye" in skill or "attention" in skill:
        engagement = 1 if score < 3 else 3
    if "anxiety" in (latest[4] or "").lower() if latest else False:
        emotion = "fear"

    recommendations = recommend_therapy(emotion=emotion, engagement=engagement, eeg_state=eeg_state, hr_emotion=hr_emotion)

    report_text = build_report_text(data, recommendations)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = data["child"]["name"].replace(" ", "_")
    out_dir = "reports"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{safe_name}_{ts}.pdf")

    save_pdf_text(report_text, out_path)
    print("✅ Report saved to:", out_path)
    print()
    print("---- Report preview ----")
    print(report_text)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child-id", type=int, required=True, help="Child ID in the DB (see children table)")
    args = parser.parse_args()
    main(args.child_id)
