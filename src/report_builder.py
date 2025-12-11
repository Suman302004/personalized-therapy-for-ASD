import json
import sqlite3
from datetime import datetime

def load_therapy_plan(path):
    with open(path, "r") as f:
        return json.load(f)

def load_progress(child_id, db_path="src/therapy_progress.db"):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()

    c.execute("""
        SELECT date, skill, score, notes
        FROM progress
        WHERE child_id = ?
        ORDER BY date
    """, (child_id,))

    rows = c.fetchall()
    conn.close()

    progress = []
    for r in rows:
        progress.append({
            "date": r[0],
            "skill": r[1],
            "score": r[2],
            "notes": r[3]
        })
    return progress

def build_report(child_name, therapy_plan, progress):
    return {
        "child_name": child_name,
        "generated_on": str(datetime.today().date()),
        "overall_summary": therapy_plan["summary"],
        "therapies": therapy_plan["therapies"],
        "progress_entries": progress
    }
