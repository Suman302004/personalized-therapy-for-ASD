# src/pdf_report.py

import json
import sqlite3
import matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch

# ---------------------------------------------
# DB HELPERS
# ---------------------------------------------
# FIXED DB PATH → correct because we run inside src/
def fetch_child_info(child_id, db_path="therapy_progress.db"):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("SELECT name, age FROM children WHERE id = ?", (child_id,))
    row = c.fetchone()
    conn.close()
    if row:
        return {"name": row[0], "age": row[1]}
    return None

def fetch_progress(child_id, db_path="therapy_progress.db"):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("""
        SELECT date, skill, score, notes 
        FROM progress 
        WHERE child_id = ?
        ORDER BY date ASC
    """, (child_id,))
    rows = c.fetchall()
    conn.close()

    return [
        {"date": r[0], "skill": r[1], "score": r[2], "notes": r[3]}
        for r in rows
    ]


# ---------------------------------------------
# TEXT WRAPPING
# ---------------------------------------------
def write_wrapped_text(c, text, x, y, max_width=6.2 * inch, line_height=14):
    from reportlab.pdfbase.pdfmetrics import stringWidth
    words = text.split()
    line = ""

    for w in words:
        if stringWidth(line + w, "Helvetica", 11) < max_width:
            line += w + " "
        else:
            c.drawString(x, y, line)
            y -= line_height
            line = w + " "

    if line:
        c.drawString(x, y, line)
        y -= line_height

    return y


# ---------------------------------------------
# CHART GENERATORS
# ---------------------------------------------
# FIXED chart paths → "../data/...."
def generate_progress_line_chart(progress, out_path="../data/chart_progress_line.png"):
    if not progress:
        return None

    dates = [p["date"] for p in progress]
    scores = [p["score"] for p in progress]

    plt.figure(figsize=(6, 4))
    plt.plot(dates, scores, marker="o")
    plt.xlabel("Date")
    plt.ylabel("Score")
    plt.title("Progress Over Time")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

    return out_path


def generate_skill_bar_chart(progress, out_path="../data/chart_skill_bar.png"):
    if not progress:
        return None

    skill_scores = {}
    for p in progress:
        skill_scores.setdefault(p["skill"], []).append(p["score"])

    skills = list(skill_scores.keys())
    avg_scores = [sum(v) / len(v) for v in skill_scores.values()]

    plt.figure(figsize=(6, 4))
    plt.bar(skills, avg_scores)
    plt.ylabel("Average Score")
    plt.title("Average Score per Skill")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

    return out_path


# ---------------------------------------------
# MAIN PDF GENERATOR
# ---------------------------------------------
def generate_pdf_report(child_id, therapy_plan_path, out_pdf_path):

    child = fetch_child_info(child_id)
    if not child:
        raise ValueError(f"No child with id {child_id}")

    with open(therapy_plan_path, "r", encoding="utf-8") as f:
        plan = json.load(f)

    progress = fetch_progress(child_id)

    # Generate charts
    line_chart_path = generate_progress_line_chart(progress)
    bar_chart_path = generate_skill_bar_chart(progress)

    c = canvas.Canvas(out_pdf_path, pagesize=letter)
    width, height = letter
    y = height - inch

    # --------------------
    # HEADER
    # --------------------
    c.setFont("Helvetica-Bold", 18)
    c.drawString(1 * inch, y, f"Therapy Report — {child['name']} (Age {child['age']})")
    y -= 0.4 * inch

    # Summary
    c.setFont("Helvetica", 12)
    y = write_wrapped_text(c, f"Summary: {plan.get('summary', '')}", 1 * inch, y)
    y -= 0.2 * inch

    # --------------------
    # GRAPHS SECTION
    # --------------------
    c.setFont("Helvetica-Bold", 14)
    c.drawString(1 * inch, y, "Charts & Graphs:")
    y -= 0.3 * inch

    if line_chart_path:
        c.drawImage(line_chart_path, 1 * inch, y - 3 * inch, width=5 * inch, height=3 * inch)
        y -= 3.5 * inch

    if bar_chart_path:
        c.drawImage(bar_chart_path, 1 * inch, y - 3 * inch, width=5 * inch, height=3 * inch)
        y -= 3.5 * inch

    if y < 2 * inch:
        c.showPage()
        y = height - inch

    # --------------------
    # THERAPY PLAN DETAILS
    # --------------------
    c.setFont("Helvetica-Bold", 14)
    c.drawString(1 * inch, y, "Detailed Therapy Plan:")
    y -= 0.3 * inch

    c.setFont("Helvetica", 11)

    for t in plan["therapies"]:

        c.setFont("Helvetica-Bold", 13)
        title = f"{t['title']} — {t['duration_weeks']} weeks ({t['frequency_per_week']}x/week)"
        y = write_wrapped_text(c, title, 1 * inch, y)
        c.setFont("Helvetica", 11)

        y = write_wrapped_text(c, f"Short Description: {t['short_desc']}", 1.1 * inch, y)

        sections = {
            "Daily Activities": t["daily_activities"],
            "Weekly Goals": t["weekly_goals"],
            "Materials": t["materials"],
            "Progress Metrics": t["progress_metrics"],
            "Parent Homework": t["parent_homework"],
        }

        for sec_title, items in sections.items():
            c.drawString(1.1 * inch, y, f"{sec_title}:")
            y -= 14
            for item in items:
                y = write_wrapped_text(c, f"• {item}", 1.3 * inch, y)

        y = write_wrapped_text(c, f"Therapist Notes: {t['therapist_notes']}", 1.1 * inch, y)
        y -= 10

        c.line(1 * inch, y, 7.5 * inch, y)
        y -= 20

        if y < 2 * inch:
            c.showPage()
            y = height - inch
            c.setFont("Helvetica", 11)

    # --------------------
    # PROGRESS ENTRIES
    # --------------------
    c.setFont("Helvetica-Bold", 14)
    c.drawString(1 * inch, y, "Progress Entries:")
    y -= 0.3 * inch

    c.setFont("Helvetica", 11)

    for p in progress:
        y = write_wrapped_text(c, f"{p['date']} — {p['skill']} — Score: {p['score']}", 1.1 * inch, y)
        y = write_wrapped_text(c, f"Notes: {p['notes']}", 1.3 * inch, y)
        y -= 10

        if y < 2 * inch:
            c.showPage()
            y = height - inch
            c.setFont("Helvetica", 11)

    c.save()
    print(f"✔ PDF saved to: {out_pdf_path}")
