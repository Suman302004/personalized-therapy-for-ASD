import sqlite3

def add_progress(child_id, date, skill, score, notes):
    conn = sqlite3.connect("therapy_progress.db")
    c = conn.cursor()

    c.execute("""
        INSERT INTO progress (child_id, date, skill, score, notes)
        VALUES (?, ?, ?, ?, ?)
    """, (child_id, date, skill, score, notes))

    conn.commit()
    conn.close()
    print("✔ Progress added!")

if __name__ == "__main__":
    print("Example: Adding sample progress...")

    # CHANGE these values as you like
    add_progress(
        child_id=1,
        date="2025-01-01",
        skill="speech",
        score=6,
        notes="Child responded to name and spoke 3 new words"
    )
