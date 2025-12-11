import sqlite3

db = "src/therapy_progress.db"

conn = sqlite3.connect(db)
c = conn.cursor()

# --------- MODIFY THESE VALUES ---------
child_id = 1
date = "2025-12-02"
skill = "Turn Taking"
score = 5
notes = "Better turn-taking in sessions"

# ---------------------------------------

c.execute("""
INSERT INTO progress(child_id, date, skill, score, notes)
VALUES (?, ?, ?, ?, ?)
""", (child_id, date, skill, score, notes))

conn.commit()
conn.close()

print("✔ Progress entry added!")
