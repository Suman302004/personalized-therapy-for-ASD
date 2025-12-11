import sqlite3

conn = sqlite3.connect("therapy_progress.db")
c = conn.cursor()

c.execute("""
CREATE TABLE IF NOT EXISTS progress (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id INTEGER,
    date TEXT,
    skill TEXT,
    score INTEGER,
    notes TEXT,
    FOREIGN KEY(child_id) REFERENCES children(id)
)
""")

conn.commit()
conn.close()

print("🎉 Progress table created!")
