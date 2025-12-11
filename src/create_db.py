import sqlite3

conn = sqlite3.connect("therapy_progress.db")
c = conn.cursor()

c.execute("""
CREATE TABLE IF NOT EXISTS children (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    age INTEGER NOT NULL
)
""")

conn.commit()
conn.close()

print("🎉 Database created successfully!")
