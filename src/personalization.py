import sqlite3, os
from datetime import datetime

DB_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DB_DIR, exist_ok=True)
DB_PATH = os.path.join(DB_DIR, "personalization.db")

_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
_cur = _conn.cursor()
_cur.execute("""
CREATE TABLE IF NOT EXISTS feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id TEXT,
  action TEXT,
  reward REAL,
  ts TEXT
)
""")
_conn.commit()

def log_feedback(user_id: str, action: str, reward: float):
    _cur.execute(
        "INSERT INTO feedback(user_id, action, reward, ts) VALUES(?,?,?,?)",
        (user_id, action, float(reward), datetime.utcnow().isoformat())
    )
    _conn.commit()
