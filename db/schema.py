from pathlib import Path
import sqlite3
DB_PATH = Path("data.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("CREATE TABLE IF NOT EXISTS predictions (review_id TEXT PRIMARY KEY, aspect_json TEXT, sentiment TEXT, tenure_bucket INTEGER, created_at TEXT)")
    conn.commit(); conn.close()