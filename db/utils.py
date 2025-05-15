import sqlite3, json
from pathlib import Path
DB_PATH=Path("data.db")

def upsert_prediction(rows):
    conn=sqlite3.connect(DB_PATH)
    cur=conn.cursor()
    cur.executemany("INSERT OR REPLACE INTO predictions VALUES (?,?,?,?,?)", rows)
    conn.commit(); conn.close()