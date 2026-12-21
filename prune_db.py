import sqlite3
import sys

import config

days = int(sys.argv[1]) if len(sys.argv) > 1 else 7

db = sqlite3.connect(config.DB_FILE)
before = db.execute("SELECT COUNT(*) FROM dropped").fetchone()[0]
db.execute("DELETE FROM dropped WHERE time < datetime('now', 'localtime', ?)",
           (f"-{days} days",))
db.commit()
after = db.execute("SELECT COUNT(*) FROM dropped").fetchone()[0]
db.execute("VACUUM")   # shrinks the file on disk
db.close()
print(f"Deleted {before - after} rows older than {days} days. {after} rows left.")
