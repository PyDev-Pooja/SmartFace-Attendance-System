"""Retrain the face model from the command line (the web UI does this automatically)."""
from src import db
from src.trainer import train_model

if __name__ == "__main__":
    db.init_db()
    summary = train_model()
    if summary["people"] == 0:
        print("No registered students with images. Add students from the web UI first.")
