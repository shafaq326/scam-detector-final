# turns the saved reports into a new labelled batch for the retraining loop
import argparse
import datetime as dt
import re
import sys
from pathlib import Path

import pandas as pd

from src.common.io import load_params
from src.serving.feedback import LABELS, FeedbackStore

URDU = re.compile(r"[؀-ۿ]")
ROMAN_WORDS = set("""hai hain ho ka ki ke ko se mein me aap ap apna apni apne abhi kar karo karein kare bhej bhejo
bhejein jaldi warna nahi nahin kya hum tum ye yeh wo woh aur ya par pe liye wala wali raha rahi gaya gayi
hoga hogi jayega jayegi kal aaj paisay paise rupay inaam mubarak""".split())


def guess_language(text):
    # rough guess so the drift check gets a language column like the training data
    letters = sum(c.isalpha() for c in text) or 1
    urdu = len(URDU.findall(text)) / letters
    if urdu > 0.5:
        return "Urdu"
    if urdu > 0.05:
        return "Code-Mixed"
    words = re.findall(r"[a-z]+", text.lower())
    if words and sum(w in ROMAN_WORDS for w in words) / len(words) >= 0.15:
        return "Roman-Urdu"
    return "English"


def build_batch(items):
    rows = [i for i in items if i.get("text") and i.get("correct") in LABELS]
    if not rows:
        return pd.DataFrame(columns=["text", "label", "label_id", "language", "source"])
    df = pd.DataFrame(rows)
    # same message reported twice, keep the latest answer
    df = df.drop_duplicates("text", keep="last")
    return pd.DataFrame({
        "text": df["text"],
        "label": df["correct"],
        "label_id": (df["correct"] == "SCAM").astype(int),
        "language": df["text"].map(guess_language),
        "source": "user_feedback",
        "predicted": df["predicted"],
        "model_version": df.get("model_version"),
    }).reset_index(drop=True)


def collect(cfg, store=None, out_dir=None, today=None):
    fb = cfg.get("feedback", {})
    store = store or FeedbackStore(experiment=fb.get("experiment"))
    out_dir = Path(out_dir or fb.get("incoming_dir", "data/incoming"))
    items = store.pending()
    batch = build_batch(items)
    need = int(fb.get("min_rows", 5))
    if len(batch) < need:
        print(f"[feedback] {len(batch)} new reports, waiting for at least {need} before retraining")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{today or dt.date.today().isoformat()}_feedback"
    path, n = out_dir / f"{stem}.csv", 2
    while path.exists():
        path, n = out_dir / f"{stem}_{n}.csv", n + 1
    batch.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    store.mark_collected([i["id"] for i in items], path.stem)

    scam = int(batch["label_id"].sum())
    print(f"[feedback] wrote {path.as_posix()}  {len(batch)} messages  ({scam} scam, {len(batch) - scam} normal)")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", help="read reports from this folder instead of dagshub")
    a = ap.parse_args()
    cfg = load_params()
    store = FeedbackStore(folder=a.local, experiment=cfg.get("feedback", {}).get("experiment"))
    path = collect(cfg, store)
    if path is None:
        sys.exit(0)
    p = path.as_posix()
    print("\nnext:")
    print(f"  dvc add {p}")
    print("  dvc push")
    print(f"  git add {p}.dvc data/incoming/.gitignore")
    print('  git commit -m "user feedback batch"')
    print("  git push      the retraining workflow starts by itself")


if __name__ == "__main__":
    main()
