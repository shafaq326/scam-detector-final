import time
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

TTL_SECONDS = 60
SCORE_TAGS = ("test_scam_f1", "challenge_v2_scam_f1", "challenge_v2_false_alarm_rate")


def num(value):
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return None


def fetch_versions(name):
    from mlflow.tracking import MlflowClient
    return MlflowClient().search_model_versions(f"name='{name}'")


def feedback_counts():
    import yaml
    from src.serving.feedback import FeedbackStore
    cfg = yaml.safe_load(open("params.yaml", encoding="utf-8")) or {}
    needed = int(cfg.get("feedback", {}).get("min_rows", 5))
    return len(FeedbackStore().pending()), needed


def describe(v):
    tags = v.tags or {}
    created = datetime.fromtimestamp(int(v.creation_timestamp) / 1000, tz=timezone.utc)
    row = {
        "version": str(v.version),
        "created": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "role": tags.get("role"),
        "status": tags.get("status"),
        "trigger": tags.get("trigger"),
        "trained_on": tags.get("trained_on"),
    }
    for key in SCORE_TAGS:
        row[key] = num(tags.get(key))
    return row


def make_router(store, versions_fn=None, feedback_fn=None, ttl=TTL_SECONDS):
    versions_fn = versions_fn or fetch_versions
    feedback_fn = feedback_fn or feedback_counts
    router = APIRouter()
    cache = {"at": 0.0, "body": None}

    @router.get("/api/ops")
    def ops():
        now = time.monotonic()
        if cache["body"] is None or now - cache["at"] > ttl:
            try:
                rows = [describe(v) for v in versions_fn(store.name)]
                rows.sort(key=lambda r: int(r["version"]), reverse=True)
                waiting, needed = feedback_fn()
            except Exception as exc:
                if cache["body"] is None:
                    raise HTTPException(502, f"could not read the registry: {exc}")
            else:
                cache["body"] = {"feedback": {"waiting": waiting, "needed": needed}, "versions": rows}
                cache["at"] = now
        return {"serving": store.version, **cache["body"]}

    return router