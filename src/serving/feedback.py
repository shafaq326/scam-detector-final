# saves wrong prediction reports from the web page on dagshub so they survive restarts
import json
import logging
import os
import time
import uuid
from pathlib import Path

log = logging.getLogger("serving")

DAGSHUB_URI = "https://dagshub.com/shomailusuf/scam-detector.mlflow"
LABELS = ("SCAM", "NORMAL")
FIELDS = ("text", "predicted", "correct", "probability", "model_version", "time")


class FeedbackStore:
    def __init__(self, folder=None, experiment=None, tracking_uri=None):
        self.folder = folder or os.environ.get("FEEDBACK_DIR")
        self.experiment = experiment or os.environ.get("FEEDBACK_EXPERIMENT", "scam-feedback")
        self.tracking_uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DAGSHUB_URI)

    def _files(self):
        d = Path(self.folder)
        d.mkdir(parents=True, exist_ok=True)
        return d / "feedback.jsonl", d / "collected.txt"

    def _client(self):
        from mlflow import MlflowClient
        client = MlflowClient(tracking_uri=self.tracking_uri)
        exp = client.get_experiment_by_name(self.experiment)
        exp_id = exp.experiment_id if exp else client.create_experiment(self.experiment)
        return client, exp_id

    def save(self, item):
        item = {**item, "id": item.get("id") or uuid.uuid4().hex, "time": item.get("time") or time.time()}
        if self.folder:
            path, _ = self._files()
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
            return item["id"]
        client, exp_id = self._client()
        tags = {k: str(item[k]) for k in FIELDS if item.get(k) is not None}
        tags.update({"status": "pending", "mlflow.runName": "feedback"})
        run = client.create_run(exp_id, tags=tags)
        client.set_terminated(run.info.run_id)
        return run.info.run_id

    def pending(self):
        # reports not used in any retraining batch yet
        if self.folder:
            path, done_file = self._files()
            done = set(self._done().keys())
            return [i for i in self._all() if i["id"] not in done]
        client, exp_id = self._client()
        runs = client.search_runs([exp_id], "tags.status = 'pending'", max_results=5000,
                                  order_by=["attributes.start_time ASC"])
        return [{"id": r.info.run_id, **{k: r.data.tags.get(k) for k in FIELDS}} for r in runs]

    def in_batch(self, batch):
        # the reports that went into one batch, so the gate can rebuild it later
        if self.folder:
            ids = {i for i, b in self._done().items() if b == batch}
            return [i for i in self._all() if i["id"] in ids]
        client, exp_id = self._client()
        runs = client.search_runs([exp_id], f"tags.batch = '{batch}'", max_results=5000,
                                  order_by=["attributes.start_time ASC"])
        return [{"id": r.info.run_id, **{k: r.data.tags.get(k) for k in FIELDS}} for r in runs]

    def _all(self):
        path, _ = self._files()
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _done(self):
        _, done_file = self._files()
        if not done_file.exists():
            return {}
        pairs = [line.split() for line in done_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        return {p[0]: (p[1] if len(p) > 1 else "") for p in pairs}

    def mark_collected(self, ids, batch):
        if self.folder:
            _, done_file = self._files()
            with open(done_file, "a", encoding="utf-8", newline="\n") as f:
                f.write("".join(f"{i} {batch}\n" for i in ids))
            return
        client, _ = self._client()
        for i in ids:
            client.set_tag(i, "status", "collected")
            client.set_tag(i, "batch", batch)


def save_quietly(store, item):
    # a failed save should never break the page
    try:
        store.save(item)
    except Exception as e:
        log.error("could not save feedback: %s: %s", type(e).__name__, e)
