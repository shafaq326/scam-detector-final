# tests for the wrong prediction button and the feedback batch
import pandas as pd
import pytest

from src.retraining.collect_feedback import build_batch, collect, guess_language
from src.retraining.loop import is_feedback
from src.serving.feedback import FeedbackStore

CFG = {"feedback": {"min_rows": 3, "experiment": "test-feedback"}}


def report(text, predicted="SCAM", correct="NORMAL"):
    return {"text": text, "predicted": predicted, "correct": correct, "probability": 0.8, "model_version": "6"}


@pytest.fixture
def store(tmp_path):
    return FeedbackStore(folder=tmp_path / "fb")


def test_store_keeps_reports_until_collected(store):
    a = store.save(report("HBL: Rs 500 debited from your account"))
    store.save(report("send otp now", "NORMAL", "SCAM"))
    assert len(store.pending()) == 2
    store.mark_collected([a], "batch_x")
    left = store.pending()
    assert len(left) == 1 and left[0]["correct"] == "SCAM"


def test_mlflow_store_round_trip(tmp_path):
    pytest.importorskip("mlflow")
    s = FeedbackStore(experiment="fb-test", tracking_uri=f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    run = s.save(report("Meezan: salary credited"))
    got = s.pending()
    assert [g["text"] for g in got] == ["Meezan: salary credited"] and got[0]["correct"] == "NORMAL"
    s.mark_collected([run], "b")
    assert s.pending() == []


def test_batch_has_training_columns_and_drops_repeats():
    b = build_batch([report("same text"), report("same text", "NORMAL", "SCAM"), report("other")])
    assert list(b.columns[:5]) == ["text", "label", "label_id", "language", "source"]
    assert len(b) == 2
    assert b.loc[b.text == "same text", "label_id"].item() == 1


def test_language_guess():
    assert guess_language("آپ کا اکاؤنٹ بند ہو جائے گا") == "Urdu"
    assert guess_language("Aapka account block ho jayega, abhi OTP bhejein") == "Roman-Urdu"
    assert guess_language("Your parcel is waiting at the depot") == "English"


def test_collect_waits_for_enough_reports(store, tmp_path):
    store.save(report("one"))
    assert collect(CFG, store, out_dir=tmp_path / "in") is None
    assert len(store.pending()) == 1


def test_collect_writes_batch_and_marks_reports(store, tmp_path):
    for t in ("HBL debit alert Rs 200", "Jazzcash: you received Rs 1000", "Inaam jeeta hai OTP bhejo"):
        store.save(report(t))
    path = collect(CFG, store, out_dir=tmp_path / "in", today="2026-12-06")
    assert path.name == "2026-12-06_feedback.csv"
    df = pd.read_csv(path, keep_default_na=False)
    assert len(df) == 3 and set(df.label) == {"NORMAL"} and set(df.label_id) == {0}
    assert store.pending() == []
    for t in ("a", "b", "c"):
        store.save(report(t))
    assert collect(CFG, store, out_dir=tmp_path / "in", today="2026-12-06").name == "2026-12-06_feedback_2.csv"


def test_feedback_batches_always_retrain():
    assert is_feedback("2026-12-06_feedback") and not is_feedback("2026-11-30_everyday_messages")


@pytest.fixture
def api(pipe, store, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from src.serving.app import create_app
    from src.serving.model_store import ModelStore
    monkeypatch.setenv("MODEL_REFRESH_SECONDS", "0")
    m = ModelStore(name="scam-detector-tfidf")
    m.pipeline, m.version = pipe, "6"
    with TestClient(create_app(m, load_on_start=False, feedback_store=store)) as c:
        yield c


def test_wrong_prediction_button_saves_the_right_label(api, store):
    from src.serving import metrics as m
    before = m.FEEDBACK.labels("SCAM", "NORMAL")._value.get()
    r = api.post("/feedback", json={"text": "HBL: Rs 500 debited", "predicted_label": "SCAM",
                                    "correct_label": "NORMAL", "scam_probability": 0.71, "model_version": "6"})
    assert r.status_code == 200 and r.json()["saved"]
    saved = store.pending()
    assert len(saved) == 1 and saved[0]["correct"] == "NORMAL" and saved[0]["model_version"] == "6"
    assert m.FEEDBACK.labels("SCAM", "NORMAL")._value.get() == before + 1
    assert "scam_feedback_total" in api.get("/metrics").text


@pytest.mark.parametrize("body", [
    {"text": "hi", "predicted_label": "SCAM", "correct_label": "maybe"},
    {"text": "", "predicted_label": "SCAM", "correct_label": "NORMAL"},
    {"text": "   ", "predicted_label": "SCAM", "correct_label": "NORMAL"},
])
def test_bad_feedback_is_rejected(api, store, body):
    assert api.post("/feedback", json=body).status_code == 422
    assert store.pending() == []


def test_page_has_the_feedback_button(api):
    page = api.get("/").text
    assert 'id="wrong"' in page and "/feedback" in page


def test_numeric_model_version_is_accepted(api, store):
    r = api.post("/feedback", json={"text": "salary credited", "predicted_label": "SCAM",
                                    "correct_label": "NORMAL", "model_version": 6})
    assert r.status_code == 200 and store.pending()[0]["model_version"] == "6"


def test_ready_counts_new_reports(store):
    from src.retraining.collect_feedback import ready
    for t in ("a", "b"):
        store.save(report(t))
    assert not ready(CFG, store)
    store.save(report("c"))
    assert ready(CFG, store)


def test_reports_can_be_found_by_batch(store, tmp_path):
    for t in ("a", "b", "c"):
        store.save(report(t))
    path = collect(CFG, store, out_dir=tmp_path / "in", today="2026-12-06")
    assert sorted(i["text"] for i in store.in_batch(path.stem)) == ["a", "b", "c"]


def test_no_half_made_batch_when_marking_fails(store, tmp_path, monkeypatch):
    for t in ("a", "b", "c"):
        store.save(report(t))

    def fail(*a, **k):
        raise PermissionError("no write access")
    monkeypatch.setattr(store, "mark_collected", fail)
    with pytest.raises(PermissionError):
        collect(CFG, store, out_dir=tmp_path / "in", today="2026-12-06")
    assert not list((tmp_path / "in").glob("*.csv"))
    assert len(store.pending()) == 3


def test_collect_needs_a_login(monkeypatch):
    import sys
    from src.retraining import collect_feedback
    monkeypatch.delenv("MLFLOW_TRACKING_PASSWORD", raising=False)
    monkeypatch.setattr(sys, "argv", ["collect_feedback"])
    with pytest.raises(SystemExit) as e:
        collect_feedback.main()
    assert "MLFLOW_TRACKING_PASSWORD" in str(e.value)
