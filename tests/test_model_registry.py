import mlflow
import pytest
from mlflow.tracking import MlflowClient

from model_registry import EXPERIMENT, accepted, fetch_champion, register


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    """A throw-away MLflow store (sqlite + local artifacts) with one finished run per verdict."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'm.db'}")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'm.db'}")
    client = MlflowClient()
    exp_id = client.create_experiment(EXPERIMENT, artifact_location=(tmp_path / "art").as_uri())

    def make_run(name, verdict):
        run = client.create_run(exp_id, run_name=name, tags={"mlflow.runName": name, "decision_noise_aware": verdict})
        client.log_metric(run.info.run_id, "eval/test/all/mAP50", 0.384)
        client.set_terminated(run.info.run_id)
        return run

    make_run("good", "keep_new")
    make_run("bad", "reject")
    weights = tmp_path / "results"
    weights.mkdir()
    (weights / "best.pt").write_bytes(b"fake weights")
    return weights


def test_accepted_uses_the_noise_aware_tag(tracking):
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    good = client.search_runs([exp.experiment_id], "tags.mlflow.runName = 'good'")[0]
    bad = client.search_runs([exp.experiment_id], "tags.mlflow.runName = 'bad'")[0]
    assert accepted(good) and not accepted(bad)


def test_register_then_fetch_returns_the_same_weights(tracking, tmp_path):
    register("good", tracking)
    path = fetch_champion(out=str(tmp_path / "cache"))
    assert open(path, "rb").read() == b"fake weights"
    client = MlflowClient()
    version = client.get_model_version_by_alias("road-damage-detector", "champion")
    assert version.tags["test_mAP50"] == "0.3840"


def test_register_twice_keeps_one_version(tracking):
    register("good", tracking)
    register("good", tracking)
    assert len(MlflowClient().search_model_versions("name='road-damage-detector'")) == 1


def test_rejected_run_is_refused_unless_forced(tracking):
    with pytest.raises(SystemExit):
        register("bad", tracking)
    assert register("bad", tracking, force=True) == "1"
