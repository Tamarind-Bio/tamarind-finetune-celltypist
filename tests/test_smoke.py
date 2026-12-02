"""CPU smoke: the REAL training path (normalization, gene mapping, split, celltypist.train, validation scoring, tm_track) on a
small generated dataset, then the REAL predictor on the model the platform would register (with and without majority voting),
then the conformance checker. Nothing is stubbed: CellTypist trains from scratch on the data, so the tiny fixture is the only
difference from a real run."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("celltypist")
pytest.importorskip("anndata")

import fixtures  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    genes = fixtures.write_gene_tables(tmp_path / "genes")
    counts = fixtures.write_counts(tmp_path / "counts.h5ad")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    fixtures.env(monkeypatch, genes, run_dir, counts)
    monkeypatch.chdir(ROOT)
    return {"genes": genes, "counts": counts, "run": run_dir, "tmp": tmp_path}


def _records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _predict(workspace, artifact, counts, out, **inputs):
    from tamarind.finetune import predict as sdk_predict

    os.environ["TAMARIND_PREDICTIONS_FILE"] = str(out)
    try:
        sdk_predict.run("train.py:CellTypistClassifier", weights_dir=artifact, inputs={"countsFile": counts, **inputs}, out=out)
    finally:
        os.environ.pop("TAMARIND_PREDICTIONS_FILE", None)


def test_training_run_reports_what_the_platform_reads(workspace):
    import train

    train.main()
    run = workspace["run"]
    steps = [r for r in _records(run / "metrics.jsonl") if "step" in r]
    assert {"val/accuracy", "val/macro_f1"} <= {k for r in steps for k in r}
    datasets = {r["role"]: r for r in _records(run / "datasets.jsonl")}
    assert set(datasets) == {"train", "validation"} and datasets["validation"]["rows"] > 0
    summary = json.loads((run / "training_summary.json").read_text())
    assert summary["cell_types"] == 3 and summary["feature_selection"] is True and summary["genes"] <= fixtures.N_GENES
    out = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run), "--objective", "val/macro_f1:max",
         "--require-file", "model.pkl", "--require-file", "tamarind_sidecar.json", "--source", "train.py"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert out.returncode == 0, out.stdout + out.stderr


def test_predictor_serves_the_registered_model(workspace):
    import pandas as pd
    import train

    train.main()
    run, tmp = workspace["run"], workspace["tmp"]
    artifact = Path(_records(run / "checkpoints.jsonl")[-1]["path"])
    assert (artifact / "model.pkl").is_file()
    predictions = tmp / "predictions.csv"
    _predict(workspace, artifact, workspace["counts"], predictions)
    check = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run), "--objective", "val/macro_f1:max", "--predictions", str(predictions),
         "--columns", "cell_id,celltypist_custom_label,celltypist_custom_label_score", "--source", "train.py"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert check.returncode == 0, check.stdout + check.stderr
    rows = pd.read_csv(predictions)
    assert len(rows) == 150 and set(rows["celltypist_custom_label"]) <= {"alpha", "beta", "gamma"}
    assert (rows["celltypist_custom_label"] == pd.Series(["alpha", "beta", "gamma"] * 50)).mean() > 0.9  # it learned the blocks
    assert {"umap_1", "umap_2"} <= set(rows.columns) and "celltypist_custom_cluster" not in rows.columns
    for name in ("results.h5ad", "cells.csv", "summary.json"):
        assert (predictions.parent / name).is_file(), name
    assert not (predictions.parent / "embeddings.npy").exists()  # a linear classifier has no embedding

    voted = tmp / "voted" / "predictions.csv"
    voted.parent.mkdir()
    _predict(workspace, artifact, workspace["counts"], voted, majorityVoting=True)
    rows = pd.read_csv(voted)
    assert {"celltypist_custom_best_match", "celltypist_custom_cluster"} <= set(rows.columns) and len(rows) == 150


def test_ensembl_named_genes_go_through_the_gene_table(workspace, monkeypatch):
    import train

    monkeypatch.setenv("countsFile", fixtures.write_counts(workspace["tmp"] / "ensembl.h5ad", ensembl=True))
    train.main()
    summary = json.loads((workspace["run"] / "training_summary.json").read_text())
    assert summary["species"] == "human" and summary["genes"] > 200


def test_input_errors_leave_with_the_marker_and_exit_2(workspace, monkeypatch, capsys):
    import train

    monkeypatch.setenv("minCellsPerType", "1000")  # no cell type has 1,000 cells
    with pytest.raises(SystemExit) as exc:
        train.main()
    assert exc.value.code == 2
    assert "TamarindInputError: " in capsys.readouterr().err
