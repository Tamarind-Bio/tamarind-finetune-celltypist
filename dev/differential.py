"""Differential check: this repo's training against the built-in run_celltypist.py, on the same generated input.

The built-in source is not in this repo (it is Tamarind-internal). Put the two pinned files in a directory:

    U=902329d6fde8543587ff656785029af3b68cfbf8
    git -C <tamarind-utils clone> show ${U}:run_scripts/run_celltypist.py  > /tmp/builtin/run_celltypist.py
    git -C <tamarind-utils clone> show ${U}:run_scripts/singlecell_io.py   > /tmp/builtin/singlecell_io.py
    TAMARIND_SC_VIEWER_STORE=0 python dev/differential.py /tmp/builtin

It trains both with the same settings and compares the validation accuracy and macro-F1, the cell and gene counts, and the
trained model (classes, genes, coefficients, intercepts, scaler) exactly. celltypist.train is deterministic here (fixed
random state), so every difference is a finding. Exit 0 when all are identical.
"""

import importlib
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]


def main(builtin_dir, feature_selection=True, balance=False, min_cells=10):
    import numpy as np

    import fixtures

    work = Path(tempfile.mkdtemp(prefix="celltypist-differential-"))
    counts = fixtures.write_counts(work / "counts.h5ad", n_cells=180)
    os.environ["TAMARIND_RUN_DIR"] = str(work / "run")
    os.environ["TAMARIND_HYPERPARAMETERS"] = ""
    genes_dir = fixtures.write_gene_tables(work / "genes")
    os.environ["CELLTYPIST_GENES"] = genes_dir
    os.chdir(work)  # the built-in writes to ./out

    sys.path.insert(0, builtin_dir)
    builtin = importlib.import_module("run_celltypist")
    job = {"input_path": counts, "input_format": "h5ad", "input_name": "counts.h5ad", "gene_column": None, "counts_layer": None,
           "label_column": "cell_type",
           "settings": {"min_cells_per_type": min_cells, "feature_selection": feature_selection, "balance_cell_types": balance}}
    builtin.run_finetune(job)
    expected = json.loads((work / "out" / "metrics.json").read_text())
    summary = json.loads((work / "out" / "summary.json").read_text())
    with open(work / "out" / "model.pkl", "rb") as fh:
        theirs = pickle.load(fh)

    from celltypist_tool import core

    saved = {}
    ours = core.train(counts_file=counts, label_column="cell_type", gene_column=None, counts_layer=None,
                      hp={"minCellsPerType": min_cells, "featureSelection": feature_selection, "balanceCellTypes": balance},
                      ckpt_writer=lambda step, metrics, save_fn, sidecar=None, sidecar_name=None: saved.update(save=save_fn))
    mine_dir = work / "ours-model"
    mine_dir.mkdir()
    saved["save"](mine_dir)
    with open(mine_dir / "model.pkl", "rb") as fh:
        mine = pickle.load(fh)

    problems = []
    for key, value in (("accuracy", expected["accuracy"]), ("macro_f1", expected["macro_f1"])):
        if ours["summary"][key] != value:
            problems.append(f"{key}: built-in {value} vs ours {ours['summary'][key]}")
    if ours["summary"]["per_cell_type_f1"] != expected["per_cell_type_f1"]:
        problems.append("per-cell-type F1 differs")
    for key in ("cells_trained", "cells_validated", "cell_types", "genes", "mini_batch", "feature_selection", "species"):
        if ours["summary"][key] != summary[key]:
            problems.append(f"{key}: built-in {summary[key]} vs ours {ours['summary'][key]}")
    a, b = theirs["Model"], mine["Model"]
    for attr in ("coef_", "intercept_", "classes_", "features"):
        x, y = getattr(a, attr, None), getattr(b, attr, None)
        if x is None and y is None:
            continue
        if not np.array_equal(np.asarray(x), np.asarray(y)):
            problems.append(f"model.{attr} differs")
    for attr in ("mean_", "scale_"):
        if not np.array_equal(getattr(theirs["Scaler_"], attr), getattr(mine["Scaler_"], attr)):
            problems.append(f"scaler.{attr} differs")
    print(f"settings: feature_selection={feature_selection} balance={balance} min_cells={min_cells}")
    print(f"built-in: accuracy {expected['accuracy']} macro_f1 {expected['macro_f1']}; ours: {ours['logged']}")
    for problem in problems:
        print("DIFFERENT:", problem)
    print("IDENTICAL" if not problems else f"{len(problems)} difference(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
