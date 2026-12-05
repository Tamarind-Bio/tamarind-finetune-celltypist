"""CellTypist cell-type classifier: train on your own labelled cells, then label new ones.

Port of the built-in celltypist-finetune (training) and celltypist-inference (serving) tools, tamarind-utils @ 902329d6
(run_scripts/run_celltypist.py), reporting through tm_track. The algorithm, defaults and data preparation are the built-in's;
see README.md for the differences. Inputs arrive as environment variables (and /app/inputs/), hyperparameters through
tm.hyperparameters(). Decorator arguments are literals: the platform reads this file without importing it.

celltypist.train is ONE scikit-learn fit (logistic regression, or a mini-batch SGD fit), not a training loop: there is nothing
per-step to hook, so no live curve. The run reports the validation scores and datasets once, after the fit.
"""

# celltypist_tool sets the thread-count variables before numpy loads: keep this import first.
from celltypist_tool import core
from celltypist_tool import singlecell_io as scio

import json
import os
import sys
from pathlib import Path

import tamarind as tm

import tm_track


@tm.training_run(
    gpu="None",          # CPU only, as the built-in
    memory="48Gi",       # the built-in started at 32Gi and retried at 64/128/256Gi; a custom tool cannot retry. 14.6 GiB was the
                         # built-in's measured peak at 97,499 cells, so 48Gi covers about 300,000 cells (README, Memory envelope).
    cpu=4,
    timeout_hours=16,    # the built-in sets no hard timeout, so the platform default of 16 h applied
    hyperparameters={
        # The form settings of the built-in celltypist-finetune (job_settings.js at the website pin): same names, defaults, bounds.
        "minCellsPerType": tm.Int(10, 5, 1000, display_name="Minimum cells per cell type",
                                  description="Cell types with fewer labelled cells than this are left out of training. Changes which cells are validated: runs that differ in it are not comparable."),
        "featureSelection": tm.Bool(True, display_name="Select informative genes",
                                    description="Train once on all genes, then again on the genes that matter most to each cell type (CellTypist's feature selection)."),
        "balanceCellTypes": tm.Bool(False, display_name="Balance cell types",
                                    description="Sample every cell type equally while training, so rare types are not drowned out. Trains with mini-batch SGD."),
    },
    objective=("val/macro_f1", "max"),
    artifact="model",
    plots=[
        {"type": "distribution", "metric": "val/macro_f1"},
        {"type": "distribution", "metric": "val/accuracy"},
        {"type": "scatter", "metric": "val/macro_f1", "x": "minCellsPerType"},
    ],
)
def main():
    hp = tm.hyperparameters()
    # No pretrained weights exist: the image bakes none and every model is fitted from scratch (Dockerfile, README
    # "Weights: none"), so the architecture is recorded instead. A logistic-regression classifier either way: balancing
    # and large training sets only change the solver to mini-batch SGD.
    tm.base_model("celltypist-logistic-regression")
    try:
        result = core.train(
            counts_file=os.environ.get("countsFile", ""),
            label_column=core.column_name(os.environ.get("labelColumn"), "label column"),
            gene_column=core.column_name(os.environ.get("geneColumn"), "gene column"),
            counts_layer=core.column_name(os.environ.get("countsLayer"), "counts layer"),
            hp=hp,
        )
    except scio.InputError as exc:
        scio.fail(exc)
    # The scores at the checkpoint's step, so the registered model carries them (step-less scores do not).
    tm_track.log_final(result["logged"], result["step"])
    with open(tm.run_dir() / "training_summary.json", "w") as fh:
        json.dump(result["summary"], fh, indent=2, default=str)
    print(json.dumps({k: v for k, v in result["summary"].items() if k not in ("per_cell_type_f1", "cell_types_left_out")}),
          flush=True)


@tm.predictor(
    gpu="None",
    memory="48Gi",       # the built-in started at 32Gi and retried up to 256Gi; same envelope as training (README)
    inputs=[
        {"name": "countsFile", "type": "file", "extension": ["h5ad", "h5", "zip"], "required": True, "displayName": "Count matrix",
         "descr": "Single-cell counts as an .h5ad file, a 10x .h5 file, or a zipped 10x folder. Up to 5 GB. Raw counts work best; data already log-normalized to 10,000 counts per cell is also accepted."},
        {"name": "geneColumn", "type": "text", "required": False, "displayName": "Gene ID column",
         "descr": "Gene-metadata column that holds gene symbols or Ensembl IDs, if the gene names don't."},
        {"name": "countsLayer", "type": "text", "required": False, "displayName": "Counts layer",
         "descr": "Layer that holds the raw counts, if the main matrix holds normalized values."},
        {"name": "majorityVoting", "type": "boolean", "default": False, "required": False, "displayName": "Refine labels by cluster",
         "descr": "Over-cluster the cells and give every cluster its most common label. Adds a few minutes on large datasets."},
    ],
    outputs={"cell_id": "string", "celltypist_custom_label": "string", "celltypist_custom_label_score": "number"},
)
class CellTypistClassifier:
    """Labels every cell of a count matrix with the model this tool trained (the built-in celltypist-inference)."""

    def load(self, artifact_dir):
        self.classifier = core.Classifier()
        self.classifier.load(artifact_dir)

    def predict(self, inputs):
        # Non-file inputs arrive in inputs.json; fall back to the environment variable of the same name.
        def value(name):
            return inputs.get(name) if inputs.get(name) not in (None, "") else os.environ.get(name)

        predictions = os.environ.get("TAMARIND_PREDICTIONS_FILE")
        out_dir = Path(predictions).parent if predictions else tm.run_dir()
        # Beside predictions.csv: results.h5ad, cells.csv, summary.json (the built-in's files; this tool has no embedding).
        return self.classifier.predict(value("countsFile"), value("geneColumn"), value("countsLayer"),
                                       majority_voting=value("majorityVoting"), out_dir=str(out_dir))


if __name__ == "__main__":
    sys.exit(main())
