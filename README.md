# CellTypist Cell Type Classifier (train)

Train a [CellTypist](https://github.com/Teichlab/celltypist) cell-type classifier on your own labelled single-cell RNA-seq data
on Tamarind, see its validation scores in Experiments, and use the trained model to label new count matrices. Open source; fork
it to change the training.

## What it trains

A CellTypist model: a logistic-regression classifier on log1p expression normalized to 10,000 counts per cell, over the
6,000 most variable genes. With the default settings the fit is CellTypist's own two-pass flow (a first pass with feature
selection, then a second pass on the genes that matter most per cell type); with **Balance cell types**, or more than 50,000
training cells, it trains by mini-batch SGD. A 10% stratified validation split is scored once, after the fit.

You supply:

- **Count matrix** (`countsFile`): an `.h5ad` file with each cell's type in the cell table (`obs`). Up to 5 GB. Raw counts work
  best (found in `layers[countsLayer]`, `X`, `layers["counts"]` or `.raw`, in that order); data already log-normalized to 10,000
  counts per cell is also accepted. Genes are symbols or Ensembl IDs (`geneColumn` names a `var` column).
- **Cell type column** (`labelColumn`): the `obs` column with each cell's type. Cells with no value are left out.
- Optional `geneColumn` and `countsLayer`.

## Settings (hyperparameters)

| Setting | Type | Default | Range | Meaning |
|---|---|---|---|---|
| `minCellsPerType` | int | 10 | 5-1000 | Cell types with fewer labelled cells are left out |
| `featureSelection` | bool | true | | CellTypist's feature selection (train, keep the top 300 genes per type, train again) |
| `balanceCellTypes` | bool | false | | Sample every cell type equally; trains with mini-batch SGD |

**Do not sweep `minCellsPerType`.** It changes which cell types, and so which cells, are validated, so runs that differ in it
are not comparable. (`tm.log_dataset` records both sets; Experiments ranks only runs that report the same validation set.)

CellTypist's own knobs (`C`, `alpha`, epochs, the batch size) are not exposed, as in the built-in tool.

## What it reports

**There is no live curve, on purpose.** `celltypist.train` is one scikit-learn fit, not a loop: there is no per-step loss to
report, and rewriting it as an epoch loop would change the algorithm. So the run reports once, after the fit:

- Metrics at step 1: `val/accuracy` and `val/macro_f1` on the 10% validation split, and again as `final/*`. Nothing is
  chosen on that split (there is no early stopping or epoch selection), but see the first limitation below: for inputs
  with more than 6,000 genes the gene selection sees the validation cells, so the scores are mildly optimistic.
- One checkpoint at step 1: the whole model (`model.pkl`, plus `tamarind_sidecar.json` with the species, gene-ID kind,
  label column and cell types). It is registered as the model and carries those scores.
- Datasets: `train` and `validation`, fingerprinted by cell id.
- `training_summary.json` with the cell counts, which cell types were left out, and the per-cell-type F1.

## Known limitations (the built-in tool has them too; a faithful port keeps them)

- **Gene selection before the split.** With more than 6,000 genes, the 6,000 most variable are chosen on all labelled cells
  and only then is the 10% validation split taken, so validation cells influence the feature set and the reported scores are
  not fully held out. Inputs with 6,000 genes or fewer are not affected.
- **Multimodal files with the counts in `.raw`.** Antibody-capture and CRISPR features are dropped from the main matrix, but
  `.raw` keeps them, and when the raw counts are read from `.raw` (normalized `X`, integer counts in `.raw`) those features
  come back before the library-size normalization and can become model features. Keep the counts in `X` or a layer, or
  upload a gene-expression-only file.

## Serving the model

`@tm.predictor`: inputs `countsFile` (`.h5ad`, 10x `.h5` or zipped 10x folder), `geneColumn`, `countsLayer`, and
`majorityVoting` (Leiden over-clustering, then each cluster takes its most common label; skipped for 50 cells or fewer);
outputs `predictions.csv` with one row per cell: `cell_id`, `umap_1`, `umap_2`, `celltypist_custom_label`,
`celltypist_custom_label_score` (the label's probability), and, with majority voting, `celltypist_custom_best_match` and
`celltypist_custom_cluster`. It also writes `results.h5ad`, `cells.csv` and `summary.json` into the job's output folder. There
is no `embeddings.npy`: a linear classifier has no embedding, and the UMAP is laid out from a PCA of the normalized expression.
Cells with no counts are refused with a message, as in the built-in tool. The model file is read through an allowlisted
unpickler.

Models trained by this tool only. Annotation with CellTypist's 22 built-in models stays on the built-in Tamarind `celltypist` tool.

## Differences from the built-in Tamarind tool

Only what the platform forces or tracking needs:

- **Memory is one fixed value: 48Gi** (training and serving). The built-in started at 32Gi and retried at 64, 128 and 256Gi
  after an out-of-memory failure; a custom tool cannot retry. An earlier version of this repo asked for 180Gi, the largest
  size the platform offers, and on staging that job never scheduled (the CPU node pool offers at most about 64 GiB; measured
  2026-12-03), so 48Gi is the largest value that fits there. The built-in's 50Gi disk cannot be set; the custom-tool default
  applies. Time limit 16 h (the built-in set none, so the platform default applied). CPU only, 4 CPUs.
- **Memory envelope (no retry, so know where it ends).** The built-in measured a 14.6 GiB peak when training on 97,499 cells
  (a file of 21,858 genes, mini-batch SGD, 4 CPUs) and notes that memory grows with cells x genes, because the file is held
  with its normalized copy. Scaling that one point as a straight line through zero (14.6 GiB / 97,499 cells, about 157 KiB per
  cell for a file that wide) puts 48Gi at about 320,000 cells, so **treat roughly 300,000 cells as the limit**. It is an
  estimate from one measurement: it assumes a similar gene count and sparsity, was measured on the mini-batch path (above
  50,000 cells), and a wider or denser file reaches 48Gi sooner. A job that runs out of memory is killed and not retried. For
  a larger input, whoever deploys the tool raises `memory` in `train.py` (both decorators) and `config.json` (the platform
  allows up to 180Gi) and needs a node pool that can place it.
- The model is saved as a checkpoint at step 1 and the registered model is that directory (`model.pkl` inside it; the built-in
  registered the single file, and the SDK needs a directory).
- The training job does **not** label every cell of the uploaded file afterwards, and writes no `results.h5ad`, `cells.csv`,
  viewer store or `metrics.json` (it writes `training_summary.json`). Run the predictor on the same file to get those.
- The serving job writes `predictions.csv` (the SDK's file) as well as the built-in's `cells.csv`, and adds the best-match and
  cluster columns of majority voting to the table (the built-in kept them in `results.h5ad` only). `results.h5ad` and
  `summary.json` are not declared as `producedOutputs` (a hand-written block that differs from the decorators fails the
  platform build).
- Input errors print the built-in's `TamarindInputError:` message and exit 2.

## Build notes

The image installs the built-in image's pins (`requirements.txt`; scikit-learn must stay 1.6.1: a `model.pkl` is a pickled
scikit-learn object) and celltypist from commit `fe357564a6625d3b1732a022fd39f18e55696e80` (its `celltypist/` tree is identical
to the one in Tamarind's built-in image). `bake_genes.py` builds the Ensembl-ID-to-symbol tables at build time from the pinned
Ensembl release 116 GTFs (sha256-verified; both tables are byte-identical to the built-in's). The 22 built-in CellTypist
models are not in this image. The build needs the network; the running tool does not.

## Upstream and licences

- Code: [Teichlab/celltypist](https://github.com/Teichlab/celltypist) @ `fe357564a6625d3b1732a022fd39f18e55696e80`, **MIT**.
  The data-reading code in `celltypist_tool/` is Tamarind's own, vendored from `tamarind-utils` @ `902329d6` (file headers say
  which lines).
- Weights: none. Models are trained from scratch on your data. (CellTypist's built-in models, which this repo does not
  include, have no stated licence.)
- Gene symbols: Ensembl release 116 (GTF).

## Develop locally (CPU, no Docker)

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt pytest \
  https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz
uv pip install --python .venv/bin/python --no-deps https://github.com/Teichlab/celltypist/archive/fe357564a6625d3b1732a022fd39f18e55696e80.tar.gz
.venv/bin/python -m pytest tests -q
```

The tests generate a small labelled matrix in code, train for real (nothing is stubbed), serve the model with and without
majority voting, and run `dev/check_conformance.py`. `tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind
finetuning repos and identical in each.
