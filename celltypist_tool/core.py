"""CellTypist cell-type classifier: normalization, gene mapping, training and labelling.

Source: tamarind-utils run_scripts/run_celltypist.py at 902329d6fde8543587ff656785029af3b68cfbf8 (Tamarind's own code),
ported from the built-in celltypist-finetune and celltypist-inference tools. Every helper carried from that file (the
constants, available_cpus, phase, the pickle allowlist and load_model, the normalization and gene-mapping functions,
layout_pca, annotate_in_chunks, over_clusters, load_cells, cap_per_type, _symbol_species) is verbatim. Changes are
marked "tamarind-finetune:":
  * the built-in-model mode (annotate) stays on the built-in celltypist tool and is not carried;
  * predict() takes an output folder and returns the per-cell table as well;
  * run_finetune is re-shaped as train(): the celltypist.train call, its arguments and every step before it are unchanged;
    the validation scores are reported through tm_track and the model is saved as one checkpoint. There is NO training loop to
    hook (celltypist.train is one scikit-learn fit), so there is no live curve;
  * the training job does not finish by labelling every cell of the uploaded file (that is the predictor).
celltypist (upstream, MIT) is installed in the image from a pinned commit and imported lazily.
"""
import gzip
import math
import os
import pickle
import re
import time

def available_cpus():
    """CPUs this container may use: its cgroup quota, not the node's core count.

    os.cpu_count() in a pod is the whole node, so BLAS, numba and the trainer's n_jobs would
    each start that many workers against a quota of a few CPUs (and logistic regression's
    worker processes each take a copy of the training matrix).
    """
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max":
            return max(1, int(int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    try:
        quota = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        period = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if quota > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    return os.cpu_count() or 1

CPUS = available_cpus()
# Set before numpy, scanpy and numba load, which read them once at import.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, str(CPUS))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from . import singlecell_io as scio  # noqa: E402
from .singlecell_io import InputError  # noqa: E402

# tamarind-finetune: the gene tables (Ensembl ID -> symbol) are baked into the image (bake_genes.py), not the built-in models.
GENES_DIR = os.environ.get("CELLTYPIST_GENES", "/opt/celltypist/genes")

TARGET_SUM = 1e4
# log1p(10,000) is 9.2104; CellTypist refuses anything above 9.22 as not log1p per 10k.
LOG1P_MAX = 9.22
# How far a cell's expm1 total may sit from 10,000 and still count as normalized to 10k.
LIBRARY_TOLERANCE = 0.01
LIBRARY_SAMPLE = 500
LAYOUT_HVGS = 2500
LAYOUT_PCS = 50
# Upstream scales the query densely (cells x model genes, float64): 50k cells x ~6.6k genes is
# ~2.6 GB per chunk, where a million cells at once would be ~53 GB. Cells are predicted
# independently, so chunking does not change any label.
PREDICT_CHUNK = 50_000
# Above this the layout PCA runs on the sparse matrix (implicit centering) instead of a dense,
# scaled copy: 4 GiB is ~430k cells x 2,500 genes, and prediction never needs the layout.
LAYOUT_DENSE_MAX_BYTES = 4 * 1024**3
# Training densifies the matrix (StandardScaler with centering), so it runs on the most
# variable genes: 100k cells x 6,000 genes is 2.4 GB in float32, where every gene would be ~12 GB.
TRAIN_MAX_GENES = 6000
# And on at most this many cells (12 GB dense at 6,000 genes), sampled in proportion per cell type.
TRAIN_MAX_CELLS = 500_000
# What the pod can hold, checked from the file's headers before loading. Measured: 97,499 cells x
# 21,858 genes peaked at 14.5 GiB (the file, its gene-expression copy and the normalized matrix are
# held together), and the resource config retries up to 256Gi; these caps keep a job inside that.
MAX_CELLS = 1_000_000
MAX_INPUT_BYTES = 40 * 1024**3
# The largest built-in model has 334 cell types. A column with thousands is almost always the
# wrong one (cell barcodes, a numeric score), and the cells x types matrices grow with it.
MAX_CELL_TYPES = 1000
TRAIN_MIN_GENES = 200
VALIDATION_FRACTION = 0.1
# Upstream's advice for big training sets: mini-batch SGD instead of full logistic regression.
MINI_BATCH_CELLS = 50_000
MINI_BATCH_SIZE = 1000
FEATURE_SELECTION_TOP_GENES = 300
RANDOM_STATE = 0

# What a CellTypist model file may contain. A custom model is a file in the customer's own
# prefix, so it is loaded with an allowlist rather than a bare pickle.load.
_ALLOWED_GLOBALS = {
    ("builtins", "str"), ("builtins", "int"), ("builtins", "float"), ("builtins", "dict"),
    ("builtins", "list"), ("builtins", "tuple"), ("builtins", "set"), ("builtins", "slice"),
    ("collections", "OrderedDict"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
    ("numpy.random", "__RandomState_ctor"), ("numpy.random._pickle", "__randomstate_ctor"),
    ("numpy.random._pickle", "__bit_generator_ctor"), ("numpy.random.mtrand", "RandomState"),
    ("numpy.random._mt19937", "MT19937"),
    ("sklearn.linear_model._logistic", "LogisticRegression"),
    ("sklearn.linear_model._stochastic_gradient", "SGDClassifier"),
    # SGDClassifier keeps its Cython loss object, which pickles under its bare module name.
    ("_loss", "CyHalfBinomialLoss"), ("sklearn._loss._loss", "CyHalfBinomialLoss"),
    ("sklearn.preprocessing._data", "StandardScaler"),
}


_START = time.monotonic()


def phase(message):
    print(f"[celltypist {time.monotonic() - _START:7.1f}s] {message}", flush=True)


class _ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"{module}.{name} is not allowed in a CellTypist model")
        return super().find_class(module, name)


def load_model(path):
    """A celltypist Model from a .pkl, refusing anything but the classes a model is made of."""
    from celltypist.models import Model

    try:
        with open(path, "rb") as fh:
            obj = _ModelUnpickler(fh).load()
        model = Model(obj["Model"], obj["Scaler_"], obj.get("description") or {})
        model.classifier.features  # noqa: B018 - a model file without its gene list is unusable
    except (pickle.UnpicklingError, KeyError, AttributeError, TypeError, EOFError) as exc:
        raise InputError(f"The model file is not a CellTypist model ({scio._short(exc)}).")
    return model


def _scale_rows(matrix, factors):
    return sp.csr_matrix(sp.diags(factors.astype(np.float32)) @ sp.csr_matrix(matrix, dtype=np.float32))


def looks_log1p_10k(matrix):
    """True when a matrix reads as log1p of counts normalized to 10,000 per cell."""
    values = scio._values(matrix)
    if values.size == 0 or not np.all(np.isfinite(values)) or values.min() < 0 or values.max() > LOG1P_MAX:
        return False
    rows = np.linspace(0, matrix.shape[0] - 1, min(LIBRARY_SAMPLE, matrix.shape[0])).astype(np.int64)
    sample = matrix[rows]
    sample = sample.expm1() if sp.issparse(sample) else np.expm1(np.asarray(sample))
    totals = np.asarray(sample.sum(axis=1)).ravel()
    totals = totals[totals > 0]
    return totals.size > 0 and bool(np.all(np.abs(totals - TARGET_SUM) <= TARGET_SUM * LIBRARY_TOLERANCE))


def normalized_expression(working, counts_layer=None):
    """(cells x genes csr of counts per 10,000, linear scale; where it came from).

    Raw counts are preferred, from wherever use_raw_counts finds them. A file without counts is
    accepted when X (or .raw, as a scanpy object keeps it beside a scaled X) is already log1p per
    10k, and refused with a message that says what CellTypist needs otherwise.
    """
    try:
        counts = scio.use_raw_counts(working, counts_layer)
    except InputError:
        if counts_layer:
            raise
        candidates = [(working.X, working.var, "X (already normalized)")]
        if working.raw is not None:
            candidates.append((working.raw.X, working.raw.var, ".raw (already normalized)"))
        for matrix, var, where in candidates:
            if looks_log1p_10k(matrix):
                linear = sp.csr_matrix(matrix, dtype=np.float32).expm1()
                totals = np.asarray(linear.sum(axis=1)).ravel()
                _require_expressed(totals, working.obs_names)
                off = np.flatnonzero(np.abs(totals - TARGET_SUM) > TARGET_SUM * LIBRARY_TOLERANCE)
                if off.size:
                    raise InputError(
                        f"The expression in {where.split(' ')[0]} looks log-normalized to 10,000 counts per "
                        f"cell, but {off.size} of {len(totals)} cells are not (for example "
                        f"{', '.join(map(str, working.obs_names[off[:5]]))}). Upload raw counts, or normalize "
                        "every cell the same way."
                    )
                return _with(working, linear, var), where
        raise InputError(
            "CellTypist needs raw counts, or expression already log-normalized to 10,000 counts per "
            "cell (log1p). This file has neither: X is not integer counts, there is no counts layer "
            "or .raw with counts, and X does not sum to 10,000 per cell after undoing the log. "
            "Upload the unnormalized matrix, or name the layer that holds the counts."
        )
    totals = np.asarray(counts.X.sum(axis=1)).ravel()
    _require_expressed(totals, counts.obs_names)
    factors = TARGET_SUM / totals
    return _with(counts, _scale_rows(counts.X, factors), counts.var), counts.uns.get("tamarind_counts_source", "X")


def _require_expressed(totals, cell_names):
    """An empty cell cannot be normalized to 10,000 counts, and a label for it would be noise."""
    empty = np.flatnonzero(totals <= 0)
    if empty.size:
        examples = ", ".join(map(str, cell_names[empty[:5]]))
        raise InputError(
            f"{empty.size} of {len(totals)} cells have no gene expression counts (for example {examples}). "
            "Remove empty cells (droplets with no counts) before uploading."
        )


def _with(template, matrix, var):
    import anndata

    return anndata.AnnData(X=matrix, obs=template.obs.copy(), var=var.copy())


def log1p(adata):
    adata = adata.copy()
    adata.X = sp.csr_matrix(adata.X, dtype=np.float32).log1p()
    return adata


def gene_table(species):
    path = os.path.join(GENES_DIR, f"{species}.tsv.gz")
    if not species or not os.path.exists(path):
        return pd.DataFrame(columns=["ensembl_id", "symbol"])
    with gzip.open(path, "rt") as fh:
        return pd.read_csv(fh, sep="\t", dtype=str).dropna()


def model_vocab(features, species=None):
    """(vocab table for singlecell_io.map_genes, target namespace, species) for a model's genes.

    A model names its genes by symbol (every built-in model) or, for a custom model trained on
    a file without symbols, by Ensembl ID. Either way map_genes needs an ensembl_id column; for
    a symbol model it comes from the species table so a query file with Ensembl IDs can still be
    mapped, and a symbol the table lacks gets a placeholder ID that only a symbol query matches.
    """
    features = pd.Index(pd.Index(features).astype(str))
    info = scio.classify_gene_ids(features)
    if info["kind"] == "ensembl":
        ids = features.map(scio.strip_version)
        table = gene_table(info["species"]).drop_duplicates("ensembl_id").set_index("ensembl_id")["symbol"]
        symbols = [table.get(i, i) for i in ids]
        # Every trained ID stays: map_genes resolves a symbol shared by two IDs only for a symbol query.
        vocab = pd.DataFrame({"ensembl_id": ids, "symbol": symbols})
        return vocab, "ensembl", info["species"]
    table = gene_table(species)
    table = table[table["symbol"].isin(set(features))]
    known = set(table["symbol"])
    placeholders = pd.DataFrame({"ensembl_id": [f"CELLTYPIST:{g}" for g in features if g not in known],
                                 "symbol": [g for g in features if g not in known]})
    vocab = pd.concat([table[["ensembl_id", "symbol"]], placeholders], ignore_index=True)
    # map_genes renames by ensembl_id -> symbol, so one ID must name one model gene.
    return vocab.drop_duplicates("ensembl_id"), "symbol", species


def min_genes_for(n_features):
    return int(min(500, max(10, n_features // 4)))


def map_to_model(linear, features, species, gene_column):
    """The cells restricted and renamed to the model's genes, log1p'd, plus the mapping stats."""
    query_species = scio.classify_gene_ids(scio.input_gene_ids(linear, gene_column))["species"]
    vocab, target, model_species = model_vocab(features, species or query_species)
    mapped, stats = scio.map_genes(linear, vocab, target=target, gene_column=gene_column,
                                   min_genes=min_genes_for(len(features)), species=model_species)
    stats["gene_overlap"] = round(stats["genes_used"] / max(len(features), 1), 4)
    stats["model_genes"] = int(len(features))
    return log1p(mapped), stats


def layout_pca(linear):
    """PCA of the log-normalized expression on its most variable genes, as upstream lays cells out."""
    import scanpy as sc

    adata = log1p(linear)
    adata.var_names_make_unique()
    n_comps = int(min(LAYOUT_PCS, adata.n_obs - 1, adata.n_vars - 1))
    if n_comps < 2:
        return None
    sc.pp.filter_genes(adata, min_cells=min(5, adata.n_obs))
    # The layout is auxiliary: a matrix too small or sparse for a PCA gets no UMAP, not an error.
    if adata.n_vars < 3:
        return None
    sc.pp.highly_variable_genes(adata, n_top_genes=min(LAYOUT_HVGS, adata.n_vars))
    adata = adata[:, adata.var["highly_variable"].values].copy()
    if adata.n_obs * adata.n_vars * 4 <= LAYOUT_DENSE_MAX_BYTES:
        adata.X = np.asarray(adata.X.todense(), dtype=np.float32)
        sc.pp.scale(adata, max_value=10)
    n_comps = int(min(n_comps, adata.n_vars - 1))
    if n_comps < 2:
        return None
    sc.pp.pca(adata, n_comps=n_comps, random_state=RANDOM_STATE)
    return np.asarray(adata.obsm["X_pca"], dtype=np.float32)


def annotate_in_chunks(query, model, clusters=None):
    """(best-match labels, final labels, final-label probabilities), predicted PREDICT_CHUNK cells at
    a time. Each chunk's full cells x cell-types matrices are dropped once read. Majority voting
    needs the probability of a label only known after all chunks, so with clusters (which the
    caller computes only up to scio.UMAP_MAX_CELLS) a float32 probability matrix is kept."""
    import celltypist

    best, best_scores, probs = [], [], []
    classes = None
    for start in range(0, query.n_obs, PREDICT_CHUNK):
        part = celltypist.annotate(query[start:start + PREDICT_CHUNK].copy(), model=model)
        matrix = part.probability_matrix
        classes = matrix.columns
        labels = part.predicted_labels["predicted_labels"].astype(str).values
        best.append(labels)
        best_scores.append(matrix.values[np.arange(len(labels)), classes.get_indexer(labels)].astype(np.float32))
        if clusters is not None:
            probs.append(matrix.values.astype(np.float32))
        del part, matrix
    best = np.concatenate(best)
    if clusters is None:
        return best, best, np.concatenate(best_scores)
    votes = pd.crosstab(pd.Series(best, name="label"), pd.Series(np.asarray(clusters), name="cluster"))
    majority = votes.idxmax(axis=0).astype(str)
    final = majority.reindex(np.asarray(clusters)).values
    probs = np.concatenate(probs)
    return best, final, probs[np.arange(len(final)), classes.get_indexer(final)]


def over_clusters(pca):
    """Leiden over-clustering at upstream's size-scaled resolution, for majority voting."""
    import anndata
    import scanpy as sc

    holder = anndata.AnnData(X=sp.csr_matrix((pca.shape[0], 1), dtype=np.float32))
    holder.obsm["X_pca"] = pca
    sc.pp.neighbors(holder, n_neighbors=10, use_rep="X_pca", random_state=RANDOM_STATE)
    n = pca.shape[0]
    resolution = 5 if n < 5000 else 10 if n < 20000 else 15 if n < 40000 else 20 if n < 100000 else 25 if n < 200000 else 30
    sc.tl.leiden(holder, resolution=resolution, key_added="over_clustering", flavor="igraph",
                 n_iterations=2, random_state=RANDOM_STATE)
    return holder.obs["over_clustering"].astype(str).values


def load_cells(job):
    scio.check_input_limits(job, max_cells=MAX_CELLS, max_bytes=MAX_INPUT_BYTES)
    original = scio.load(job["input_path"], job.get("input_format"))
    working = scio.keep_feature_type(original)
    for role in ("label", "batch", "condition"):
        column = job.get(f"{role}_column")
        if column:
            scio.check_obs_column(working, column, role)
    return original, working


def cap_per_type(idx, y, cap, floor):
    """At most `cap` of `idx`, each cell type sampled in proportion but keeping at least `floor`."""
    if len(idx) <= cap:
        return idx
    rng = np.random.default_rng(RANDOM_STATE)
    labels = y[idx]
    groups = [idx[labels == label] for label in pd.unique(labels)]
    # The floor shrinks when the types are too many for it to fit under the cap; the slots left
    # over are shared in proportion to each type's remaining cells, so the total never exceeds cap.
    base = np.array([min(len(g), floor, cap // len(groups)) for g in groups])
    rest = np.array([len(g) for g in groups]) - base
    extra = np.floor((cap - base.sum()) * rest / max(rest.sum(), 1)).astype(int)
    take = base + np.minimum(extra, rest)
    return np.sort(np.concatenate([rng.choice(g, size=n, replace=False) for g, n in zip(groups, take)]))


def _symbol_species(genes):
    """Human symbols are upper case, mouse ones capitalized; used only to pick a gene table later."""
    letters = [g for g in genes[:2000] if any(c.isalpha() for c in g)]
    if not letters:
        return None
    upper = np.mean([g.upper() == g for g in letters])
    return "human" if upper >= 0.8 else "mouse" if upper <= 0.2 else None


# ---------------------------------------------------------------------------------------------
# tamarind-finetune: settings, training with reporting, labelling
# ---------------------------------------------------------------------------------------------

SINGLECELL_MAX_INPUT_BYTES = 5 * 1024**3  # the built-in's upload ceiling (singlecell_inputs.py:27)
TRAIN_EXTENSIONS = (".h5ad",)
PREDICT_EXTENSIONS = (".h5ad", ".h5", ".zip")
MODEL_FILE = "model.pkl"
CELLTYPIST_MODEL_NAME = "celltypist_custom"  # run_inference's output key: celltypist_custom_label, _label_score
MIN_CELLS_BOUNDS = (5, 1000)  # job_settings.js celltypist-finetune minCellsPerType at the website pin


def check_settings(hp):
    """The built-in's get_inputs validation: minCellsPerType a whole number 5-1000, two checkboxes."""
    low, high = MIN_CELLS_BOUNDS
    number = float(hp["minCellsPerType"])
    if not math.isfinite(number) or number != int(number) or not low <= number <= high:
        raise InputError(f"minCellsPerType must be a whole number from {low} to {high}, got {hp['minCellsPerType']!r}.")
    return {"min_cells_per_type": int(number), "feature_selection": bool(hp["featureSelection"]),
            "balance_cell_types": bool(hp["balanceCellTypes"])}


def resolve_input_file(value, name, extensions):
    """The staged file for input `name`. `value` is the input's value (a path, or a name under /app/inputs/)."""
    from pathlib import Path

    value = (value or os.environ.get(name) or "").strip()
    inputs_dir = Path(os.environ.get("TAMARIND_INPUTS_DIR", "/app/inputs"))
    path = None
    for candidate in ([Path(value), inputs_dir / value, inputs_dir / Path(value).name] if value else []):
        if candidate.is_file():
            path = candidate
            break
    if path is None and inputs_dir.is_dir():
        found = sorted(p for p in inputs_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions)
        named = [p for p in found if p.name.startswith(name)]
        path = (named or found or [None])[0]
    if path is None:
        raise InputError("Upload a count matrix: an .h5ad file" + (
            ", a 10x .h5 matrix, or a zipped 10x MTX folder." if ".zip" in extensions else "."))
    if path.suffix.lower() not in extensions:
        raise InputError(f"Unsupported file type {path.suffix.lower() or '(none)'} for the count matrix. Upload " + (
            "an .h5ad file, a 10x .h5 matrix, or a zipped 10x MTX folder (.zip)." if ".zip" in extensions
            else "an .h5ad file: training needs each cell's cell type, which only an AnnData file can hold."))
    size = path.stat().st_size
    if size == 0:
        raise InputError("The count-matrix file is empty.")
    if size > SINGLECELL_MAX_INPUT_BYTES:
        raise InputError("The count-matrix file is larger than 5 GB.")
    return str(path)


def column_name(value, label):
    """A metadata column or layer name: a short plain string, or None when blank (singlecell_inputs.column_name_setting)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    value = str(value).strip()
    if len(value) > 128 or re.search(r"[\x00-\x1f\x7f]", value):
        raise InputError(f"The {label} must be a plain column name of at most 128 characters.")
    return value


def truthy(value):
    """A boolean input as the environment or inputs.json delivers it (checkbox_setting's rule)."""
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def make_job(path, gene_column=None, counts_layer=None, label_column=None, settings=None):
    """The job dict the built-in's staging wrote to sc_input/job.json, for load_cells / predict."""
    return {"input_path": path, "input_format": scio.detect_format(path), "input_name": os.path.basename(path),
            "gene_column": gene_column, "counts_layer": counts_layer, "label_column": label_column,
            "settings": settings or {}}


def predict(job, model, model_name, species, extra_summary, out_dir):
    """The built-in's predict (run_celltypist.py:390-428): labels, scores, layout and, with majority voting, over-clusters.

    tamarind-finetune: writes to out_dir (the built-in wrote to ./out) and returns (summary, per-cell table); the table
    carries the best-match label and over-cluster of a voted run, which the built-in kept only in results.h5ad.
    """
    settings = job.get("settings") or {}
    majority_voting = bool(settings.get("majority_voting"))
    original, working = load_cells(job)
    linear, source = normalized_expression(working, job.get("counts_layer"))
    query, stats = map_to_model(linear, model.classifier.features, species, job.get("gene_column"))
    phase(f"{query.n_obs} cells, {stats['genes_used']} of the model's {stats['model_genes']} genes "
          f"found (expression from {source})")
    # Above the output's UMAP limit there is no layout to show, so neither the PCA nor the
    # clustering it feeds is computed: both scale with cells and prediction does not need them.
    laid_out = query.n_obs <= scio.UMAP_MAX_CELLS
    pca = layout_pca(linear) if laid_out else None
    phase("PCA done" if laid_out else "layout skipped (too many cells)")
    clusters = None
    voted = majority_voting and query.n_obs > 50 and pca is not None
    if voted:
        clusters = over_clusters(pca)
        phase(f"over-clustered into {len(set(clusters))} clusters")
    best, labels, scores = annotate_in_chunks(query, model, clusters if voted else None)
    phase("labels predicted")

    key = re.sub(r"[^A-Za-z0-9_]+", "_", model_name).strip("_").lower()
    if voted:
        original.obs[f"{key}_best_match"] = pd.Categorical(best)
        original.obs[f"{key}_cluster"] = pd.Categorical(clusters)
    summary = {
        "majority_voting": voted,
        "expression_source": source,
        "cell_types_in_model": int(len(model.classifier.classes_)),
        **stats,
        **extra_summary,
    }
    if majority_voting and not voted:
        summary["majority_voting_skipped"] = ("too few cells to cluster (50 or fewer)" if laid_out else
                                              f"more than {scio.UMAP_MAX_CELLS} cells, too many to cluster")
    summary, table = scio.write_outputs(original, out_dir, "celltypist", model_name, labels=labels,
                                        label_scores=scores, umap_basis=pca, extra_summary=summary)
    if voted:
        table[f"{key}_best_match"] = best
        table[f"{key}_cluster"] = clusters
    return summary, table


def train(*, counts_file, label_column, gene_column, counts_layer, hp, ckpt_writer=None):
    """The built-in's run_finetune (run_celltypist.py:448-572) with the final reporting.

    There is no training loop to hook: celltypist.train is one scikit-learn fit (train.py:126 or 164 of celltypist), so
    nothing is logged while it runs. After it, the validation scores and the datasets are reported and the model is
    saved as the run's one checkpoint. ckpt_writer is tm_track.save_checkpoint, injected for tests.
    """
    import celltypist
    import scanpy as sc
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split

    import tm_track

    settings = check_settings(hp)
    if not label_column:
        raise InputError("Choose the cell metadata column that holds the cell types to learn.")
    job = make_job(resolve_input_file(counts_file, "countsFile", TRAIN_EXTENSIONS), gene_column, counts_layer,
                   label_column, settings)
    min_cells = settings["min_cells_per_type"]
    original, working = load_cells(job)
    del original  # the built-in kept it for results.h5ad; training writes none
    linear, source = normalized_expression(working, job.get("counts_layer"))
    phase(f"{working.n_obs} cells x {working.n_vars} genes loaded (expression from {source})")

    labels = working.obs[label_column]
    labeled = labels.notna() & (labels.astype(str).str.strip() != "")
    labels = labels.astype(str).str.strip()
    counts = labels[labeled].value_counts()
    dropped = counts[counts < min_cells]
    keep = labeled & ~labels.isin(dropped.index)
    kept_types = counts[counts >= min_cells]
    if len(kept_types) > MAX_CELL_TYPES:
        raise InputError(
            f"'{label_column}' has {len(kept_types)} cell types with {min_cells} or more cells; training "
            f"supports at most {MAX_CELL_TYPES}. Check that this is the cell type column and not, for "
            "example, cell barcodes or a numeric value."
        )
    if len(kept_types) < 2:
        raise InputError(
            f"Training needs at least two cell types with {min_cells} or more labeled cells each in "
            f"'{label_column}'; this file has {len(kept_types)}. Lower the minimum cells per cell "
            "type, or label more cells."
        )

    # The file's own genes, de-duplicated and version-stripped, through the same mapper the
    # query side uses, so a model's gene names come out in the namespace inference expects.
    ids = scio.input_gene_ids(linear, job.get("gene_column"))
    info = scio.classify_gene_ids(ids)
    stripped = ids.map(scio.strip_version) if info["kind"] == "ensembl" else ids
    if info["kind"] == "ensembl":
        vocab, target = pd.DataFrame({"ensembl_id": stripped, "symbol": stripped}), "ensembl"
    else:
        vocab, target = pd.DataFrame({"ensembl_id": [f"CELLTYPIST:{g}" for g in ids], "symbol": ids}), "symbol"
    genes_adata, stats = scio.map_genes(linear[keep.values], vocab.drop_duplicates("ensembl_id"), target=target,
                                        gene_column=job.get("gene_column"), min_genes=TRAIN_MIN_GENES)
    train_data = log1p(genes_adata)
    if train_data.n_vars > TRAIN_MAX_GENES:
        hv = train_data.copy()
        sc.pp.highly_variable_genes(hv, n_top_genes=TRAIN_MAX_GENES)
        train_data = train_data[:, hv.var["highly_variable"].values].copy()
    y = labels[keep].values
    index = np.arange(train_data.n_obs)
    # A stratified split needs a validation cell of every type; with few cells per type the
    # tenth can be smaller than the number of types, so it grows to that. Every type keeps at
    # least min_cells - 1 >= 4 cells for training.
    n_val = max(int(np.ceil(VALIDATION_FRACTION * len(index))), len(kept_types))
    fit_idx, val_idx = train_test_split(index, test_size=n_val, stratify=y, random_state=RANDOM_STATE)
    available = len(fit_idx)
    fit_idx = cap_per_type(fit_idx, y, TRAIN_MAX_CELLS, min_cells - 1)
    if len(fit_idx) < available:
        phase(f"training on {len(fit_idx)} of {available} cells, sampled per cell type (cap {TRAIN_MAX_CELLS})")
    # Which cells were trained and validated on, by cell id (a DataFrame's index is not fingerprinted).
    cell_ids = pd.DataFrame({"cell_id": train_data.obs_names.astype(str)})
    tm_track.log_dataset_safe(cell_ids.iloc[fit_idx], "train", name="celltypist train cells", key="cell_id")
    tm_track.log_dataset_safe(cell_ids.iloc[val_idx], "validation", name="celltypist validation cells", key="cell_id")

    balance = bool(settings.get("balance_cell_types"))
    mini_batch = balance or len(fit_idx) > MINI_BATCH_CELLS
    if mini_batch and len(fit_idx) <= MINI_BATCH_SIZE:
        raise InputError(
            f"Balancing cell types trains in batches of {MINI_BATCH_SIZE} cells, and only "
            f"{len(fit_idx)} labeled cells are left for training. Turn balancing off or label more cells."
        )
    genes = np.asarray(train_data.var_names.astype(str))
    feature_selection = bool(settings.get("feature_selection")) and len(genes) > FEATURE_SELECTION_TOP_GENES
    np.random.seed(RANDOM_STATE)
    phase(f"training on {len(fit_idx)} cells x {len(genes)} genes, {len(kept_types)} cell types "
          f"({'mini-batch SGD' if mini_batch else 'logistic regression'}, {CPUS} CPUs)")
    species = info["species"] if info["kind"] == "ensembl" else _symbol_species(genes)
    t0 = time.time()
    model = celltypist.train(
        np.asarray(train_data.X[fit_idx].todense(), dtype=np.float32), labels=y[fit_idx], genes=genes,
        check_expression=False, feature_selection=feature_selection, top_genes=FEATURE_SELECTION_TOP_GENES,
        use_SGD=mini_batch, mini_batch=mini_batch, batch_size=MINI_BATCH_SIZE,
        balance_cell_type=balance, n_jobs=CPUS,
        details=f"trained on '{label_column}' of {job.get('input_name')}",
    )
    model.description.update({"species": species, "gene_id_kind": info["kind"], "label_column": label_column})

    phase("trained")
    train_seconds = round(time.time() - t0, 1)
    val = train_data[val_idx]
    import anndata
    predicted, _, _ = annotate_in_chunks(anndata.AnnData(X=val.X, var=pd.DataFrame(index=val.var_names)), model)
    truth = y[val_idx]
    per_type = f1_score(truth, predicted, labels=list(kept_types.index), average=None, zero_division=0)
    metrics = {
        "accuracy": round(float(accuracy_score(truth, predicted)), 4),
        "macro_f1": round(float(f1_score(truth, predicted, average="macro", zero_division=0)), 4),
    }

    # One checkpoint, step 1: the whole model. The registered model is this directory and carries these scores.
    logged = {"val/accuracy": metrics["accuracy"], "val/macro_f1": metrics["macro_f1"]}
    meta = {"species": species, "gene_id_kind": info["kind"], "label_column": label_column,
            "cell_types": [str(t) for t in kept_types.index], "genes": int(len(model.classifier.features)),
            "feature_selection": feature_selection, "mini_batch": mini_batch, "balance_cell_types": balance}
    save = ckpt_writer or tm_track.save_checkpoint
    save(1, logged, lambda path: model.write(os.path.join(path, MODEL_FILE)), sidecar=meta)

    summary = {
        "trained_on_column": label_column,
        "cells_in_file": int(working.n_obs),
        "cells_trained": int(len(fit_idx)),
        "cells_not_sampled": int(available - len(fit_idx)),
        "cells_validated": int(len(val_idx)),
        "cells_unlabeled": int((~labeled).sum()),
        "cell_types": int(len(kept_types)),
        "cell_types_left_out": {str(k): int(v) for k, v in dropped.items()},
        "genes": int(len(model.classifier.features)),
        "genes_in_file": int(working.n_vars),
        "feature_selection": feature_selection,
        "mini_batch": mini_batch,
        "balance_cell_types": balance,
        "expression_source": source,
        "species": species,
        "train_seconds": train_seconds,
        **metrics,
        "per_cell_type_f1": {k: round(float(v), 4) for k, v in zip(kept_types.index, per_type)},
    }
    return {"logged": logged, "summary": summary, "step": 1}


class Classifier:
    """The built-in celltypist-inference (run_celltypist.py:440-445) behind load() / predict()."""

    def load(self, artifact_dir):
        self.model = load_model(os.path.join(str(artifact_dir), MODEL_FILE))

    def predict(self, counts_file, gene_column=None, counts_layer=None, majority_voting=False, out_dir="."):
        """Rows: cell_id, umap_1, umap_2, celltypist_custom_label, celltypist_custom_label_score (+ best match and cluster
        when majority voting ran); files written to out_dir."""
        job = make_job(resolve_input_file(counts_file, "countsFile", PREDICT_EXTENSIONS),
                       column_name(gene_column, "gene column"), column_name(counts_layer, "counts layer"),
                       settings={"majority_voting": truthy(majority_voting)})
        description = self.model.description or {}
        _, table = predict(job, self.model, CELLTYPIST_MODEL_NAME, description.get("species"),
                           {"trained_on": description.get("details")}, out_dir)
        return table.to_dict("records")
