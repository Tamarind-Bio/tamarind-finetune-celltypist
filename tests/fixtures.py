"""Fixtures built in code (no data file is committed): a small labelled count matrix and a gene table in the image's layout."""

import gzip
import os
from pathlib import Path

import numpy as np

N_GENES = 400  # above FEATURE_SELECTION_TOP_GENES (300), so the default feature-selection path runs


def symbols():
    return [f"GENE{i:04d}" for i in range(N_GENES)]


def ensembl_ids():
    return [f"ENSG{i + 1:011d}" for i in range(N_GENES)]


def write_gene_tables(genes_dir):
    """genes_dir/human.tsv.gz: ensembl_id, symbol, as the image bakes it."""
    Path(genes_dir).mkdir(parents=True, exist_ok=True)
    rows = ["ensembl_id\tsymbol"] + [f"{e}\t{s}" for e, s in zip(ensembl_ids(), symbols())]
    with gzip.open(Path(genes_dir) / "human.tsv.gz", "wt") as fh:
        fh.write("\n".join(rows) + "\n")
    return str(genes_dir)


def write_counts(path, n_cells=150, seed=0, ensembl=False, labelled=True):
    """An .h5ad of raw integer counts: 3 cell types, each with its own block of high genes."""
    import anndata
    import pandas as pd
    import scipy.sparse as sp

    rng = np.random.default_rng(seed)
    types = np.array(["alpha", "beta", "gamma"])[np.arange(n_cells) % 3]
    base = rng.poisson(0.5, size=(n_cells, N_GENES))
    block = N_GENES // 3
    for k, t in enumerate(["alpha", "beta", "gamma"]):
        base[np.ix_(types == t, np.arange(k * block, (k + 1) * block))] += rng.poisson(4, size=((types == t).sum(), block))
    obs = pd.DataFrame(index=[f"cell{i}" for i in range(n_cells)])
    if labelled:
        obs["cell_type"] = types
    genes = ensembl_ids() if ensembl else symbols()
    anndata.AnnData(X=sp.csr_matrix(base.astype(np.float32)), obs=obs, var=pd.DataFrame(index=genes)).write_h5ad(path)
    return str(path)


def env(monkeypatch, genes_dir, run_dir, counts, **extra):
    from celltypist_tool import core

    monkeypatch.setattr(core, "GENES_DIR", str(genes_dir))
    monkeypatch.setenv("CELLTYPIST_GENES", str(genes_dir))
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(run_dir))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", "")
    monkeypatch.setenv("countsFile", str(counts))
    monkeypatch.setenv("labelColumn", "cell_type")
    for key, value in extra.items():
        monkeypatch.setenv(key, str(value))
    os.environ.pop("TAMARIND_MODE", None)
