# CellTypist cell-type classifier training and serving. CPU only. Public base image; no network at run time.
# The pins are the built-in celltypist image's (requirements.txt); scikit-learn 1.6.1 is required (see the comments there).
FROM python:3.11.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# celltypist from the pinned upstream commit (Teichlab/celltypist fe357564..., MIT; its celltypist/ tree is the one the
# built-in image ships), installed without its dependency list so nothing it declares can move a pin. The SDK from a pinned
# commit of the public repo (PyPI 0.7.1 lacks tm.log_dataset and @tm.splitter).
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt \
    && pip install --no-deps https://github.com/Teichlab/celltypist/archive/fe357564a6625d3b1732a022fd39f18e55696e80.tar.gz \
    && pip install https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz \
    && pip check

# Ensembl gene ID -> symbol tables (Ensembl release 116), built at image build from the pinned GTFs (bake_genes.py), OUTSIDE /app.
# The built-in models are NOT baked: training does not use them and this tool serves only models it trained.
COPY bake_genes.py /opt/celltypist-build/bake_genes.py
RUN python /opt/celltypist-build/bake_genes.py /opt/celltypist/genes \
    && rm -rf /opt/celltypist-build \
    && mkdir -p /opt/celltypist/home && chmod -R a+rwX /opt/celltypist/home && chmod -R a+rX /opt/celltypist

# celltypist creates its data folder on import; point it somewhere writable and fixed. The tool runs as a non-root user.
ENV CELLTYPIST_FOLDER=/opt/celltypist/home CELLTYPIST_GENES=/opt/celltypist/genes \
    NUMBA_CACHE_DIR=/tmp/numba MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app
COPY . /app
