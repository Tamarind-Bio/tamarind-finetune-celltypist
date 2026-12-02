"""Build-time only: build the Ensembl gene ID -> symbol tables CellTypist needs, from the pinned Ensembl release 116 GTFs.

Run by the Dockerfile (the runtime has no network):  python bake_genes.py /opt/celltypist/genes

Writes <dest>/human.tsv.gz and <dest>/mouse.tsv.gz with the columns ensembl_id and symbol: every gene of the GTF that has a gene_name,
sorted by Ensembl ID. The text of each table is checked against a sha256 (and the downloads against theirs). Both tables are
byte-identical to the ones in the built-in celltypist image. Standard library only.
"""
import gzip
import hashlib
import os
import re
import sys
import urllib.request

SOURCES = {
    "human": {
        "url": "https://ftp.ensembl.org/pub/release-116/gtf/homo_sapiens/Homo_sapiens.GRCh38.116.gtf.gz",
        "gtf_sha256": "ed992f0eac7197d9627bda618f8f831ba355c95bd5d0796af785387d462828b6",
        "table_sha256": "238d7c05ff70c02203328bdb7e653925061d6b4abfa9e541c5c5d5b74fc75dc8",
    },
    "mouse": {
        "url": "https://ftp.ensembl.org/pub/release-116/gtf/mus_musculus/Mus_musculus.GRCm39.116.gtf.gz",
        "gtf_sha256": "5c29fd9e3157cf40fdbbf76ab25bfe7f79aa61313e0b672664ddb0cb251c02e1",
        "table_sha256": "a02427746a2695908e1a5b8e3ff756c3af85d83984a928ba875ab4a25b7b68a8",
    },
}


def fetch(url, dest, sha256):
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=600) as response, open(dest, "wb") as out:
        while True:
            chunk = response.read(1 << 22)
            if not chunk:
                break
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != sha256:
        os.remove(dest)
        raise SystemExit(f"{url}: sha256 {digest.hexdigest()}, expected {sha256}")
    print(f"ok {dest}", flush=True)


def table_text(gtf_path):
    names = {}
    with gzip.open(gtf_path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            cols = line.split("\t", 9)
            if cols[2] != "gene":
                continue
            gene_id = re.search(r'gene_id "([^"]+)"', cols[8]).group(1)
            gene_name = re.search(r'gene_name "([^"]+)"', cols[8])
            if gene_name:
                names.setdefault(gene_id, gene_name.group(1))
    return "ensembl_id\tsymbol\n" + "".join(f"{k}\t{names[k]}\n" for k in sorted(names))


def main(dest):
    os.makedirs(dest, exist_ok=True)
    for species, source in SOURCES.items():
        gtf = os.path.join(dest, f"{species}.gtf.gz")
        fetch(source["url"], gtf, source["gtf_sha256"])
        text = table_text(gtf)
        if hashlib.sha256(text.encode()).hexdigest() != source["table_sha256"]:
            raise SystemExit(f"{species} gene table does not match the pinned sha256")
        with gzip.open(os.path.join(dest, f"{species}.tsv.gz"), "wt", newline="") as out:
            out.write(text)
        os.remove(gtf)
        print(f"ok {species}.tsv.gz ({text.count(chr(10)) - 1} genes)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/opt/celltypist/genes")
