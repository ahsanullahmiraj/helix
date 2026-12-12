"""Download both datasets to data/raw/ as .h5ad files.

Usage:
    python scripts/01_download_data.py [--force]
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from grn_agent.config import DATASET_FILES, RAW_DIR

# Manual fallbacks if the automatic download fails (e.g. network restrictions).
MANUAL_URLS = {
    "pancreas": "https://github.com/theislab/scvelo_notebooks/raw/master/data/Pancreas/endocrinogenesis_day15.h5ad",
    "paul15": "https://falexwolf.de/data/paul15.h5",
}


def download_pancreas(out: Path) -> None:
    import scvelo as scv

    with tempfile.TemporaryDirectory() as tmp:
        adata = scv.datasets.pancreas(file_path=Path(tmp) / "endocrinogenesis_day15.h5ad")
        adata.write_h5ad(out)


def download_paul15(out: Path) -> None:
    import scanpy as sc

    # scanpy caches the raw .h5 under its datasetdir; point it at a temp folder.
    with tempfile.TemporaryDirectory() as tmp:
        sc.settings.datasetdir = Path(tmp)
        adata = sc.datasets.paul15()
        adata.write_h5ad(out)


DOWNLOADERS = {"pancreas": download_pancreas, "paul15": download_paul15}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, out in DATASET_FILES.items():
        if out.exists() and not args.force:
            print(f"[skip] {name}: {out.relative_to(RAW_DIR.parent.parent)} exists")
            continue
        print(f"[get ] {name} ...")
        try:
            DOWNLOADERS[name](out)
        except Exception as exc:  # noqa: BLE001 - report any download failure
            failed.append(name)
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
            print(f"       Manual download URL: {MANUAL_URLS[name]}")
            continue
        import anndata as ad

        a = ad.read_h5ad(out, backed="r")
        print(f"[ ok ] {name}: {a.n_obs} cells x {a.n_vars} genes, layers={list(a.layers.keys())}")
        a.file.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
