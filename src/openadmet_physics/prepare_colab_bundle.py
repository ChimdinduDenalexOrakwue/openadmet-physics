#!/usr/bin/env python3
"""Bundle curated zero-leakage datasets, scaffold folds, and 3D physics features
into scratch/openadmet_bundle.tar.gz for our single Colab GPU run.
"""
from __future__ import annotations

import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CUR = ROOT / "data" / "curated"
FEAT = ROOT / "data" / "features"
OUT_TAR = ROOT / "scratch" / "openadmet_bundle.tar.gz"
OUT_TAR.parent.mkdir(parents=True, exist_ok=True)


def main():
    with tarfile.open(OUT_TAR, "w:gz") as tar:
        tar.add(CUR / "master_molecules.parquet", arcname="master_molecules.parquet")
        tar.add(FEAT / "master_physics_3d.parquet", arcname="master_physics_3d.parquet")
        for sub in ("tdc", "openadmet", "folds"):
            for p in sorted((CUR / sub).glob("*")):
                if p.is_file() and "pka" not in p.name:
                    tar.add(p, arcname=f"{sub}/{p.name}")
    print(f"Packed Colab bundle -> {OUT_TAR} ({OUT_TAR.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
