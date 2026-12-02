#!/usr/bin/env python3
"""True 3D Structure-Based Active-Site Docking Engine (AutoDock Vina v1.2.7 --batch + Meeko)
against experimental human cryo-EM and X-ray crystal structures:
  - hERG K+ channel central cavity: PDB 7CN1 (3.7 A cryo-EM, Tyr652 / Phe656 tetramer)
  - Human CYP3A4 + Heme:            PDB 4D6Z (1.93 A X-ray, HEM Fe + Phe304/Arg212/Ser119)
  - Human CYP2D6 + Heme:            PDB 4WNU (2.26 A X-ray, HEM Fe + Asp301/Glu216/Phe120)
  - Human CYP2C9 + Heme:            PDB 1R9O (2.00 A X-ray, HEM Fe + Arg108/Phe114/Phe476)
  - Human CYP1A2 + Heme:            PDB 2HI4 (1.95 A X-ray, HEM Fe + Phe226/Phe125/Thr124)
  - Human PXR LBD:                  PDB 1M13 (2.15 A X-ray, His407/Ser247/Gln285/Trp299)

Uses Vina v1.2.7 `--batch` mode so 3D receptor affinity grid maps are computed ONCE per
batch of 32 ligands (~10-15x speedup over per-ligand grid recomputation), strictly capped
at <= 4 local CPU workers.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
CUR = ROOT / "data" / "curated"
STRUCT = ROOT / "data" / "structures"
FEAT = ROOT / "data" / "features"
SCRATCH_DOCK = ROOT / "scratch" / "docking"
VINA_BIN = str(ROOT / "bin" / "vina")

AROM_RES_ATOMS = {
    "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TRP": {"CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "HIS": {"CG", "ND1", "CD2", "CE1", "NE2"},
}


def prepare_receptors() -> Dict[str, Dict]:
    SCRATCH_DOCK.mkdir(parents=True, exist_ok=True)
    specs = {
        "herg_7cn1": {"pdb": "7CN1", "chains": {"A", "B", "C", "D"}, "keep_hem": False, "box": 20.0},
        "cyp3a4_4d6z": {"pdb": "4D6Z", "chains": {"A"}, "keep_hem": True, "box": 20.0},
        "cyp2d6_4wnu": {"pdb": "4WNU", "chains": {"A"}, "keep_hem": True, "box": 19.0},
        "cyp2c9_1r9o": {"pdb": "1R9O", "chains": {"A"}, "keep_hem": True, "box": 19.0},
        "cyp1a2_2hi4": {"pdb": "2HI4", "chains": {"A"}, "keep_hem": True, "box": 18.0},
        "pxr_1m13": {"pdb": "1M13", "chains": {"A"}, "keep_hem": False, "box": 20.0},
    }
    prepared = {}
    for name, cfg in specs.items():
        pdb_p = STRUCT / f"{cfg['pdb']}.pdb"
        lines = pdb_p.read_text().splitlines()
        anchors: Dict[str, List[List[float]]] = {
            "fe": [], "anchor_primary": [], "anchor_arom": [], "ligand_ref": []
        }
        for ln in lines:
            if len(ln) < 54:
                continue
            rec = ln[:6]
            if rec not in ("ATOM  ", "HETATM"):
                continue
            ch = ln[21]
            if ch not in cfg["chains"] or ln[16] not in (" ", "A"):
                continue
            rn = ln[17:20].strip()
            an = ln[12:16].strip()
            try:
                rnum = int(ln[22:26])
                xyz = [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
            except ValueError:
                continue
            if rec == "HETATM":
                if rn == "HEM" and an == "FE":
                    anchors["fe"].append(xyz)
                if rn in ("PK9", "IMD", "QDN", "FLP", "BHF", "HYF"):
                    anchors["ligand_ref"].append(xyz)
            else:
                if name == "herg_7cn1":
                    if rn == "TYR" and rnum == 652 and an in AROM_RES_ATOMS["TYR"]:
                        anchors["anchor_primary"].append(xyz)
                    if rn == "PHE" and rnum == 656 and an in AROM_RES_ATOMS["PHE"]:
                        anchors["anchor_arom"].append(xyz)
                elif name == "cyp3a4_4d6z":
                    if ((rn == "ARG" and rnum == 212) or (rn == "SER" and rnum == 119)) and an not in ("N", "CA", "C", "O"):
                        anchors["anchor_primary"].append(xyz)
                    if rn == "PHE" and rnum in (304, 213, 215) and an in AROM_RES_ATOMS["PHE"]:
                        anchors["anchor_arom"].append(xyz)
                elif name == "cyp2d6_4wnu":
                    if (rn == "ASP" and rnum == 301 and an in ("OD1", "OD2", "CG")) or (
                        rn == "GLU" and rnum == 216 and an in ("OE1", "OE2", "CD")
                    ):
                        anchors["anchor_primary"].append(xyz)
                    if rn == "PHE" and rnum in (120, 483) and an in AROM_RES_ATOMS["PHE"]:
                        anchors["anchor_arom"].append(xyz)
                elif name == "cyp2c9_1r9o":
                    if rn == "ARG" and rnum == 108 and an in ("NH1", "NH2", "NE", "CZ"):
                        anchors["anchor_primary"].append(xyz)
                    if rn == "PHE" and rnum in (114, 476) and an in AROM_RES_ATOMS["PHE"]:
                        anchors["anchor_arom"].append(xyz)
                elif name == "cyp1a2_2hi4":
                    if rn == "THR" and rnum == 124 and an in ("OG1", "CB"):
                        anchors["anchor_primary"].append(xyz)
                    if rn == "PHE" and rnum in (125, 226) and an in AROM_RES_ATOMS["PHE"]:
                        anchors["anchor_arom"].append(xyz)
                elif name == "pxr_1m13":
                    if ((rn == "HIS" and rnum == 407) or (rn == "GLN" and rnum == 285) or (rn == "SER" and rnum == 247)) and an not in ("N", "CA", "C", "O"):
                        anchors["anchor_primary"].append(xyz)
                    if rn in ("TRP", "PHE") and rnum in (299, 288, 251) and an in AROM_RES_ATOMS.get(rn, set()):
                        anchors["anchor_arom"].append(xyz)

        if anchors["ligand_ref"]:
            center = np.mean(anchors["ligand_ref"], axis=0)
        elif anchors["anchor_primary"] and anchors["anchor_arom"]:
            center = np.mean(anchors["anchor_primary"] + anchors["anchor_arom"], axis=0)
        else:
            center = np.mean(anchors["fe"], axis=0)

        rec_pdbqt = SCRATCH_DOCK / f"{name}.pdbqt"
        cx, cy, cz = center
        pad = 20.0
        rec_lines = []
        for ln in lines:
            if len(ln) < 54:
                continue
            is_atom = ln.startswith("ATOM  ")
            is_hem = cfg["keep_hem"] and ln.startswith("HETATM") and ln[17:20].strip() == "HEM"
            if not (is_atom or is_hem):
                continue
            if ln[21] not in cfg["chains"] or ln[16] not in (" ", "A"):
                continue
            try:
                x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
            except ValueError:
                continue
            if abs(x - cx) > pad or abs(y - cy) > pad or abs(z - cz) > pad:
                continue
            an = ln[12:16].strip()
            rn = ln[17:20].strip()
            el = (ln[76:78].strip() or an[0]).upper()
            if el == "H":
                continue
            if el == "FE":
                at = "Fe"
            elif el == "C":
                at = "A" if (rn in AROM_RES_ATOMS and an in AROM_RES_ATOMS[rn]) else "C"
            elif el == "O":
                at = "OA"
            elif el == "N":
                at = "NA" if (rn == "HEM" or (rn == "HIS" and an in ("ND1", "NE2"))) else "N"
            elif el == "S":
                at = "SA"
            else:
                at = el[:2]
            rec_lines.append(f"{ln[:54]}  1.00  0.00    +0.000 {at:<2s}")
        rec_pdbqt.write_text("\n".join(rec_lines) + "\n")

        prepared[name] = {
            "rec_pdbqt": str(rec_pdbqt),
            "center": [float(c) for c in center],
            "box": float(cfg["box"]),
            "fe": np.array(anchors["fe"], dtype=np.float64) if anchors["fe"] else np.empty((0, 3)),
            "anchor_primary": np.array(anchors["anchor_primary"], dtype=np.float64) if anchors["anchor_primary"] else np.empty((0, 3)),
            "anchor_arom": np.array(anchors["anchor_arom"], dtype=np.float64) if anchors["anchor_arom"] else np.empty((0, 3)),
        }
        print(f"[PREP-REC] {name:12s} | atoms={len(rec_lines):4d} | center={[round(float(c),2) for c in center]} | Fe={len(anchors['fe'])} | prim={len(anchors['anchor_primary'])} | arom={len(anchors['anchor_arom'])}", flush=True)
    return prepared


def empty_record(smi: str, prefix: str) -> Dict[str, float]:
    return {
        "can_smiles": smi,
        f"{prefix}_ok": 0.0,
        f"{prefix}_aff_best": np.nan,
        f"{prefix}_aff_mean3": np.nan,
        f"{prefix}_aff_spread": np.nan,
        f"{prefix}_le": np.nan,
        f"{prefix}_fe_min_dist": np.nan,
        f"{prefix}_fe_N_min_dist": np.nan,
        f"{prefix}_fe_C_min_dist": np.nan,
        f"{prefix}_fe_type2_flag": np.nan,
        f"{prefix}_prim_min_dist": np.nan,
        f"{prefix}_prim_contacts_4A": np.nan,
        f"{prefix}_arom_min_dist": np.nan,
        f"{prefix}_arom_contacts_4p5A": np.nan,
        f"{prefix}_polar_prim_min_dist": np.nan,
    }


def parse_pose_to_record(smi: str, n_heavy: int, pdbqt_text: str, prefix: str, rcfg: Dict) -> Dict[str, float]:
    out = empty_record(smi, prefix)
    affs, atoms = [], []
    in_m1, seen_m1 = False, False
    for ln in pdbqt_text.splitlines():
        if ln.startswith("REMARK VINA RESULT:"):
            try:
                affs.append(float(ln.split()[3]))
            except Exception:
                pass
        elif ln.startswith("MODEL 1"):
            in_m1 = True
        elif ln.startswith("ENDMDL"):
            if in_m1:
                seen_m1 = True
            in_m1 = False
        elif (in_m1 or not seen_m1) and (ln.startswith("ATOM  ") or ln.startswith("HETATM")):
            parts = ln.split()
            atype = parts[-1] if parts else "C"
            if atype in ("H", "HD"):
                continue
            try:
                xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
                atoms.append((atype, xyz))
            except Exception:
                pass
    if not affs or not atoms:
        return out

    out[f"{prefix}_ok"] = 1.0
    out[f"{prefix}_aff_best"] = float(affs[0])
    out[f"{prefix}_aff_mean3"] = float(np.mean(affs[:3]))
    out[f"{prefix}_aff_spread"] = float(affs[-1] - affs[0]) if len(affs) > 1 else 0.0
    out[f"{prefix}_le"] = float(-affs[0] / max(1, n_heavy))

    coords = np.array([a[1] for a in atoms], dtype=np.float64)
    n_coords = np.array([a[1] for a in atoms if a[0] in ("N", "NA")], dtype=np.float64)
    c_coords = np.array([a[1] for a in atoms if a[0] in ("C", "A")], dtype=np.float64)
    pol_coords = np.array([a[1] for a in atoms if a[0] in ("N", "NA", "O", "OA")], dtype=np.float64)

    fe = rcfg["fe"]
    if len(fe) > 0:
        d_all = np.linalg.norm(coords[:, None, :] - fe[None, :, :], axis=-1)
        out[f"{prefix}_fe_min_dist"] = float(d_all.min())
        if len(n_coords) > 0:
            d_n = float(np.linalg.norm(n_coords[:, None, :] - fe[None, :, :], axis=-1).min())
            out[f"{prefix}_fe_N_min_dist"] = d_n
            out[f"{prefix}_fe_type2_flag"] = float(d_n <= 4.0)
        else:
            out[f"{prefix}_fe_N_min_dist"] = 15.0
            out[f"{prefix}_fe_type2_flag"] = 0.0
        if len(c_coords) > 0:
            out[f"{prefix}_fe_C_min_dist"] = float(np.linalg.norm(c_coords[:, None, :] - fe[None, :, :], axis=-1).min())
    else:
        out[f"{prefix}_fe_min_dist"] = 0.0
        out[f"{prefix}_fe_N_min_dist"] = 0.0
        out[f"{prefix}_fe_C_min_dist"] = 0.0
        out[f"{prefix}_fe_type2_flag"] = 0.0

    prim = rcfg["anchor_primary"]
    if len(prim) > 0:
        dp = np.linalg.norm(coords[:, None, :] - prim[None, :, :], axis=-1)
        out[f"{prefix}_prim_min_dist"] = float(dp.min())
        out[f"{prefix}_prim_contacts_4A"] = float(np.sum(dp <= 4.0))
        if len(pol_coords) > 0:
            out[f"{prefix}_polar_prim_min_dist"] = float(np.linalg.norm(pol_coords[:, None, :] - prim[None, :, :], axis=-1).min())
        else:
            out[f"{prefix}_polar_prim_min_dist"] = 15.0

    arom = rcfg["anchor_arom"]
    if len(arom) > 0:
        da = np.linalg.norm(coords[:, None, :] - arom[None, :, :], axis=-1)
        out[f"{prefix}_arom_min_dist"] = float(da.min())
        out[f"{prefix}_arom_contacts_4p5A"] = float(np.sum(da <= 4.5))
    return out


def dock_batch_chunk(args: Tuple[List[str], str, Dict]) -> List[Dict[str, float]]:
    """Dock a batch of ~24 ligands in a SINGLE AutoDock Vina `--batch` call
    so receptor grid maps are computed ONCE instead of 24 times!
    """
    smis, target_name, rcfg = args
    prefix = f"dock_{target_name}"
    results = {s: empty_record(s, prefix) for s in smis}

    with tempfile.TemporaryDirectory() as td:
        out_dir = os.path.join(td, "out")
        os.makedirs(out_dir, exist_ok=True)
        lig_files = []
        meta = {}

        for idx, smi in enumerate(smis):
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumHeavyAtoms() > 60 or mol.GetNumHeavyAtoms() < 3:
                continue
            try:
                m3 = Chem.AddHs(mol)
                p = AllChem.ETKDGv3()
                p.randomSeed = 42
                p.maxIterations = 30
                if AllChem.EmbedMolecule(m3, p) < 0:
                    p.useRandomCoords = True
                    if AllChem.EmbedMolecule(m3, p) < 0:
                        continue
                prep = MoleculePreparation()
                ms = prep.prepare(m3)
                lig_pdbqt, ok, _ = PDBQTWriterLegacy.write_string(ms[0])
                if not ok:
                    continue
                # Skip unsupported elements in Vina (e.g., B, Si, Se, Pt, As)
                if any(t in lig_pdbqt for t in (" B\n", " Si\n", " Se\n", " As\n", " Pt\n", " Hg\n")):
                    continue
                fname = f"lig_{idx:03d}.pdbqt"
                fpath = os.path.join(td, fname)
                with open(fpath, "w") as f:
                    f.write(lig_pdbqt)
                lig_files.append(fpath)
                meta[f"lig_{idx:03d}"] = (smi, mol.GetNumHeavyAtoms())
            except Exception:
                continue

        if not lig_files:
            return [results[s] for s in smis]

        cx, cy, cz = rcfg["center"]
        bsz = str(rcfg["box"])
        cmd = [
            VINA_BIN,
            "--receptor", rcfg["rec_pdbqt"],
            "--batch", *lig_files,
            "--dir", out_dir,
            "--center_x", f"{cx:.3f}", "--center_y", f"{cy:.3f}", "--center_z", f"{cz:.3f}",
            "--size_x", bsz, "--size_y", bsz, "--size_z", bsz,
            "--exhaustiveness", "3", "--max_evals", "80000", "--num_modes", "5",
            "--cpu", "1", "--seed", "42", "--verbosity", "0",
        ]
        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        except Exception:
            pass

        for stem, (smi, nh) in meta.items():
            # Vina writes `<stem>_out.pdbqt` in `--dir`
            cand = os.path.join(out_dir, f"{stem}_out.pdbqt")
            if not os.path.exists(cand):
                cand = os.path.join(out_dir, f"{stem}.pdbqt")
            if os.path.exists(cand):
                results[smi] = parse_pose_to_record(smi, nh, Path(cand).read_text(), prefix, rcfg)

    return [results[s] for s in smis]


def run_receptor_batch(target_name: str, smiles: List[str], rcfg: Dict, chunk_size: int = 24) -> pd.DataFrame:
    out_p = FEAT / f"vina_{target_name}.parquet"
    existing = {}
    if out_p.exists():
        old = pd.read_parquet(out_p)
        for r in old.to_dict("records"):
            existing[r["can_smiles"]] = r
    todo = [s for s in sorted(set(smiles)) if s not in existing]
    print(f"[VINA:{target_name}] total={len(set(smiles))} | cached={len(existing)} | todo={len(todo)} (4 workers, batch={chunk_size})", flush=True)
    t0 = time.time()
    if todo:
        chunks = [(todo[i : i + chunk_size], target_name, rcfg) for i in range(0, len(todo), chunk_size)]
        done_cnt = 0
        with ProcessPoolExecutor(max_workers=4) as ex:
            for recs in ex.map(dock_batch_chunk, chunks):
                for rec in recs:
                    existing[rec["can_smiles"]] = rec
                done_cnt += len(recs)
                dt = time.time() - t0
                df_tmp = pd.DataFrame(list(existing.values()))
                df_tmp.to_parquet(out_p, index=False)
                ok_col = f"dock_{target_name}_ok"
                if done_cnt % 96 < chunk_size or done_cnt == len(todo):
                    print(
                        f"  [VINA:{target_name}] {done_cnt}/{len(todo)} ({100*done_cnt/len(todo):.1f}%) | "
                        f"{done_cnt/max(dt,1e-6):.2f} mol/s | ok={df_tmp[ok_col].mean():.2%} | {dt:.0f}s",
                        flush=True,
                    )
    df = pd.DataFrame(list(existing.values()))
    df.to_parquet(out_p, index=False)
    return df


def load_smis(paths: List[str]) -> List[str]:
    s = set()
    for p in paths:
        df = pd.read_parquet(CUR / p)
        s.update(df["can_smiles"].dropna().tolist())
    return sorted(s)


def main():
    os.environ["OMP_NUM_THREADS"] = "1"
    FEAT.mkdir(parents=True, exist_ok=True)
    receptors = prepare_receptors()

    # 1. hERG 7CN1 cryo-EM: 100% of TDC::hERG train + test (637 mols)
    run_receptor_batch("herg_7cn1", load_smis(["tdc/hERG_train.parquet", "tdc/hERG_test.parquet"]), receptors["herg_7cn1"])
    # 2. CYP2D6 4WNU: 100% of TDC::CYP2D6_Substrate + OpenADMET CYP blind test
    run_receptor_batch(
        "cyp2d6_4wnu",
        load_smis(["tdc/CYP2D6_Substrate_CarbonMangels_train.parquet", "tdc/CYP2D6_Substrate_CarbonMangels_test.parquet", "openadmet/cyp_inhibition_test.parquet"]),
        receptors["cyp2d6_4wnu"],
    )
    # 3. CYP2C9 1R9O: 100% of TDC::CYP2C9_Substrate + OpenADMET CYP blind test
    run_receptor_batch(
        "cyp2c9_1r9o",
        load_smis(["tdc/CYP2C9_Substrate_CarbonMangels_train.parquet", "tdc/CYP2C9_Substrate_CarbonMangels_test.parquet", "openadmet/cyp_inhibition_test.parquet"]),
        receptors["cyp2c9_1r9o"],
    )
    # 4. CYP3A4 4D6Z: 100% of TDC::CYP3A4_Substrate + Clearance_Microsome_AZ + Clearance_Hepatocyte_AZ + OpenADMET CYP test
    run_receptor_batch(
        "cyp3a4_4d6z",
        load_smis([
            "tdc/CYP3A4_Substrate_CarbonMangels_train.parquet", "tdc/CYP3A4_Substrate_CarbonMangels_test.parquet",
            "tdc/Clearance_Microsome_AZ_train.parquet", "tdc/Clearance_Microsome_AZ_test.parquet",
            "tdc/Clearance_Hepatocyte_AZ_train.parquet", "tdc/Clearance_Hepatocyte_AZ_test.parquet",
            "openadmet/cyp_inhibition_test.parquet",
        ]),
        receptors["cyp3a4_4d6z"],
    )
    # 5. CYP1A2 2HI4: OpenADMET CYP Inhibition blind test (750 mols)
    run_receptor_batch("cyp1a2_2hi4", load_smis(["openadmet/cyp_inhibition_test.parquet"]), receptors["cyp1a2_2hi4"])
    # 6. PXR 1M13: OpenADMET PXR blind test (513 mols)
    run_receptor_batch("pxr_1m13", load_smis(["openadmet/pxr_induction_test.parquet"]), receptors["pxr_1m13"])


if __name__ == "__main__":
    main()
