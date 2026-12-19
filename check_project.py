"""Audit final-report inputs and optionally archive explicitly named old notebook drafts.
Run from the original project root. Default is read-only; no file is deleted.
"""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import shutil
import sys

EXPECTED = {'data/processed/milestone2/hitter_22to25.csv': 'a2d42f8bfefa1317d6ed5d5981c2a5cb6f537b182cd62bc4b81d87c4dcf6c2c4',
 'data/processed/milestone2/hitter_26.csv': '2094a034b9c4f0c6afc056bfaccf00b2850425a25e71082f361dc2fab5aa087a',
 'data/processed/milestone2/player_decision_year.csv': '1e4a43cf80c725c32741f172e52351802361af5c451d29aa114a1a246fd8468a',
 'results/aav_bootstrap.csv': '6822d6fa3336ad900576fc4a053433163bae7014c370dcaaae955a4f733a4411',
 'results/aav_cv.csv': 'd0f644b47bf044250916c187d3d069f055d6431dd7c04de100b31f53fdd3ed9c',
 'results/aav_development_audit.csv': 'c9c999607e5f258cce6fec7d0d9a6229aec091a426312318ef893b674a5f15d6',
 'results/aav_development_data.csv': '739b3b9241336ac3ccdfd74137bfffd13bcaa446ad25e51052173fefe430d807',
 'results/aav_prediction_features.csv': 'ad4481c9ea9be1214eacfc6564b67a20aff957cedaf91c82a40ba4d7595742fe',
 'results/aav_test_metrics.csv': '8fa2ee813094b2a1e2fe6974ef8dfb762d5060bdd2689fcbce7d6947d2e92e37',
 'results/aav_test_predictions.csv': 'a73074b7bdb69c38be52e40a509346d6bdb50bd87dcd6c5a2ec499beaf96e213',
 'results/all_pair_predictions.csv': '1e949dd6b248bbf0ec86510e552492fa578ba9f9bfdb92491f9e41ec24133066',
 'results/feasibility_by_budget.csv': 'c9e248f66d98a6d21d4389349ef3dafb469acd26bb21155c3f754f223115f93f',
 'results/max_war_selections.csv': '90c01a64767fe1097b8917258c33f13b07d57728af8ee7026e32783774f6239c',
 'results/position_eligibility.csv': 'b2bae759645c874a4824466d421b2c41f0bd0c1b717eb75fcea330ff86617111',
 'results/prior_war_audit/structural_missingness.csv': '4789cf8d4298db9c6bc41269d2c2a3eabdd54e3ac14ee2c884f69168edeb86be',
 'results/war_actual.csv': 'e71ee5464b8d98e29044578063a1def4d0b70f40bb209af07cfeae50d4bfe3db'}

LINEAGE = [
    "notebooks/milestone2_b_population_fixed.ipynb",
    "notebooks/milestone3_final.ipynb",
    "notebooks/aav_preparation_nontender.py",
    "notebooks/run_final.py",
    "notebooks/decision_final.py",
]
# These exact filenames are earlier draft notebooks. Archive, never delete.
# They are not read by the integrated report or the retained M3 replay scripts.
DRAFT_NAMES = ["milestone3_supplement.ipynb", "milestone3_AAV_nontender.ipynb", "milestone4_optimization.ipynb"]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive-old-notebooks", action="store_true", help="preview archive of named drafts")
    ap.add_argument("--apply", action="store_true", help="actually move the previewed named drafts outside the repository")
    a = ap.parse_args()
    if a.apply and not a.archive_old_notebooks:
        ap.error("--apply requires --archive-old-notebooks")
    root = Path.cwd().resolve()
    if not (root / "data").is_dir() or not (root / "results").is_dir():
        sys.exit("ERROR: open a terminal in the original project root (containing data/ and results/).")
    print("Project:", root)
    bad = []
    for rel, expected in EXPECTED.items():
        f = root / rel
        if not f.is_file():
            print("MISSING", rel); bad.append(rel); continue
        actual = hashlib.sha256(f.read_bytes()).hexdigest()
        if actual != expected:
            print("DIFFERENT", rel); bad.append(rel)
        else:
            print("OK", rel)
    print(f"\nMatched inputs: {len(EXPECTED)-len(bad)}/{len(EXPECTED)}")
    missing_lineage = [p for p in LINEAGE if not (root/p).is_file()]
    for p in missing_lineage:
        print("REVIEW historical evidence:", p)
    missing_core = [p for p in ("final_project.ipynb", "README.md", "requirements.txt", "verify_final.py") if not (root/p).is_file()]
    for p in missing_core:
        print("MISSING final file:",p)
    candidates = []
    for folder in (root, root/"notebooks"):
        if folder.is_symlink(): continue
        for name in DRAFT_NAMES:
            f = folder/name
            if f.is_file() and not f.is_symlink():
                candidates.append(f)
    print("\nDraft notebook archive candidates:")
    for f in candidates: print("ARCHIVE", f.relative_to(root))
    if not candidates: print("None found (other files untouched).")
    if bad:
        print("STOP: resolve missing or different inputs before running or archiving. No files changed.")
        return 1
    if a.archive_old_notebooks and a.apply:
        if missing_lineage or missing_core:
            print("STOP: retain the canonical M2/M3 source and final files first. No files changed.")
            return 1
        if candidates:
            archive = root.parent / (root.name + "_archived_notebooks_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
            archive.mkdir(exist_ok=False)
            for f in candidates:
                target=archive/f.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(f), str(target))
                print("MOVED", f.relative_to(root), "->", target)
            print("Archive retained at:", archive)
        else: print("No old draft notebooks to move.")
    else:
        print("Read-only audit: no files changed.")
    if missing_lineage or missing_core:
        print("Input checks passed; review missing historical or final files above before submission.")
    else:
        print("PASS: all required final-report inputs match; canonical source files present.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
