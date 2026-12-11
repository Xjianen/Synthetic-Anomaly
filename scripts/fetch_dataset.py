"""Fetch a few sand3d dataset programs from Hugging Face to use as seeds.

The datasets (CC BY 4.0):
  Sandflow/sand3d-objaverse   everyday objects
  Sandflow/sand3d-cad         mechanical parts
  Sandflow/sand3d-articraft   articulated objects (joints declared)
  Sandflow/sand3d-simready    NVIDIA SimReady
  Sandflow/sand3d-automate    assemblies with mating joints

This script pulls a handful of programs WITHOUT cloning everything,
verifies they execute, and saves them under seeds/.
Usage:
    python scripts/fetch_dataset.py --source articraft --n 3
"""
import argparse
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="articraft",
                    choices=["objaverse", "cad", "articraft", "simready",
                             "automate", "nature"])
    ap.add_argument("--n", type=int, default=3, help="how many programs")
    ap.add_argument("--out", default="seeds", help="output dir")
    ap.add_argument("--run", action="store_true",
                    help="also try executing each fetched program")
    args = ap.parse_args()

    repo = f"Sandflow/sand3d-{args.source}"
    print(f"fetching {args.n} programs from HF dataset {repo} ...")
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("pip install huggingface_hub first")
        return 1

    os.makedirs(args.out, exist_ok=True)
    # datasets are program collections; use the hub's file listing
    from huggingface_hub import HfApi
    api = HfApi()
    files = api.list_repo_files(repo_id=repo, repo_type="dataset")
    py_files = [f for f in files if f.endswith(".py")]
    print(f"found {len(py_files)} programs in the repo")
    if not py_files:
        print("unexpected layout -- list a few files to inspect:")
        for f in files[:20]:
            print("   ", f)
        return 1

    picked = py_files[: args.n]
    ok = 0
    for f in picked:
        local = api.hf_hub_download(repo_id=repo, filename=f, repo_type="dataset")
        base = os.path.basename(f)
        dst = os.path.join(args.out, base)
        with open(local, encoding="utf-8") as fh:
            src = fh.read()
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write(src)
        print(f"  saved {dst} ({len(src)} bytes)")
        ok += 1

    print(f"\n{ok}/{len(picked)} programs saved under {args.out}/")
    if args.run:
        for f in picked:
            base = os.path.basename(f)
            print(f"--- executing {base} ---")
            r = os.system(f'{sys.executable} "{os.path.join(args.out, base)}"')
            if r != 0:
                print(f"!!! {base} failed to run (may need dataset-side assets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
