"""
fetch_repo_data.py
------------------
Pulls the needed CSV/JSON files from the paper's GitHub repo.
Run this once before anything else.
"""
import os
import requests

REPO_BASE = "https://raw.githubusercontent.com/yfeng002/gptmedicalcoding/main"

FILES = [
    "DRG30.csv",
    "drg_34_dissection.csv",
    "drg_guidelines.json",
    "drg_samples.csv",
]

def download_file(filename, dest_dir):
    url = f"{REPO_BASE}/{filename}"
    dest = os.path.join(dest_dir, filename)
    if os.path.exists(dest):
        print(f"  already have {filename}, skipping")
        return dest
    print(f"  downloading {filename} ...")
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    with open(dest, "wb") as f:
        f.write(r.content)
    print(f"  saved to {dest}")
    return dest


def fetch_all(dest_dir=None):
    if dest_dir is None:
        dest_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(dest_dir, exist_ok=True)

    print("fetching data from github repo...")
    paths = {}
    for fname in FILES:
        paths[fname] = download_file(fname, dest_dir)
    print("done.\n")
    return paths


if __name__ == "__main__":
    fetch_all()
