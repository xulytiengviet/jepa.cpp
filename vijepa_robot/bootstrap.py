"""Fetch pinned dependencies into ignored local directory; never execute their setup."""
import json
import subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parent
def git(*args):
    return subprocess.check_output(["git", *map(str,args)], text=True).strip()
def main():
    for name, sha in json.loads((ROOT/"upstreams.lock.json").read_text()).items():
        d = ROOT/"deps"/name
        if not d.exists():
            d.mkdir(parents=True)
            git("-C",d,"init")
            git("-C",d,"remote","add","origin",f"https://github.com/xulytiengviet/{name}.git")
            git("-C",d,"fetch","--depth=1","origin",sha)
            git("-C",d,"checkout","--detach",sha)
        if git("-C",d,"rev-parse","HEAD") != sha or git("-C",d,"status","--porcelain"):
            raise RuntimeError(f"Dependency not clean/pinned: {name}")
if __name__ == "__main__":
    main()
