"""Backup path: copy results from an earlier Kaggle version's output (attached as an input) into the repo and push.

Notebook cell, with the earlier version's output added via Add Input -> Your Work -> this notebook:
  !cd /kaggle/working && rm -rf lora-vs-ft && git clone -q https://github.com/KaramDevX/lora-vs-ft.git && python lora-vs-ft/scripts/kaggle_sync.py
"""
import glob
import os
import shutil
import subprocess
from pathlib import Path

from kaggle_secrets import UserSecretsClient

token = UserSecretsClient().get_secret("GITHUB_TOKEN")
repo = Path(__file__).resolve().parents[1]
src = [Path(p).parent for p in glob.glob("/kaggle/input/**/lora-vs-ft/results", recursive=True)]
print("sources:", src)
assert src, "no earlier output attached"
for s in src:
    for d in ("results", "preds", "profiles", "tables", "logs", "splits"):
        if (s / d).exists():
            shutil.copytree(s / d, repo / d, dirs_exist_ok=True)
os.chdir(repo)
url = f"https://x-access-token:{token}@github.com/KaramDevX/lora-vs-ft.git"
run = lambda *a: subprocess.run(list(a), capture_output=True, text=True)
run("git", "add", "-A", "results", "preds", "profiles", "tables", "logs", "splits")
run("git", "-c", "user.name=Karam Hamad", "-c", "user.email=KaramDevX@users.noreply.github.com",
    "commit", "-qm", "Sync results from an earlier Kaggle version's output")
r = run("git", "push", "-q", url, "HEAD:main")
print("push ok" if r.returncode == 0 else "push FAILED: " + r.stderr.replace(token, "***"))
