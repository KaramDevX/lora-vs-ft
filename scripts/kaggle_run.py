"""Kaggle entry point for one phase. Reads the GITHUB_TOKEN Kaggle secret (if attached) so results can be
pushed back to the repo, then runs scripts/kaggle_phase.sh. The token is never printed.

Notebook cell (one line):
  !cd /kaggle/working && rm -rf lora-vs-ft && git clone -q https://github.com/KaramDevX/lora-vs-ft.git && python lora-vs-ft/scripts/kaggle_run.py tune
"""
import os
import subprocess
import sys
from pathlib import Path

env = dict(os.environ)
try:
    from kaggle_secrets import UserSecretsClient
    env["GITHUB_TOKEN"] = UserSecretsClient().get_secret("GITHUB_TOKEN")
    print("GITHUB_TOKEN secret loaded: results will be pushed to GitHub")
except Exception as e:
    print(f"WARNING: no GITHUB_TOKEN secret ({type(e).__name__}); results stay in this version's output only")

script = Path(__file__).resolve().parent / "kaggle_phase.sh"
sys.exit(subprocess.run(["bash", str(script), *sys.argv[1:]], env=env).returncode)
