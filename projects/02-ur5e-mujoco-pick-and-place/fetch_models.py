"""Download only the two robot models we need from MuJoCo Menagerie (~15 MB, needs git).

    python fetch_models.py

The models are not stored in this repo (they have their own licenses and would bloat it);
models/ is listed in .gitignore.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "models", "mujoco_menagerie")
URL = "https://github.com/google-deepmind/mujoco_menagerie"
FOLDERS = ["universal_robots_ur5e", "robotiq_2f85"]


def run(cmd, cwd=None):
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def main():
    if all(os.path.isdir(os.path.join(DEST, f)) for f in FOLDERS):
        print("models already present in", DEST)
        return
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    try:
        if not os.path.isdir(DEST):
            run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", URL, DEST])
        run(["git", "sparse-checkout", "set", *FOLDERS], cwd=DEST)
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"git failed ({exc}). Install git, or download {URL} as a ZIP and copy the folders "
                 f"{FOLDERS} into {DEST}")
    print("done:", ", ".join(FOLDERS))


if __name__ == "__main__":
    main()
