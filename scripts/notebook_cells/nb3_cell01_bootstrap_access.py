# Auto-extracted from colab_notebooks/3_validate_exported_adapter_directly.ipynb cell 1.
# Keep notebook execute-only cells thin; edit behavior here.

# Bootstrap notebook via helper
import os
import subprocess
from pathlib import Path


def _configure_colab_git_read_access() -> None:
    token = str(os.environ.get("AADS_GITHUB_RELEASE_READ_TOKEN", "")).strip()
    if not token:
        try:
            from google.colab import userdata

            token = str(userdata.get("AADS_GITHUB_RELEASE_READ_TOKEN") or "").strip()
        except Exception:  # Colab secret access raises provider-specific exceptions.
            token = ""
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    if not token:
        return
    askpass = Path("/tmp/aads_git_read_askpass.sh")
    askpass.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        "*Username*) printf '%s\\n' 'x-access-token' ;;\n"
        "*) printf '%s\\n' \"$AADS_GIT_READ_TOKEN\" ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    askpass.chmod(0o700)
    os.environ["GIT_ASKPASS"] = str(askpass)
    os.environ["GIT_ASKPASS_REQUIRE"] = "force"
    os.environ["AADS_GIT_READ_TOKEN"] = token


_configure_colab_git_read_access()


CLONE_TARGET = Path('/content/bitirmeprojesi')  # Colab GitHub bootstrap contract
REPO_URL = os.environ.get('AADS_REPO_URL', 'https://github.com/EfeErim/aads-open-world-plant-disease.git')

# Git clone if needed
if not CLONE_TARGET.exists():
    clone_url = REPO_URL
    subprocess.run(['git', 'clone', '--depth', '1', clone_url, str(CLONE_TARGET)], check=True)

try:
    from aads.colab.repo_bootstrap import _ensure_repo_root_for_update_check
    repo_root_for_update_check = _ensure_repo_root_for_update_check()
except Exception:
    repo_root_for_update_check = None

# [CHECK] First cell: bootstrap contract
from scripts.notebook_helpers.nb3_smoke_test_helpers import run_access_check_nb3
from aads.colab.notebooks_bootstrap import run_notebook_bootstrap

BOOTSTRAP = run_notebook_bootstrap("Notebook 3: Adapter Smoke Test")
ROOT = BOOTSTRAP["ROOT"]

# Check model access
ACCESS_REPORT = run_access_check_nb3(ROOT, print_fn=print)
