"""Permanent check for tracked credentials and machine-specific active configs.

Check the shipped configuration and ensure a local .env file is untracked.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
ACTIVE_CONFIGS = (
    "config/default.yaml",
    "config/native_inputs.template.json",
    "config/shared_scenario_agent_inputs.template.json",
    "ma_ids/config/native_inference_manifest.json",
)
LOCAL_HOME = re.compile(r"(?<![A-Za-z0-9_])/(?:home|mnt/c/Users)/[A-Za-z0-9_.-]+/")


def test_no_tracked_local_environment_file():
    result = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "--error-unmatch", ".env"],
        text=True, capture_output=True, check=False,
    )
    assert result.returncode != 0, (
        "SECURITY: .env is tracked; remove it from git, rotate keys and "
        "investigate Git history. Do not include secret contents in logs."
    )


def test_active_pipeline_configs_use_portable_paths():
    for rel in ACTIVE_CONFIGS:
        config = ROOT / rel
        assert config.is_file(), f"Missing active config: {rel}"
        raw = config.read_text(encoding="utf-8")
        if config.suffix == ".json":
            json.loads(raw)
        assert not LOCAL_HOME.search(raw), (
            f"{rel} contains a hardcoded personal filesystem path"
        )


def test_gitignore_blocks_new_credentials():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in ignored
    assert ".env.*" in ignored
