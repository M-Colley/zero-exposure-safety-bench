"""Run provenance and the resumable per-sample result log."""

from __future__ import annotations

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

from zesb.schemas import CascadeResult, SafeError, VerdictStatus

RECORDED_PACKAGES = ("numpy", "opencv-python-headless", "pdqhash", "Pillow", "scikit-learn")


def file_sha256(path: Path) -> str:
    """Hex SHA-256 digest of a configuration, manifest, or index file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_run_info(inputs: dict[str, Path | None], settings: dict[str, Any]) -> dict[str, Any]:
    """Describe a run by software versions, input digests, and settings. Paths are left out."""
    return {
        "zesb_version": version("zero-exposure-safety-bench"),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in RECORDED_PACKAGES},
        "input_sha256": {name: file_sha256(path) for name, path in inputs.items() if path},
        "settings": settings,
    }


class ResultLog:
    """Append-only JSONL log of cascade results, so an interrupted run can continue.

    The first line identifies the run. Results hold sample identifiers and digests, no paths.
    """

    def __init__(self, path: Path, run_info: dict[str, Any], resume: bool) -> None:
        self.path = path
        self.done: dict[str, CascadeResult] = {}
        path.parent.mkdir(parents=True, exist_ok=True)
        if resume and path.exists():
            header, *rows = path.read_text(encoding="utf-8").splitlines() or [""]
            if header != json.dumps(run_info):
                raise SafeError("Cannot resume: inputs, settings or versions differ from the log")
            for row in rows:
                try:
                    result = CascadeResult.model_validate_json(row)
                except ValueError:
                    continue  # line cut off by the interruption
                if result.verdict != VerdictStatus.ERROR:
                    self.done[result.sample_id] = result
        with path.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(run_info) + "\n")
            handle.writelines(r.model_dump_json() + "\n" for r in self.done.values())
        self._handle = path.open("a", encoding="utf-8")

    def append(self, result: CascadeResult) -> None:
        """Write one result and flush it to disk."""
        self._handle.write(result.model_dump_json() + "\n")
        self._handle.flush()

    def close(self) -> None:
        """Close the log file."""
        self._handle.close()
