
"""Read-only SHA-256 hashing for MA-IDS Agent 4.

NIST SP 800-53 SI-7 supporting component.
Does not modify, block, quarantine, or delete files.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HashResult:
    path: str
    sha256: str | None
    status: str
    file_size: int | None = None


def calculate_sha256(file_path: str) -> HashResult:
    path = Path(file_path)

    if not path.is_file():
        return HashResult(
            path=str(path),
            sha256=None,
            status="not_accessible",
        )

    digest = hashlib.sha256()

    try:
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)

        return HashResult(
            path=str(path),
            sha256=digest.hexdigest(),
            status="success",
            file_size=path.stat().st_size,
        )

    except (OSError, PermissionError):
        return HashResult(
            path=str(path),
            sha256=None,
            status="read_error",
        )
