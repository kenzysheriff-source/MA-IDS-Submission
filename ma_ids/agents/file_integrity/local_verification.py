
"""Authorized local OS verification for MA-IDS Agent 4.

Passive inspection only. Never modifies monitored files.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from ma_ids.agents.file_integrity.integrity_engine import FileEvent
from ma_ids.agents.file_integrity.os_verification import (
    VerificationResult,
    verify_linux_debian_package,
    verify_windows_authenticode,
)


@dataclass(frozen=True)
class LocalVerificationOutcome:
    status: str
    verification: VerificationResult | None


def verify_authorized_local_file(
    event: FileEvent,
    *,
    local_endpoint_id: str,
    allowed_roots: tuple[str, ...],
) -> LocalVerificationOutcome:
    """Verify only eligible files on the configured local endpoint."""

    if not local_endpoint_id:
        raise ValueError("Local endpoint ID is required")

    if not allowed_roots:
        raise ValueError("At least one authorized root is required")

    if event.endpoint_id != local_endpoint_id:
        return LocalVerificationOutcome(
            "remote_endpoint_rejected", None
        )

    actual_os = "windows" if os.name == "nt" else (
        "linux" if os.name == "posix" else "unsupported"
    )

    if event.operating_system != actual_os:
        return LocalVerificationOutcome(
            "operating_system_mismatch", None
        )

    if event.action == "deleted":
        return LocalVerificationOutcome(
            "deleted_file_not_verified", None
        )

    if event.action not in ("created", "modified"):
        return LocalVerificationOutcome(
            "unsupported_action", None
        )


    try:
        submitted = Path(event.file_path)

        # Require an absolute path from the local endpoint.
        if not submitted.is_absolute():
            return LocalVerificationOutcome(
                "relative_path_rejected", None
            )

        path = submitted.resolve(strict=True)

        if not path.is_file():
            return LocalVerificationOutcome(
                "not_regular_file", None
            )

        permitted = False

        for root_text in allowed_roots:
            configured_root = Path(root_text)

            if not configured_root.is_absolute():
                continue

            root = configured_root.resolve(strict=True)

            if not root.is_dir():
                continue

            if not path.is_relative_to(root):
                continue

            # Reject symlinks within the monitored path,
            # including a symlink to another permitted file.
            current = submitted
            symlink_found = False

            while True:
                if current.is_symlink():
                    symlink_found = True
                    break

                if current == current.parent:
                    break

                current = current.parent

            if symlink_found:
                return LocalVerificationOutcome(
                    "symlink_rejected", None
                )

            permitted = True
            break

        if not permitted:
            return LocalVerificationOutcome(
                "path_not_authorized", None
            )

    except (OSError, RuntimeError, ValueError):
        return LocalVerificationOutcome(
            "path_unavailable", None
        )

    if actual_os == "windows":
        verification = verify_windows_authenticode(
            str(path)
        )
    else:
        # Keep the original path for dpkg package ownership.
        # The resolved path was checked against allowed_roots.
        verification = verify_linux_debian_package(
            event.file_path
        )

    return LocalVerificationOutcome(
        status="verification_completed",
        verification=verification,
    )
