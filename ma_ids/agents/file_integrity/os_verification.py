
"""MA-IDS Agent 4: passive OS-native file verification.

NIST SP 800-53 Rev. 5, SI-7 alignment.

Windows: Authenticode digital-signature status.
Ubuntu/Debian: dpkg ownership and package-file verification.

Never modifies monitored files or performs remediation.
"""

import base64
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class VerificationResult:
    mechanism: str
    status: str
    file_path: str
    details: str | None = None
    verified_signature: bool = False
    integrity_discrepancy: bool | None = None
    mode: str = "passive_ids"

    def to_dict(self):
        return asdict(self)


def _is_platform(name: str) -> bool:
    """Test seam: do not monkeypatch the process-global os.name."""
    return os.name == name


def verify_windows_authenticode(path: str) -> VerificationResult:
    """Check a local file using Windows Authenticode."""

    if not _is_platform("nt"):
        return VerificationResult(
            "authenticode", "unsupported_platform", path
        )

    if not Path(path).is_file():
        return VerificationResult(
            "authenticode", "not_accessible", path
        )

    powershell = (
        shutil.which("powershell.exe")
        or shutil.which("powershell")
        or shutil.which("pwsh")
    )

    if not powershell:
        return VerificationResult(
            "authenticode", "tool_unavailable", path
        )

    # Construct a PowerShell single-quoted string safely.
    quoted_path = path.replace("'", "''")

    script = (
        f"$s = Get-AuthenticodeSignature "
        f"-LiteralPath '{quoted_path}'; "
        "$s | Select-Object Status, StatusMessage, "
        "SignerCertificate | ConvertTo-Json -Compress -Depth 3"
    )

    encoded = base64.b64encode(
        script.encode("utf-16le")
    ).decode("ascii")

    try:
        result = subprocess.run(
            [
                powershell,
                "-NoProfile",
                "-NonInteractive",
                "-EncodedCommand",
                encoded,
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

        if result.returncode != 0:
            return VerificationResult(
                "authenticode", "verification_error", path
            )

        data = json.loads(result.stdout)
        raw_status = str(data.get("Status", "UnknownError"))

        statuses = {
            "Valid": "valid",
            "NotSigned": "unsigned",
            "HashMismatch": "invalid",
            "NotTrusted": "untrusted",
            "UnknownError": "verification_error",
        }

        status = statuses.get(
            raw_status, "verification_error"
        )

        return VerificationResult(
            mechanism="authenticode",
            status=status,
            file_path=path,
            verified_signature=(status == "valid"),
            details=raw_status,
        )

    except (
        OSError,
        subprocess.TimeoutExpired,
        ValueError,
        TypeError,
    ):
        return VerificationResult(
            "authenticode", "verification_error", path
        )


def verify_linux_debian_package(path: str) -> VerificationResult:
    """Read-only Debian/Ubuntu package integrity verification.

    Verifies the owning installed package and reports whether
    dpkg identifies a discrepancy affecting the requested file.

    Does not verify a publisher's cryptographic signature.
    """

    if not _is_platform("posix"):
        return VerificationResult(
            "dpkg_file_integrity", "unsupported_platform", path
        )

    if not Path(path).is_file():
        return VerificationResult(
            "dpkg_file_integrity", "not_accessible", path
        )

    if not shutil.which("dpkg-query") or not shutil.which("dpkg"):
        return VerificationResult(
            "dpkg_file_integrity", "tool_unavailable", path
        )

    try:
        owner = subprocess.run(
            ["dpkg-query", "-S", "--", path],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

        if owner.returncode != 0:
            return VerificationResult(
                "dpkg_file_integrity",
                "unmanaged_file",
                path,
                integrity_discrepancy=None,
            )

        # Expected format: package: /path/to/file
        ownership = owner.stdout.strip().splitlines()
        if len(ownership) != 1 or ": " not in ownership[0]:
            return VerificationResult(
                "dpkg_file_integrity",
                "verification_error",
                path,
                details="Ambiguous package ownership",
            )

        package_field, _ = ownership[0].split(": ", 1)
        packages = [p.strip() for p in package_field.split(",")]

        if len(packages) != 1 or not packages[0]:
            return VerificationResult(
                "dpkg_file_integrity",
                "verification_error",
                path,
                details="Multiple or unknown owning packages",
            )

        package = packages[0]

        # Verify the actual owning package, not the file path.
        check = subprocess.run(
            ["dpkg", "--verify", package],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

        if check.returncode != 0 and not check.stdout.strip():
            return VerificationResult(
                "dpkg_file_integrity",
                "verification_error",
                path,
                details="Package verification command failed",
            )

        if check.returncode not in (0, 1):
            return VerificationResult(
                "dpkg_file_integrity",
                "verification_error",
                path,
            )

        resolved = str(Path(path).resolve(strict=False))
        discrepancies = []

        for line in check.stdout.splitlines():
            line = line.strip()
            if not line:
                continue

            # dpkg verification output normally begins with
            # status flags followed by an absolute path.
            parts = line.split()
            affected = next(
                (p for p in parts if p.startswith("/")),
                None,
            )

            if affected is None:
                return VerificationResult(
                    "dpkg_file_integrity",
                    "verification_error",
                    path,
                    details="Unrecognized verification output",
                )

            affected_resolved = str(
                Path(affected).resolve(strict=False)
            )

            if affected == path or affected_resolved == resolved:
                discrepancies.append(line)

        if discrepancies:
            return VerificationResult(
                "dpkg_file_integrity",
                "discrepancy_reported",
                path,
                details="\n".join(discrepancies)[:1000],
                integrity_discrepancy=True,
            )

        if check.returncode == 0 and not check.stdout.strip():
            return VerificationResult(
                "dpkg_file_integrity",
                "no_discrepancy_reported",
                path,
                details=f"Package: {package}",
                integrity_discrepancy=False,
            )

        return VerificationResult(
            "dpkg_file_integrity",
            "no_file_discrepancy_reported",
            path,
            details=f"Other files in package {package} may differ",
            integrity_discrepancy=False,
        )

    except (OSError, subprocess.TimeoutExpired):
        return VerificationResult(
            "dpkg_file_integrity",
            "verification_error",
            path,
        )
