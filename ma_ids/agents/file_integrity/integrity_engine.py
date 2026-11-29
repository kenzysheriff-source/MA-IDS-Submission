
"""MA-IDS Agent 4: passive, source-neutral file integrity analysis.

Security reference:
    NIST SP 800-53 Rev. 5, SI-7

This module processes collected security evidence.
It does not monitor, modify, restore, or block host files.
"""

from dataclasses import asdict, dataclass
from typing import Literal


OperatingSystem = Literal["windows", "linux"]
FileAction = Literal[
    "created", "modified", "deleted",
    "permissions_changed", "unknown"
]
SignatureStatus = Literal[
    "valid", "invalid", "unsigned",
    "unknown", "not_applicable"
]


@dataclass(frozen=True)
class FileEvent:
    event_id: str
    endpoint_id: str
    operating_system: OperatingSystem
    timestamp: str
    file_path: str
    action: FileAction
    source: str

    # Hashes must originate from actual evidence.
    previous_sha256: str | None = None
    current_sha256: str | None = None

    # Established by a trusted signature verifier.
    signature_status: SignatureStatus = "unknown"

    # Supplied by an external, established policy.
    policy_violation: bool = False
    policy_reference: str | None = None


@dataclass(frozen=True)
class IntegrityFinding:
    dataset_id: str
    event_id: str
    agent: str
    endpoint_id: str
    operating_system: str
    file_path: str
    file_action: str

    integrity_change: bool
    hash_mismatch: bool | None
    invalid_signature: bool
    policy_violation: bool

    alert: bool
    reasons: tuple[str, ...]

    source: str
    framework: str = "NIST SP 800-53 Rev. 5 SI-7"
    mode: str = "passive_ids"

    def to_dict(self):
        return asdict(self)


def _validate_hash(value):
    if value is None:
        return

    if (
        len(value) != 64
        or any(c not in "0123456789abcdefABCDEF" for c in value)
    ):
        raise ValueError(
            "SHA-256 must contain exactly 64 hexadecimal characters"
        )


def analyze_file_event(event: FileEvent) -> IntegrityFinding:
    """Analyze evidence without taking action on the endpoint."""

    if event.operating_system not in ("windows", "linux"):
        raise ValueError("Unsupported operating system")

    if event.action not in (
        "created", "modified", "deleted",
        "permissions_changed", "unknown"
    ):
        raise ValueError("Unsupported file action")

    if event.signature_status not in (
        "valid", "invalid", "unsigned",
        "unknown", "not_applicable"
    ):
        raise ValueError("Unsupported signature status")

    if not event.event_id or not event.endpoint_id:
        raise ValueError("Event and endpoint IDs are required")

    if not event.file_path or not event.source:
        raise ValueError("File path and source are required")

    _validate_hash(event.previous_sha256)
    _validate_hash(event.current_sha256)

    mismatch = None

    if (
        event.previous_sha256 is not None
        and event.current_sha256 is not None
    ):
        mismatch = (
            event.previous_sha256.lower()
            != event.current_sha256.lower()
        )

    integrity_change = event.action != "unknown"

    invalid_signature = event.signature_status == "invalid"

    reasons = []

    if mismatch is True:
        reasons.append("sha256_mismatch")

    if invalid_signature:
        reasons.append("invalid_digital_signature")

    if event.policy_violation:
        reasons.append("reported_policy_violation")

    # A legitimate file change is not automatically an intrusion.
    # An explicit integrity or policy finding triggers an alert.
    alert = bool(
        invalid_signature or event.policy_violation)

    return IntegrityFinding(
        dataset_id=f"endpoint:{event.endpoint_id}",
        event_id=event.event_id,
        agent="file_integrity",
        endpoint_id=event.endpoint_id,
        operating_system=event.operating_system,
        file_path=event.file_path,
        file_action=event.action,
        integrity_change=integrity_change,
        hash_mismatch=mismatch,
        invalid_signature=invalid_signature,
        policy_violation=event.policy_violation,
        alert=alert,
        reasons=tuple(reasons),
        source=event.source,
    )
