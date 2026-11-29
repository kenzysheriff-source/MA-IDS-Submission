
"""Read-only local hash enrichment for MA-IDS Agent 4.

Only hash files on the explicitly identified local endpoint.
Does not alter endpoint files or perform preventive actions.
"""

from dataclasses import dataclass
from dataclasses import replace

from ma_ids.agents.file_integrity.hash_verifier import (
    calculate_sha256,
)
from ma_ids.agents.file_integrity.integrity_engine import FileEvent


@dataclass(frozen=True)
class EnrichmentResult:
    event: FileEvent
    status: str


def enrich_local_file_hash(
    event: FileEvent,
    *,
    local_endpoint_id: str,
) -> EnrichmentResult:
    """Attach observed SHA-256 to an eligible local file event."""

    if not local_endpoint_id:
        raise ValueError("Local endpoint identity is required")

    if event.endpoint_id != local_endpoint_id:
        return EnrichmentResult(
            event=event,
            status="remote_endpoint_not_hashed",
        )

    if event.action == "deleted":
        return EnrichmentResult(
            event=event,
            status="deleted_file_not_hashed",
        )

    if event.action not in ("created", "modified"):
        return EnrichmentResult(
            event=event,
            status="unsupported_action",
        )

    if event.current_sha256 is not None:
        return EnrichmentResult(
            event=event,
            status="hash_already_present",
        )

    result = calculate_sha256(event.file_path)

    if result.status != "success":
        return EnrichmentResult(
            event=event,
            status=result.status,
        )

    return EnrichmentResult(
        event=replace(
            event,
            current_sha256=result.sha256,
        ),
        status="hash_collected",
    )
