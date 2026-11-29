
"""MA-IDS Agent 4: authorized local detection pipeline.

Performs read-only file verification and detection.
Does not block, quarantine, repair, or modify endpoint files.
"""

from dataclasses import dataclass

from ma_ids.agents.file_integrity.detector import (
    Agent4Detection,
    FileIntegrityDetector,
)
from ma_ids.agents.file_integrity.hash_enrichment import (
    enrich_local_file_hash,
)
from ma_ids.agents.file_integrity.integrity_engine import FileEvent
from ma_ids.agents.file_integrity.local_verification import (
    verify_authorized_local_file,
)


@dataclass(frozen=True)
class PipelineResult:
    status: str
    verification_status: str
    hash_status: str
    detection: Agent4Detection | None
    mode: str = "passive_ids"


class Agent4LocalPipeline:
    def __init__(
        self,
        detector: FileIntegrityDetector,
        *,
        local_endpoint_id: str,
        allowed_roots: tuple[str, ...],
    ):
        if not local_endpoint_id:
            raise ValueError("Local endpoint ID is required")
        if not allowed_roots:
            raise ValueError("Authorized roots are required")

        self.detector = detector
        self.local_endpoint_id = local_endpoint_id
        self.allowed_roots = allowed_roots

    def process(self, event: FileEvent) -> PipelineResult:
        # Authorization and OS checks are performed first.
        verification = verify_authorized_local_file(
            event,
            local_endpoint_id=self.local_endpoint_id,
            allowed_roots=self.allowed_roots,
        )

        if verification.status != "verification_completed":
            return PipelineResult(
                status="skipped",
                verification_status=verification.status,
                hash_status="not_attempted",
                detection=None,
            )

        # Only an authorized file event reaches hash collection.
        enrichment = enrich_local_file_hash(
            event,
            local_endpoint_id=self.local_endpoint_id,
        )

        # If no current hash is available, preserve that fact.
        # The detector can still analyze other evidence.
        detection = self.detector.analyze(
            enrichment.event,
            os_verification=verification.verification,
        )

        return PipelineResult(
            status="analyzed",
            verification_status=verification.status,
            hash_status=enrichment.status,
            detection=detection,
        )
