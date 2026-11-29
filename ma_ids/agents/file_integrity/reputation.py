
"""MA-IDS Agent 4: local-first hash reputation.

NIST SP 800-53 Rev. 5 SI-7 supporting component.
PASSIVE IDS ONLY: no file modification or blocking.
"""

from dataclasses import dataclass, asdict
from typing import Callable

from ma_ids.agents.file_integrity.signatures import (
    HashReferenceChecker,
    validate_sha256,
)


@dataclass(frozen=True)
class ReputationFinding:
    sha256: str | None
    status: str
    source: str
    alert: bool
    malicious_count: int | None = None
    suspicious_count: int | None = None
    reference_sources: tuple[str, ...] = ()
    reason: str | None = None
    mode: str = "passive_ids"

    def to_dict(self):
        return asdict(self)


class ReputationEngine:
    """Resolve reputation locally first, then via a VT client.

    vt_lookup is a callable taking SHA-256 and returning:
      {"status": "found", "malicious": int, "suspicious": int}
      {"status": "not_found"}
      {"status": "rate_limited"}
      {"status": "unavailable"}

    Only successful, non-malicious-report failures are cached
    as ordinary results, never as a 'safe' verdict.
    """

    def __init__(
        self,
        local_checker: HashReferenceChecker,
        vt_lookup: Callable | None = None,
        cache: dict | None = None,
    ):
        self.local_checker = local_checker
        self.vt_lookup = vt_lookup
        self.cache = cache if cache is not None else {}

    def check(self, sha256: str | None) -> ReputationFinding:
        if sha256 is None:
            return ReputationFinding(
                None, "missing_hash", "none", False,
                reason="No SHA-256 provided",
            )

        digest = validate_sha256(sha256)
        local = self.local_checker.check(digest)

        # Authoritative local watchlist hit: no API request.
        if local.status == "known_malicious":
            return ReputationFinding(
                digest, "known_malicious", "local_watchlist", True,
                reference_sources=local.matched_sources,
                reason="Known-malicious hash reference matched",
            )

        # A known-software entry is not automatically benign.
        reference_sources = local.matched_sources

        if digest in self.cache:
            report = self.cache[digest]
            report_source = "virustotal_cache"
        elif self.vt_lookup is not None:
            try:
                report = self.vt_lookup(digest)
            except Exception:
                report = {"status": "unavailable"}
            report_source = "virustotal"

            if not isinstance(report, dict):
                report = {"status": "unavailable"}

            # Cache only successful reports. API errors are transient.
            if report.get("status") == "found":
                self.cache[digest] = report.copy()
        else:
            return ReputationFinding(
                digest, "not_checked", "local_only", False,
                reference_sources=reference_sources,
                reason="No VirusTotal client configured",
            )

        status = report.get("status")

        if status == "found":
            try:
                malicious = int(report["malicious"])
                suspicious = int(report["suspicious"])
                if malicious < 0 or suspicious < 0:
                    raise ValueError("Negative detection count")
            except (KeyError, TypeError, ValueError):
                return ReputationFinding(
                    digest, "unavailable", report_source, False,
                    reference_sources=reference_sources,
                    reason="Invalid reputation response",
                )

            # Detection by one or more antivirus engines is
            # evidence of suspicion, not proof of maliciousness.
            alert = malicious > 0 or suspicious > 0

            return ReputationFinding(
                digest,
                "detections_reported" if alert else "no_detections",
                report_source,
                alert,
                malicious_count=malicious,
                suspicious_count=suspicious,
                reference_sources=reference_sources,
                reason=(
                    "External detection engines reported findings"
                    if alert else
                    "No detections in available external report"
                ),
            )

        if status in {"rate_limited", "not_found", "unavailable"}:
            return ReputationFinding(
                digest, status, report_source, False,
                reference_sources=reference_sources,
                reason=f"VirusTotal lookup: {status}",
            )

        return ReputationFinding(
            digest, "unavailable", report_source, False,
            reference_sources=reference_sources,
            reason="Unknown reputation response",
        )
