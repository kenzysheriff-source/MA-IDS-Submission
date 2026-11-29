
"""MA-IDS Agent 4: passive file-integrity detection coordinator.

Security reference: NIST SP 800-53 Rev. 5, SI-7.
No blocking, quarantine, deletion, restoration, or remediation.
"""

from dataclasses import asdict, dataclass
from typing import Any

from ma_ids.agents.file_integrity.integrity_engine import (
    FileEvent,
    analyze_file_event,
)
from ma_ids.agents.file_integrity.reputation import (
    ReputationEngine,
)
from ma_ids.agents.file_integrity.os_verification import (
    VerificationResult,
)

from ma_ids.integration.evidence import AgentEvidence

@dataclass(frozen=True)
class Agent4Detection:
    dataset_id: str
    event_id: str
    agent: str
    endpoint_id: str
    operating_system: str
    timestamp: str
    file_path: str
    file_action: str
    alert: bool
    detection_reasons: tuple[str, ...]
    integrity_evidence: dict[str, Any]
    reputation_evidence: dict[str, Any]
    dqn_evidence: dict[str, Any] | None = None
    os_verification_evidence: dict[str, Any] | None = None
    framework: str = "NIST SP 800-53 Rev. 5 SI-7"
    mode: str = "passive_ids"

    def to_dict(self):
        return asdict(self)


class FileIntegrityDetector:
    def __init__(self, reputation_engine: ReputationEngine):
        self.reputation_engine = reputation_engine


    def analyze(
        self,
        event: FileEvent,
        *,
        os_verification: VerificationResult | None = None,
    ) -> Agent4Detection:
        integrity = analyze_file_event(event)

        reputation = self.reputation_engine.check(
            event.current_sha256
        )

        reasons = list(integrity.reasons)

        if reputation.alert:
            reasons.append(
                f"hash_reputation:{reputation.status}"
            )

        alert = bool(integrity.alert or reputation.alert)

        verification_evidence = None

        if os_verification is not None:
            if os_verification.file_path != event.file_path:
                raise ValueError(
                    "OS verification path does not match event"
                )

            expected_mechanism = {
                "windows": "authenticode",
                "linux": "dpkg_file_integrity",
            }

            if (
                os_verification.mechanism
                != expected_mechanism[event.operating_system]
            ):
                raise ValueError(
                    "OS verification mechanism does not match OS"
                )

            verification_evidence = os_verification.to_dict()

            if (
                os_verification.mechanism == "authenticode"
                and os_verification.status == "invalid"
            ):
                alert = True
                reasons.append(
                    "authenticode_signature_invalid"
                )

            elif (
                os_verification.mechanism == "dpkg_file_integrity"
                and os_verification.status == "discrepancy_reported"
                and os_verification.integrity_discrepancy is True
            ):
                alert = True
                reasons.append(
                    "linux_package_integrity_discrepancy"
                )

        return Agent4Detection(
            dataset_id=integrity.dataset_id,
            event_id=event.event_id,
            agent="file_integrity",
            endpoint_id=event.endpoint_id,
            operating_system=event.operating_system,
            timestamp=event.timestamp,
            file_path=event.file_path,
            file_action=event.action,
            alert=alert,
            detection_reasons=tuple(reasons),
            integrity_evidence=integrity.to_dict(),
            reputation_evidence=reputation.to_dict(),
            dqn_evidence=None,
            os_verification_evidence=verification_evidence,
        )

class SilradDQNInference:
    """SILRAD-specific DQN inference for MA-IDS Agent 4.

    Accepts preprocessed SILRAD features only.
    Not a general Windows/Linux file-event classifier.
    """

    def __init__(self, checkpoint_path, calibration_path):
        import json
        import math
        from stable_baselines3 import DQN

        with open(calibration_path, encoding="utf-8") as f:
            metadata = json.load(f)

        if (
            metadata.get("agent") != "file_integrity"
            or metadata.get("algorithm") != "DQN"
            or metadata.get("score_kind")
            != "q_alert_minus_q_normal"
        ):
            raise ValueError("Incompatible calibration")

        self.threshold = float(metadata["threshold"])

        if not math.isfinite(self.threshold):
            raise ValueError("Invalid DQN threshold")

        self.model = DQN.load(checkpoint_path, device="cpu")

        if self.model.observation_space.shape != (35,):
            raise ValueError("Unexpected feature dimension")

        if self.model.action_space.n != 2:
            raise ValueError("Expected two DQN actions")

        self.model.policy.set_training_mode(False)

    def predict(self, features):
        import numpy as np
        import torch

        x = np.asarray(features, dtype=np.float32)

        if x.shape != (35,) or not np.isfinite(x).all():
            raise ValueError(
                "Expected 35 finite, preprocessed SILRAD features"
            )

        with torch.no_grad():
            batch = torch.as_tensor(
                x.reshape(1, 35),
                dtype=torch.float32,
                device=self.model.device,
            )

            q = self.model.policy.q_net(batch)
            score = float((q[0, 1] - q[0, 0]).item())

        if not np.isfinite(score):
            raise ValueError("Non-finite DQN score")

        return {
            "agent": "file_integrity",
            "model": "SILRAD_DQN",
            "dataset": "SILRAD",
            "scope": "ransomware_associated_file_events",
            "feature_schema": "silrad_processed_v1",
            "score_kind": "q_alert_minus_q_normal",
            "score": score,
            "threshold": self.threshold,
            "decision": int(score >= self.threshold),
            "mode": "passive_ids",
        }

def agent4_to_evidence(
    finding: Agent4Detection,
) -> AgentEvidence:
    """Convert a general FIM finding into MA-IDS evidence.

    Preserves the original event and dataset identifiers.
    Does not fuse unrelated events or perform remediation.
    """
    if finding.agent != "file_integrity":
        raise ValueError("Not an Agent 4 finding")

    if finding.mode != "passive_ids":
        raise ValueError("Expected passive IDS evidence")

    if not finding.dataset_id or not finding.event_id:
        raise ValueError("Missing evidence identity")

    return AgentEvidence(
        dataset_id=finding.dataset_id,
        event_id=finding.event_id,
        agent="file_integrity",
        decision=int(finding.alert),
        score=None,
        score_kind=None,
    )
