
"""Paper-aligned knowledge coordination round.

Upload -> Fusion -> Reformulation and Delivery.

This component delegates authentication and route authorization
to the existing FederatedCoordinator.

It does not implement federated encoder aggregation, DP-SGD,
secure aggregation, or neural-network input modification.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from typing import Mapping

from ma_ids.federated.shared_context import (
    SharedContextFusion,
    SpecialistDelivery,
)


@dataclass(frozen=True)
class UploadEnvelope:
    payload: Mapping
    authenticated_site: str
    authenticated_agent: str


@dataclass(frozen=True)
class CoordinationRoundResult:
    upload_count: int
    context_count: int
    deliveries: tuple[SpecialistDelivery, ...]


class PaperCoordinationRound:
    """Orchestrates authorized knowledge exchange for one round."""

    def __init__(self, federated_coordinator):
        if not callable(
            getattr(federated_coordinator, "route_knowledge", None)
        ):
            raise TypeError(
                "A coordinator with route_knowledge is required"
            )

        self.coordinator = federated_coordinator
        self.fusion = SharedContextFusion()

    def run(self, uploads) -> CoordinationRoundResult:
        uploads = tuple(uploads)

        if not uploads:
            return CoordinationRoundResult(
                upload_count=0,
                context_count=0,
                deliveries=(),
            )

        # STEP 1: UPLOAD
        # Every message must pass through the coordinator's
        # authenticated, policy-controlled routing interface.
        routed = []

        for upload in uploads:
            if not isinstance(upload, UploadEnvelope):
                raise TypeError("UploadEnvelope required")

            if (
                not upload.authenticated_site
                or not upload.authenticated_agent
            ):
                raise ValueError("Authenticated identity required")

            context = self.coordinator.route_knowledge(
                upload.payload,
                authenticated_site=upload.authenticated_site,
                authenticated_agent=upload.authenticated_agent,
            )

            routed.append(context)

        # STEP 2: FUSION
        # Never combine evidence from different sites, recipients,
        # correlation tokens or time buckets.
        groups = defaultdict(list)

        for context in routed:
            key = (
                context.site_id,
                context.recipient_agent,
                context.correlation_token,
                context.time_bucket,
            )
            groups[key].append(context)

        # STEP 3: REFORMULATION / DELIVERY CONTRACTS
        deliveries = []

        for key in sorted(groups):
            site_id, recipient, token, bucket = key

            shared = self.fusion.fuse(
                site_id=site_id,
                recipient_agent=recipient,
                correlation_token=token,
                time_bucket=bucket,
                messages=groups[key],
            )

            deliveries.append(
                self.fusion.reformulate(shared)
            )

        return CoordinationRoundResult(
            upload_count=len(uploads),
            context_count=len(deliveries),
            deliveries=tuple(deliveries),
        )
