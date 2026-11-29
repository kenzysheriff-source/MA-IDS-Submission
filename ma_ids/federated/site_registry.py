"""Federated site and specialist registration.

A site is a data-owning security domain.
A specialist is an IDS capability deployed at a site.

This module stores declarations only. It does not create
security boundaries or provide access to local telemetry.
"""

from dataclasses import dataclass, field

SPECIALISTS = frozenset({
    "traffic_monitor",
    "behavior_analyst",
    "privilege_escalation",
    "file_integrity",
    "lateral_movement",
})


@dataclass(frozen=True)
class AgentDeployment:
    specialist: str
    enabled: bool = True

    def __post_init__(self):
        if self.specialist not in SPECIALISTS:
            raise ValueError(
                f"Unknown specialist: {self.specialist}"
            )


@dataclass(frozen=True)
class FederatedSite:
    site_id: str
    deployments: tuple[AgentDeployment, ...] = field(
        default_factory=tuple
    )

    def __post_init__(self):
        if not self.site_id or not self.site_id.strip():
            raise ValueError("site_id cannot be empty")

        names = [d.specialist for d in self.deployments]

        if len(names) != len(set(names)):
            raise ValueError(
                f"Duplicate specialist deployment: {self.site_id}"
            )


class SiteRegistry:
    def __init__(self):
        self._sites: dict[str, FederatedSite] = {}

    def register(self, site: FederatedSite):
        if site.site_id in self._sites:
            raise ValueError(
                f"Site already registered: {site.site_id}"
            )
        self._sites[site.site_id] = site

    def get(self, site_id: str) -> FederatedSite:
        return self._sites[site_id]

    def sites_for_specialist(self, specialist: str):
        if specialist not in SPECIALISTS:
            raise ValueError(
                f"Unknown specialist: {specialist}"
            )

        return [
            site
            for site in self._sites.values()
            if any(
                d.specialist == specialist and d.enabled
                for d in site.deployments
            )
        ]

    def list_sites(self):
        return list(self._sites.values())
