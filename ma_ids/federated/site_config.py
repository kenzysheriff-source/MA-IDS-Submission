"""Load explicitly configured federated sites.

This is application-level authorization for a research simulation.
It does not authenticate remote machines or enforce process isolation.
"""

import json
from pathlib import Path

from ma_ids.federated.site_registry import (
    AgentDeployment,
    FederatedSite,
    SiteRegistry,
)


def load_site_registry(path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Site registry configuration not found: {path}"
        )

    data = json.loads(path.read_text())

    if data.get("schema_version") != 1:
        raise ValueError("Unsupported site configuration version")

    if data.get("deployment") != "research_simulation":
        raise ValueError("Unsupported deployment type")

    site_definitions = data.get("sites")

    if not isinstance(site_definitions, list):
        raise ValueError("'sites' must be a list")

    registry = SiteRegistry()

    for entry in site_definitions:
        site = FederatedSite(
            site_id=entry["site_id"],
            deployments=tuple(
                AgentDeployment(specialist=name)
                for name in entry["enabled_agents"]
            ),
        )

        registry.register(site)

    return registry
