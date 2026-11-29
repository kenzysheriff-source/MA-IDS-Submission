"""Site-to-specialist authorization for federated experiments.

Maps simulated federated clients to configured sites.

This checks registry membership and declared specialist permissions.
It does not provide authentication, cryptographic security, or
operating-system-level data isolation.
"""

from dataclasses import dataclass

from ma_ids.federated.site_registry import SiteRegistry


@dataclass(frozen=True)
class ClientSiteBinding:
    client_id: int
    site_id: str


def validate_client_site_bindings(
    clients,
    registry: SiteRegistry,
    bindings: list[ClientSiteBinding],
    specialist: str,
) -> None:
    """Validate every client's site membership and specialist deployment."""

    client_ids = [int(c.client_id) for c in clients]
    bound_ids = [int(b.client_id) for b in bindings]
    site_ids = [b.site_id for b in bindings]

    if not clients:
        raise ValueError("No federated clients provided")

    if len(client_ids) != len(set(client_ids)):
        raise ValueError("Duplicate client IDs")

    if len(bound_ids) != len(set(bound_ids)):
        raise ValueError("Duplicate client-site bindings")

    if len(site_ids) != len(set(site_ids)):
        raise ValueError(
            "Multiple clients mapped to the same site in one specialist group"
        )

    if set(client_ids) != set(bound_ids):
        raise ValueError(
            "Client-site bindings do not match federated clients"
        )

    authorized_sites = {
        site.site_id
        for site in registry.sites_for_specialist(specialist)
    }

    for binding in bindings:
        if binding.site_id not in authorized_sites:
            raise ValueError(
                f"Site {binding.site_id!r} is not authorized "
                f"for specialist {specialist!r}"
            )

    for client in clients:
        agent_name = client.agent.name
        agent_name = getattr(agent_name, "value", agent_name)

        if str(agent_name) != specialist:
            raise ValueError(
                f"Client {client.client_id} runs {agent_name!r}, "
                f"not {specialist!r}"
            )
