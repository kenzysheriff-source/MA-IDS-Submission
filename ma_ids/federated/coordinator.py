"""Federated Coordinator: runs the rounds and keeps the best global model.

What the coordinator does, per agent TYPE (a "group"):
  1. every round, pick the participating clients
  2. send each of them the current global weights, let them train on their own
     data, and receive only their updated weights and record counts
  3. average the weights (FedAvg, same-agent-type only)
  4. score the new global model on VALIDATION data only
  5. remember the best round by validation F1 (the same rule as central
     training: best validation checkpoint, earliest wins ties, test never used)

The coordinator never looks inside the weights and never needs to know which
algorithm an agent uses. Each agent class decides how its own parameters are
read, loaded and trained (get_parameters / set_parameters / train_local), so a
DQN group and a PPO group (and later SAC or GAT groups) run through the same
loop but are NEVER averaged together.

`mode="local_only"` is the no-collaboration baseline: clients train on their
own data and nothing is shared. It uses the same clients, partitions and step
budget, so the difference to FedAvg is the aggregation and nothing else.

All numbers it produces are real measurements of a real run; nothing here
fabricates or estimates a result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from ma_ids.core.logging_setup import get_logger
from ma_ids.federated.aggregation import fedavg
from ma_ids.federated.client import FederatedClient
from ma_ids.federated.knowledge_coordinator import KnowledgeCoordinator, SharingRule

log = get_logger("federated.coordinator")
MODES = ("fedavg", "local_only")


@dataclass
class AgentGroup:
    """A set of compatible clients for one specialist/model type."""
    name: str
    clients: list[FederatedClient]


@dataclass
class GroupResult:
    name: str
    mode: str
    history: list[dict]
    best_round: int
    best_value: float
    best_params: list
    total_client_steps: int
    final_params_used: str = "best_validation_round"


def _pick_clients(
    clients: list[FederatedClient],
    k: int,
    min_clients: int,
    rng: np.random.Generator,
) -> list[FederatedClient]:
    k = max(int(min_clients), min(int(k), len(clients)))
    if k >= len(clients):
        return list(clients)
    indices = sorted(rng.choice(len(clients), size=k, replace=False).tolist())
    return [clients[i] for i in indices]


class FederatedCoordinator:
    """One coordinator for compatible-model FL and policy-controlled context routing.

    Knowledge routing is disabled until it has explicit trusted rules.
    Knowledge routing does not train recipient models or deliver messages over a network.
    """

    def __init__(
        self,
        settings,
        seed: int = 0,
        registry=None,
        site_bindings=None,
        knowledge_rules=None,
        execution_mode: str = "simulation",
        require_privacy: bool = False,
    ):
        """Configure local simulation or strictly authorized multi-site training.

        'simulation' is for controlled local experiments; it makes no
        site-isolation claim. Production callers must explicitly choose
        'site_aware' and supply a trusted registry and complete bindings.
        """
        if execution_mode not in ("simulation", "site_aware"):
            raise ValueError("execution_mode must be 'simulation' or 'site_aware'")
        if execution_mode == "simulation":
            if registry is not None or site_bindings is not None:
                raise ValueError(
                    "Simulation training must not accept a site registry or bindings; "
                    "select execution_mode='site_aware' for federated site training"
                )
        elif registry is None or site_bindings is None:
            raise ValueError(
                "SITE_AUTHORIZATION_REQUIRED: site_aware mode requires "
                "a trusted registry and client-site bindings"
            )

        self.settings = settings
        self.seed = int(seed)
        self.registry = registry
        self.site_bindings = site_bindings
        self.execution_mode = execution_mode
        self.require_privacy = bool(require_privacy)
        self.knowledge_coordinator = None
        if knowledge_rules is not None:
            if registry is None:
                raise ValueError("A trusted site registry is required for knowledge sharing")
            self.configure_knowledge_sharing(registry=registry, rules=knowledge_rules)

    @staticmethod
    def _validate_group(group: AgentGroup) -> None:
        """Reject incompatible or aliased clients without trusting experiment labels.

        Group.name can be a test/experiment label (e.g. 'real' or 'stub').
        When present, all agent-declared specialist names must agree.
        """
        clients = group.clients
        if not clients:
            raise ValueError("Federated group has no clients")

        if len({type(c.agent) for c in clients}) != 1:
            raise ValueError(
                "CROSS_AGENT_AGGREGATION_BLOCKED: "
                "all clients must use the same specialist agent class"
            )

        client_ids = [c.client_id for c in clients]
        if len(set(client_ids)) != len(client_ids):
            raise ValueError("Duplicate federated client IDs")

        if len({id(c.agent) for c in clients}) != len(clients):
            raise ValueError("Shared agent instance between federated clients")

        declared_names = []
        for client in clients:
            name = getattr(client.agent, "name", None)
            if name is not None:
                declared_names.append(str(getattr(name, "value", name)))
        if len(set(declared_names)) > 1:
            raise ValueError(
                "CROSS_AGENT_AGGREGATION_BLOCKED: "
                "clients declare different specialist identities"
            )

    def _validate_site_bindings(self, group: AgentGroup) -> None:
        """Validate every client against a registered specialist deployment."""
        if self.registry is None or self.site_bindings is None:
            raise ValueError(
                "SITE_AUTHORIZATION_REQUIRED: incomplete site-aware configuration"
            )

        from ma_ids.federated.site_authorization import validate_client_site_bindings

        names = []
        for client in group.clients:
            name = getattr(client.agent, "name", None)
            if name is None:
                raise ValueError("Site-bound clients require a specialist identity")
            names.append(str(getattr(name, "value", name)))
        if len(set(names)) != 1:
            raise ValueError(
                "CROSS_AGENT_AGGREGATION_BLOCKED: conflicting specialist identities"
            )

        validate_client_site_bindings(
            group.clients,
            self.registry,
            self.site_bindings,
            specialist=names[0],
        )

    def _client_weights(self, updates) -> list[float]:
        if self.settings.federated.weighting == "uniform":
            return [1.0] * len(updates)
        return [float(u.n_samples) for u in updates]

    def run_group(
        self,
        group: AgentGroup,
        X_val: Any,
        y_val: np.ndarray,
        local_steps: int,
        num_rounds: int,
        mode: str = "fedavg",
        eval_rows: Optional[int] = None,
    ) -> GroupResult:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")

        # Fail closed when privacy-preserving federation is required.
        # The current FedAvg implementation exposes individual updates.
        # Secure aggregation and record-level DP must be integrated
        # before this pathway can be enabled in privacy-required mode.
        if self.require_privacy:
            if mode == "fedavg":
                raise RuntimeError(
                    "PRIVACY_PROTECTION_REQUIRED: ordinary FedAvg "
                    "exposes individual client model parameters. "
                    "Secure aggregation and verified differential "
                    "privacy are not configured. Training blocked."
                )
            if mode == "local_only":
                raise RuntimeError(
                    "PRIVACY_MODE_INCOMPATIBLE: local_only is a "
                    "non-federated baseline, not a verified private "
                    "federated training protocol."
                )

        self._validate_group(group)
        if self.execution_mode == "site_aware":
            self._validate_site_bindings(group)

        fed, tr = self.settings.federated, self.settings.training
        metric = tr.best_checkpoint_metric
        eval_rows = eval_rows or tr.eval_chunk_size
        rng = np.random.default_rng(self.seed * 7919 + 13)
        clients = group.clients
        evaluator = clients[0].agent

        global_params = clients[0].agent.get_parameters() if mode == "fedavg" else None
        history: list[dict] = []
        best_value, best_round, best_params = float("-inf"), 0, None
        total_steps = 0

        for r in range(1, int(num_rounds) + 1):
            chosen = _pick_clients(clients, fed.clients_per_round, fed.min_clients, rng)
            if mode == "fedavg":
                updates = [c.train_round(global_params, local_steps) for c in chosen]
                # Validate every update against the active global model.
                # Never aggregate incompatible or non-finite parameters.
                if len({u.client_id for u in updates}) != len(updates):
                    raise ValueError("FEDERATED_DUPLICATE_CLIENT_UPDATE")

                expected = [np.asarray(p) for p in global_params]

                for update in updates:
                    if update.n_samples <= 0:
                        raise ValueError(
                            f"FEDERATED_INVALID_SAMPLE_COUNT: {update.client_id}"
                        )

                    if len(update.params) != len(expected):
                        raise ValueError(
                            f"FEDERATED_PARAMETER_COUNT_MISMATCH: {update.client_id}"
                        )

                    for index, (received, reference) in enumerate(
                        zip(update.params, expected)
                    ):
                        received = np.asarray(received)

                        if received.shape != reference.shape:
                            raise ValueError(
                                f"FEDERATED_SHAPE_MISMATCH: "
                                f"client={update.client_id}, parameter={index}"
                            )

                        if not np.issubdtype(received.dtype, np.number):
                            raise ValueError(
                                f"FEDERATED_NON_NUMERIC_PARAMETER: "
                                f"client={update.client_id}, parameter={index}"
                            )

                        if not np.all(np.isfinite(received)):
                            raise ValueError(
                                f"FEDERATED_NONFINITE_PARAMETER: "
                                f"client={update.client_id}, parameter={index}"
                            )

                global_params = fedavg(
                    [u.params for u in updates], self._client_weights(updates)
                )
                evaluator.set_parameters(global_params)
                m = evaluator.evaluate(X_val, y_val, max_rows=eval_rows)
                snapshot = [p.copy() for p in global_params]
                per_client = None
            else:
                updates = [c.train_round(None, local_steps) for c in clients]
                chosen = list(clients)
                per_client = [
                    c.agent.evaluate(X_val, y_val, max_rows=eval_rows)
                    for c in clients
                ]
                m = {
                    k: float(np.mean([pc[k] for pc in per_client]))
                    for k in (
                        "f1", "recall", "precision", "false_positive_rate",
                        "balanced_accuracy", "mcc", "accuracy",
                    )
                }
                snapshot = [
                    [p.copy() for p in c.agent.get_parameters()]
                    for c in clients
                ]

            steps = sum(u.steps for u in updates)
            total_steps += steps
            rec = {
                "round": r,
                "clients": [c.client_id for c in chosen],
                "client_steps": steps,
                "cumulative_client_steps": total_steps,
                "val_f1": m["f1"],
                "val_recall": m["recall"],
                "val_precision": m["precision"],
                "val_fpr": m["false_positive_rate"],
            }
            if per_client is not None:
                rec["val_f1_per_client"] = [pc["f1"] for pc in per_client]
            history.append(rec)
            log.info(
                "federated_round",
                event="federated_round",
                data={
                    "agent": group.name,
                    "mode": mode,
                    **{k: v for k, v in rec.items() if k != "clients"},
                },
            )
            value = float(m[metric])
            if value > best_value:
                best_value, best_round, best_params = value, r, snapshot

        return GroupResult(
            group.name, mode, history, best_round, best_value, best_params,
            total_steps,
        )

    def evaluate_best(self, group: AgentGroup, result: GroupResult, splits: dict) -> dict:
        """Evaluate the validation-selected checkpoint on requested splits."""
        self._validate_group(group)
        if self.execution_mode == "site_aware":
            self._validate_site_bindings(group)
        clients = group.clients
        out: dict = {}
        if result.mode == "fedavg":
            clients[0].agent.set_parameters(result.best_params)
            for name, (X, y) in splits.items():
                out[name] = clients[0].agent.evaluate(X, y)
            return out
        if result.mode != "local_only":
            raise ValueError(f"Unknown result mode: {result.mode}")

        per_split: dict[str, list[dict]] = {name: [] for name in splits}
        for c, params in zip(clients, result.best_params):
            c.agent.set_parameters(params)
            for name, (X, y) in splits.items():
                per_split[name].append(c.agent.evaluate(X, y))
        for name, lst in per_split.items():
            keys = (
                "precision", "recall", "false_positive_rate", "f1",
                "accuracy", "balanced_accuracy", "mcc",
            )
            agg = {k: float(np.mean([m[k] for m in lst])) for k in keys}
            agg["pr_auc"] = (
                float(np.mean([m["pr_auc"] for m in lst]))
                if all(m["pr_auc"] is not None for m in lst) else None
            )
            agg["n"] = lst[0]["n"]
            agg["per_client"] = lst
            out[name] = agg
        return out

    def configure_knowledge_sharing(self, *, registry, rules) -> None:
        """Install explicit, deny-by-default cross-agent sharing policy."""
        if registry is None:
            raise ValueError("Knowledge sharing requires a trusted site registry")
        validated = tuple(rules)
        if not all(isinstance(rule, SharingRule) for rule in validated):
            raise TypeError("All rules must be SharingRule instances")
        self.knowledge_coordinator = KnowledgeCoordinator(
            registry=registry, rules=validated
        )

    def route_knowledge(
        self, payload, *, authenticated_site: str, authenticated_agent: str
    ):
        """Return authorized, minimized context; does not send or train models."""
        router = self.knowledge_coordinator
        if router is None:
            raise RuntimeError("Knowledge sharing is not configured")
        return router.route(
            payload,
            authenticated_site=authenticated_site,
            authenticated_agent=authenticated_agent,
        )



    def run_shared_encoder_round(
        self,
        *,
        clients,
        global_encoder,
        min_clients=2,
    ):
        """Local simulation of authorized shared-encoder FedAvg."""
        from ma_ids.federated.encoder_federation import (
            EncoderFederation,
        )

        if self.registry is None:
            raise ValueError(
                "A registered site registry is required"
            )

        federation = EncoderFederation(
            is_authorized_site=lambda site_id: (
                self.registry.get(site_id) is not None
            ),
            min_clients=min_clients,
        )

        return federation.aggregate(
            clients,
            global_encoder=global_encoder,
        )
