"""MA-IDS Agent 5: A3C actor-critic components.

Experimental hybrid GAT + A3C intrusion detection.

Observations:
    44 approved numerical features.

Actions:
    0 = no alert
    1 = generate passive alert

Label semantics:
    known_redteam = recorded red-team authentication event
    unlabeled = unknown, NOT verified benign

This initial version validates the model, reward function,
and gradient calculations. It does not yet start A3C workers.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


OBSERVATION_DIM = 44
ACTION_DIM = 2

BEHAVIOR_FEATURES = (
    "source_degree",
    "destination_degree",
    "pair_seen_before",
    "source_auth_count",
    "source_failure_count",
    "new_destination",
    "self_host",
    "auth_failure",
    "recent_source_auth_count",
    "source_seen_before",
)

FEATURE_COLUMNS = (
    tuple(f"gat_source_{i:02d}" for i in range(16))
    + tuple(f"gat_destination_{i:02d}" for i in range(16))
    + BEHAVIOR_FEATURES
    + ("source_known", "destination_known")
)

assert len(FEATURE_COLUMNS) == OBSERVATION_DIM


class Agent5ActorCritic(nn.Module):
    """Shared neural network for discrete passive alert decisions."""

    def __init__(self, observation_dim=OBSERVATION_DIM):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(observation_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )

        self.actor = nn.Linear(64, ACTION_DIM)
        self.critic = nn.Linear(64, 1)

    def forward(self, observations):
        if observations.shape[-1] != OBSERVATION_DIM:
            raise ValueError(
                f"Expected {OBSERVATION_DIM} features, "
                f"got {observations.shape[-1]}"
            )

        representation = self.encoder(observations)

        action_logits = self.actor(representation)
        state_values = self.critic(representation).squeeze(-1)

        return action_logits, state_values

    def act(self, observation, deterministic=False):
        if observation.ndim != 1:
            raise ValueError("Expected one observation vector")

        logits, value = self(observation.unsqueeze(0))
        distribution = Categorical(logits=logits)

        if deterministic:
            action = torch.argmax(logits, dim=-1)
        else:
            action = distribution.sample()

        return (
            action.squeeze(0),
            distribution.log_prob(action).squeeze(0),
            value.squeeze(0),
        )


def detection_reward(
    label_status: str,
    action: int,
    known_attack_reward: float = 5.0,
    missed_attack_penalty: float = -5.0,
    unlabeled_alert_cost: float = -0.10,
) -> float:
    """Return experimental reward without assuming unlabeled=benign."""

    if action not in (0, 1):
        raise ValueError("Action must be 0 or 1")

    if label_status == "known_redteam":
        return (
            known_attack_reward
            if action == 1
            else missed_attack_penalty
        )

    if label_status == "unlabeled":
        return unlabeled_alert_cost if action == 1 else 0.0

    raise ValueError(f"Unsupported label: {label_status}")


def load_training_examples(
    path: Path,
    per_label: int = 32,
):
    """Read real observations from A3C training days 8-13.

    Balanced selection is for the smoke test ONLY.
    It is not representative of real attack prevalence.
    """

    selected = {
        "known_redteam": [],
        "unlabeled": [],
    }

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)

        if reader.fieldnames is None:
            raise ValueError("Missing CSV header")

        missing = set(FEATURE_COLUMNS) - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing features: {sorted(missing)}")

        for row in reader:
            day = int(row["day"])

            if not 8 <= day <= 13:
                continue

            label = row["label_status"]

            if label not in selected:
                raise ValueError(f"Unexpected label: {label}")

            if len(selected[label]) >= per_label:
                continue

            observation = np.asarray(
                [float(row[col]) for col in FEATURE_COLUMNS],
                dtype=np.float32,
            )

            if not np.isfinite(observation).all():
                raise ValueError("Non-finite observation")

            selected[label].append(observation)

            if all(len(v) == per_label for v in selected.values()):
                break

    if any(len(v) != per_label for v in selected.values()):
        raise ValueError("Insufficient training examples")

    features = np.stack(
        selected["known_redteam"] + selected["unlabeled"]
    )

    labels = (
        ["known_redteam"] * per_label
        + ["unlabeled"] * per_label
    )

    return torch.from_numpy(features), labels


def smoke_test(path: Path):
    torch.manual_seed(42)
    torch.set_num_threads(2)

    model = Agent5ActorCritic()

    observations, labels = load_training_examples(path)

    logits, values = model(observations)

    print("=== AGENT 5 A3C NETWORK VALIDATION ===")
    print("Observation matrix:", tuple(observations.shape))
    print("Actor logits:", tuple(logits.shape))
    print("Critic values:", tuple(values.shape))

    assert observations.shape == (64, OBSERVATION_DIM)
    assert logits.shape == (64, ACTION_DIM)
    assert values.shape == (64,)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(values).all()

    # Verify the reward function explicitly.
    assert detection_reward("known_redteam", 1) == 5.0
    assert detection_reward("known_redteam", 0) == -5.0
    assert detection_reward("unlabeled", 1) == -0.10
    assert detection_reward("unlabeled", 0) == 0.0

    print("\n=== REWARD VALIDATION ===")
    print("Known red-team / alert:", detection_reward("known_redteam", 1))
    print("Known red-team / no alert:", detection_reward("known_redteam", 0))
    print("Unlabeled / alert:", detection_reward("unlabeled", 1))
    print("Unlabeled / no alert:", detection_reward("unlabeled", 0))

    # Verify the model can produce valid gradients.
    # This is a smoke test, not A3C optimization.
    actions = torch.tensor(
        [1] * 32 + [0] * 32,
        dtype=torch.long,
    )

    rewards = torch.tensor(
        [
            detection_reward(label, int(action))
            for label, action in zip(labels, actions.tolist())
        ],
        dtype=torch.float32,
    )

    distribution = Categorical(logits=logits)
    log_probs = distribution.log_prob(actions)

    advantage = rewards - values

    actor_loss = -(
        log_probs * advantage.detach()
    ).mean()

    critic_loss = 0.5 * advantage.square().mean()

    entropy = distribution.entropy().mean()

    total_loss = actor_loss + critic_loss - 0.01 * entropy

    assert torch.isfinite(total_loss)

    model.zero_grad()
    total_loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    assert gradients
    assert all(grad is not None for grad in gradients)
    assert all(torch.isfinite(grad).all() for grad in gradients)

    print("\n=== GRADIENT VALIDATION ===")
    print("Actor loss:", float(actor_loss.detach()))
    print("Critic loss:", float(critic_loss.detach()))
    print("Entropy:", float(entropy.detach()))
    print("Total loss:", float(total_loss.detach()))
    print("Gradient tensors:", len(gradients))

    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )

    print("\nModel parameters:", parameter_count)
    print("Actor-critic smoke test completed successfully.")



def main():
    parser = argparse.ArgumentParser(
        description="Agent 5 hybrid GAT + A3C training"
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path(
            "data/lanl_agent5_v1/a3c_observations.csv"
        ),
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )

    parser.add_argument(
        "--train-a3c",
        action="store_true",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--updates-per-worker",
        type=int,
        default=250,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/lanl_agent5_a3c_v1"),
    )

    parser.add_argument("--eval-every", type=int, default=50, help="Worker updates per validation block")
    parser.add_argument("--patience", type=int, default=3, help="Validation blocks without improvement")
    parser.add_argument("--max-unlabeled-alert-fraction", type=float, default=0.01)
    args = parser.parse_args()

    if args.smoke_test == args.train_a3c:
        parser.error(
            "Choose exactly one of --smoke-test or --train-a3c"
        )

    if args.smoke_test:
        smoke_test(args.data)
    else:
        train_a3c(
            args.data,
            args.output,
            args.workers,
            args.updates_per_worker,
            eval_every=args.eval_every,
            patience=args.patience,
            max_unlabeled_alert_fraction=args.max_unlabeled_alert_fraction,
        )


def load_a3c_train_data(path):
    """Read only Days 8-13; preserve chronological event ordering."""
    features = []
    labels = []

    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)

        for row in reader:
            day = int(row["day"])

            if day < 8 or day > 13:
                continue

            features.append(
                [float(row[name]) for name in FEATURE_COLUMNS]
            )
            labels.append(row["label_status"])

    x = np.asarray(features, dtype=np.float32)

    if x.ndim != 2 or x.shape[1] != 44:
        raise ValueError("Invalid training observation matrix")

    if not np.isfinite(x).all():
        raise ValueError("Non-finite training observations")

    if set(labels) != {"known_redteam", "unlabeled"}:
        raise ValueError("Unexpected training label distribution")

    return x, labels


def a3c_worker(
    worker_id,
    shared_model,
    observations,
    labels,
    optimizer_lock,
    update_counter,
    updates_per_worker,
    stage=0,
):
    """Independent rollout worker with synchronized global SGD steps."""
    import random

    torch.set_num_threads(1)
    torch.manual_seed(42 + worker_id + stage * 10007)
    random.seed(42 + worker_id + stage * 10007)

    local_model = Agent5ActorCritic()

    positive_indices = [
        i for i, label in enumerate(labels)
        if label == "known_redteam"
    ]

    if not positive_indices:
        raise ValueError("No known red-team observations")

    rollout_length = 5
    gamma = 0.90
    learning_rate = 0.001

    for update in range(updates_per_worker):
        local_model.load_state_dict(shared_model.state_dict())
        local_model.train()

        # Experimental positive-enriched rollout selection.
        # This changes sampling prevalence and must be documented.
        if random.random() < 0.5:
            center = random.choice(positive_indices)
            start = max(0, center - random.randrange(rollout_length))
        else:
            start = random.randrange(
                len(observations) - rollout_length
            )

        end = min(start + rollout_length, len(observations))

        log_probs = []
        values = []
        entropies = []
        rewards = []

        for index in range(start, end):
            observation = torch.from_numpy(
                observations[index]
            )

            logits, value = local_model(
                observation.unsqueeze(0)
            )

            distribution = Categorical(logits=logits)
            action = distribution.sample()

            reward = detection_reward(
                labels[index],
                int(action.item()),
            )

            log_probs.append(
                distribution.log_prob(action).squeeze()
            )
            values.append(value.squeeze())
            entropies.append(distribution.entropy().squeeze())
            rewards.append(reward)

        # Bootstrap from the next observation, when available.
        with torch.no_grad():
            if end < len(observations):
                next_obs = torch.from_numpy(
                    observations[end]
                ).unsqueeze(0)
                _, next_value = local_model(next_obs)
                running_return = next_value.item()
            else:
                running_return = 0.0

        returns = []

        for reward in reversed(rewards):
            running_return = reward + gamma * running_return
            returns.append(running_return)

        returns.reverse()

        returns = torch.tensor(
            returns, dtype=torch.float32
        )
        values = torch.stack(values)
        log_probs = torch.stack(log_probs)
        entropies = torch.stack(entropies)

        advantages = returns - values

        actor_loss = -(
            log_probs * advantages.detach()
        ).mean()

        critic_loss = 0.5 * advantages.square().mean()

        entropy_bonus = entropies.mean()

        loss = (
            actor_loss
            + critic_loss
            - 0.01 * entropy_bonus
        )

        local_model.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            local_model.parameters(), max_norm=5.0
        )

        # Workers collect rollouts independently.
        # Global weight updates use a lock to avoid optimizer races.
        with optimizer_lock:
            with torch.no_grad():
                for global_param, local_param in zip(
                    shared_model.parameters(),
                    local_model.parameters(),
                ):
                    if local_param.grad is not None:
                        global_param.add_(
                            local_param.grad,
                            alpha=-learning_rate,
                        )

                update_counter.value += 1

        if (update + 1) % 25 == 0:
            print(
                f"Worker {worker_id}: "
                f"{update + 1}/{updates_per_worker} updates, "
                f"loss={loss.item():.4f}",
                flush=True,
            )




def validation_scores(model, observations, labels, max_unlabeled_alert_fraction):
    """Validation-only best achievable event recall at constrained unlabeled alert rate."""
    import numpy as np
    assert observations.ndim == 2 and observations.shape[1] == OBSERVATION_DIM
    model.eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(observations), 4096):
            batch = torch.from_numpy(observations[start:start + 4096])
            logits, _ = model(batch)
            scores.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
    scores = np.concatenate(scores).astype(np.float64)
    labels = np.asarray(labels)
    pos = labels == "known_redteam"
    unlab = labels == "unlabeled"
    if not pos.any() or not unlab.any():
        raise ValueError("Validation requires both known red-team and unlabeled samples")
    if not np.isfinite(scores).all():
        raise ValueError("Invalid validation scores")
    # Scan only attainable score boundaries, O(N log N), without test access.
    order = np.argsort(-scores, kind="stable")
    s, p, u = scores[order], pos[order], unlab[order]
    cp, cu = np.cumsum(p), np.cumsum(u)
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s)-1]
    allowed = (cu[ends] / unlab.sum()) <= max_unlabeled_alert_fraction + 1e-12
    best = {"known_redteam_detected": 0, "known_redteam_total": int(pos.sum()),
            "unlabeled_alerts": 0, "unlabeled_total": int(unlab.sum()),
            "threshold": float(np.nextafter(1.0, np.inf))}
    for j in ends[allowed]:
        hits, alerts, threshold = int(cp[j]), int(cu[j]), float(s[j])
        if (hits, -alerts, threshold) > (best["known_redteam_detected"], -best["unlabeled_alerts"], best["threshold"]):
            best.update(known_redteam_detected=hits, unlabeled_alerts=alerts, threshold=threshold)
    best["known_redteam_recall"] = best["known_redteam_detected"] / best["known_redteam_total"]
    best["unlabeled_alert_fraction_not_fpr"] = best["unlabeled_alerts"] / best["unlabeled_total"]
    return best


def load_validation_data(path):
    """Read only days 14–21; train and test examples are excluded."""
    import csv
    import numpy as np
    features, labels = [], []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if not 14 <= int(row["day"]) <= 21:
                continue
            features.append([float(row[name]) for name in FEATURE_COLUMNS])
            labels.append(row["label_status"])
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != OBSERVATION_DIM or not np.isfinite(x).all():
        raise ValueError("Invalid validation features")
    if set(labels) != {"known_redteam", "unlabeled"}:
        raise ValueError("Validation lacks one of the required label categories")
    return x, labels


def train_a3c(data_path, output_dir, workers, updates_per_worker, *, eval_every=50,
              patience=3, max_unlabeled_alert_fraction=0.01):
    """Validated A3C-style worker training with early stopping, no test tuning."""
    import json
    import multiprocessing as mp
    import copy
    if not 1 <= workers <= 4 or updates_per_worker < 1 or eval_every < 1 or patience < 1:
        raise ValueError("Invalid worker/update/evaluation settings")
    if not 0 <= max_unlabeled_alert_fraction <= 1:
        raise ValueError("Invalid unlabeled alert budget")
    output_dir = Path(output_dir)
    checkpoint = output_dir / "a3c_model.pt"
    report_path = output_dir / "training_manifest.json"
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output directory: {output_dir}")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    observations, labels = load_a3c_train_data(data_path)
    val_x, val_labels = load_validation_data(data_path)
    shared_model = Agent5ActorCritic()
    shared_model.share_memory()
    ctx = mp.get_context("spawn")
    lock, counter = ctx.Lock(), ctx.Value("i", 0)
    history, best_state, best_score = [], None, None
    stale, completed = 0, 0
    try:
        for stage, start in enumerate(range(0, updates_per_worker, eval_every)):
            this_block = min(eval_every, updates_per_worker - start)
            processes = [ctx.Process(target=a3c_worker,
                         args=(i, shared_model, observations, labels, lock, counter, this_block, stage))
                         for i in range(workers)]
            for proc in processes: proc.start()
            try:
                for proc in processes: proc.join()
            except KeyboardInterrupt:
                for proc in processes:
                    if proc.is_alive(): proc.terminate()
                for proc in processes: proc.join()
                print("\n[STOPPED] User cancelled A5 training; original checkpoint unchanged.", flush=True)
                raise SystemExit(130)
            if any(p.exitcode != 0 for p in processes):
                raise RuntimeError(f"Worker exit codes: {[p.exitcode for p in processes]}")
            completed += this_block
            if counter.value != completed * workers:
                raise RuntimeError("Worker-update counter mismatch")
            metric = validation_scores(shared_model, val_x, val_labels, max_unlabeled_alert_fraction)
            entry = {"worker_updates_completed": completed, **metric}
            history.append(entry)
            score = (metric["known_redteam_detected"], -metric["unlabeled_alerts"])
            if best_score is None or score > best_score:
                best_score = score
                best_state = copy.deepcopy({k: v.detach().cpu().clone() for k,v in shared_model.state_dict().items()})
                best_entry = entry
                stale = 0
            else:
                stale += 1
            print(f"Validation {completed}/{updates_per_worker} updates per worker: "
                  f"known red-team {metric['known_redteam_detected']}/{metric['known_redteam_total']}, "
                  f"unlabeled alerts {metric['unlabeled_alerts']}/{metric['unlabeled_total']}; "
                  f"patience {stale}/{patience}", flush=True)
            if stale >= patience:
                break
        if best_state is None:
            raise RuntimeError("No checkpoint selected")
        report = {"status": ("validation_passed" if best_entry["known_redteam_detected"] > 0 else "validation_no_attack_detection"),
                  "algorithm": "multiprocess_n_step_actor_critic_synchronized_global_sgd",
                  "data": str(data_path), "training_days": [8,13], "validation_days": [14,21],
                  "test_days_reserved": [22,57], "workers": workers,
                  "requested_updates_per_worker": updates_per_worker,
                  "completed_updates_per_worker": completed,
                  "total_completed_worker_updates": counter.value,
                  "validation_unlabeled_alert_budget": max_unlabeled_alert_fraction,
                  "best_validation": best_entry, "history": history,
                  "selection": "validation known-redteam recall at bounded unlabeled-alert rate",
                  "observation_dimension": OBSERVATION_DIM,
                  "validation_performed": True, "unlabeled_not_verified_benign": True,
                  "differential_privacy_verified": False,
                  "implementation_note": "Synchronized global SGD, action-independent offline replay; A3C-style rather than lock-free A3C"}
        output_dir.mkdir(parents=True, exist_ok=False)
        torch.save(best_state, checkpoint)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": report["status"], "best_validation": best_entry,
                          "output": str(output_dir)}, indent=2))
    except BaseException:
        # No output directory was created unless a fully selected model was ready.
        raise


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[STOPPED] A5 training cancelled by user.")
        raise SystemExit(130)
