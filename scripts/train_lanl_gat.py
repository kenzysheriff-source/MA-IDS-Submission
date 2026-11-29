"""GAT authentication link-prediction PROTOTYPE; NOT a lateral-movement detector.

Train on earlier events, assess link-ranking on later events. Randomly sampled
unobserved pairs are comparison negatives, NOT verified benign activity.
Only evaluate later pairs whose user and computer both appeared during training.
Requires torch and torch-geometric.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GATConv


def read_edges(path):
    with gzip.open(path, 'rt', newline='') as f:
        return [(int(r['time']), r['user'], r['computer']) for r in csv.DictReader(f)]


class LinkGAT(nn.Module):
    def __init__(self, count, dim=32):
        super().__init__()
        self.emb = nn.Embedding(count, dim)
        self.gat1 = GATConv(dim, dim, heads=2, concat=False)
        self.gat2 = GATConv(dim, dim, heads=1, concat=False)
        self.scorer = nn.Sequential(nn.Linear(dim * 2, 64), nn.ReLU(), nn.Linear(64, 1))

    def encode(self, edges):
        x = self.emb.weight
        return self.gat2(torch.relu(self.gat1(x, edges)), edges)

    def score(self, z, pairs):
        return self.scorer(torch.cat([z[pairs[:, 0]], z[pairs[:, 1]]], -1)).squeeze(-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/lanl_graph')
    p.add_argument('--output', default='results/lanl_gat_prototype/metrics.json')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    root = Path(a.data)
    earlier = read_edges(root / 'earlier_edges.csv.gz')
    later = read_edges(root / 'later_edges.csv.gz')
    if not earlier or not later:
        raise ValueError('Need nonempty earlier and later event samples')
    users = sorted({u for _, u, _ in earlier})
    computers = sorted({c for _, _, c in earlier})
    uid = {u: i for i, u in enumerate(users)}
    cid = {c: len(users) + i for i, c in enumerate(computers)}
    train = np.array([(uid[u], cid[c]) for _, u, c in earlier], dtype=np.int64)
    known_later = np.array([(uid[u], cid[c]) for _, u, c in later if u in uid and c in cid], dtype=np.int64).reshape(-1, 2)
    if len(known_later) < 20:
        raise ValueError('Too few later events with known user/computer nodes for temporal evaluation')
    train_unique = np.unique(train, axis=0)
    seen = set(map(tuple, np.concatenate([train_unique, known_later])))
    n_users, n_comps = len(users), len(computers)
    def negatives(n):
        items = []
        attempts = 0
        while len(items) < n and attempts < max(10000, n * 50):
            attempts += 1
            pair = (int(rng.integers(n_users)), int(rng.integers(n_users, n_users + n_comps)))
            if pair not in seen:
                items.append(pair)
        if len(items) < n:
            raise ValueError('Insufficient unobserved pairs for negative sampling')
        return np.asarray(items, dtype=np.int64)
    train_neg = negatives(len(train_unique))
    later_unique = np.unique(known_later, axis=0)
    eval_neg = negatives(len(later_unique))
    # Edges derived ONLY from earlier events. Undirected message propagation;
    # link classification remains user->computer.
    edge_index = torch.tensor(np.concatenate([train_unique, train_unique[:, ::-1]]).T.copy(), dtype=torch.long)
    model = LinkGAT(n_users + n_comps)
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    tr_pair = torch.tensor(np.concatenate([train_unique, train_neg]).copy(), dtype=torch.long)
    tr_y = torch.tensor(np.r_[np.ones(len(train_unique)), np.zeros(len(train_neg))], dtype=torch.float32)
    for ep in range(a.epochs):
        model.train(); opt.zero_grad()
        z = model.encode(edge_index)
        logits = model.score(z, tr_pair)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, tr_y)
        loss.backward(); opt.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f'epoch {ep+1}/{a.epochs} loss={loss.item():.4f}', flush=True)
    model.eval()
    with torch.no_grad():
        z = model.encode(edge_index)
        later_pairs = torch.tensor(np.concatenate([later_unique, eval_neg]).copy(), dtype=torch.long)
        scores = torch.sigmoid(model.score(z, later_pairs)).numpy()
    from sklearn.metrics import roc_auc_score, average_precision_score
    y = np.r_[np.ones(len(later_unique)), np.zeros(len(eval_neg))]
    results = {
        'task': 'temporal_authentication_link_prediction',
        'not_lateral_movement_detection': True,
        'negatives': 'randomly sampled unobserved pairs (not verified benign)',
        'evaluation_graph': 'edges from earlier sample ONLY',
        'training_events': len(earlier), 'later_events': len(later),
        'later_events_known_nodes': len(known_later),
        'later_unique_positive_pairs': len(later_unique),
        'users_train': n_users, 'computers_train': n_comps,
        'roc_auc_against_sampled_unobserved': float(roc_auc_score(y, scores)),
        'average_precision_against_sampled_unobserved': float(average_precision_score(y, scores)),
        'epochs': a.epochs, 'seed': a.seed,
    }
    output = Path(a.output)
    if output.exists():
        raise FileExistsError(f'{output} exists; choose another --output')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))
    torch.save(model.state_dict(), output.with_suffix('.pt'))
    print(json.dumps(results, indent=2))

if __name__ == '__main__':
    main()


class InductiveHostGAT(nn.Module):
    """Host-feature GAT for temporal authentication link prediction."""

    def __init__(self, feature_dim=4):
        super().__init__()
        self.gat1 = GATConv(feature_dim, 32, heads=2, concat=False)
        self.gat2 = GATConv(32, 16, heads=1, concat=False)
        self.scorer = nn.Sequential(
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x, edge_index, pairs):
        z = torch.relu(self.gat1(x, edge_index))
        z = self.gat2(z, edge_index)
        pair_features = torch.cat(
            (z[pairs[:, 0]], z[pairs[:, 1]]), dim=1
        )
        return self.scorer(pair_features).squeeze(-1)


def train_cyber1_gat(
    data_path="data/lanl_agent5_v1/temporal_features.csv",
    output_dir="results/lanl_agent5_gat_v1",
    epochs=20,
    seed=42,
):
    """Train an inductive GAT on LANL cyber1 sampled history.

    Days 0-3: graph context.
    Days 4-6: link-prediction training targets.
    Day 7: held-out link-prediction validation.

    No red-team labels are used.
    """
    import csv
    from collections import Counter
    from pathlib import Path

    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
    )

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    context = set()
    training = set()
    validation = set()
    host_activity = Counter()
    out_neighbors = {}
    in_neighbors = {}

    with open(data_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            day = int(row["day"])
            if day > 7:
                break

            source = row["source_computer"]
            target = row["destination_computer"]

            if day <= 3:
                host_activity[source] += 1
                host_activity[target] += 1

                if source != target:
                    context.add((source, target))
                    out_neighbors.setdefault(source, set()).add(target)
                    in_neighbors.setdefault(target, set()).add(source)

            elif source != target:
                if day <= 6:
                    training.add((source, target))
                else:
                    validation.add((source, target))

    # Evaluation uses relationships first appearing on Day 7.
    validation -= context | training

    # Avoid training on validation-positive relationships.
    training -= validation

    all_hosts = sorted({
        host
        for pair in (context | training | validation)
        for host in pair
    })

    host_id = {host: i for i, host in enumerate(all_hosts)}

    x = np.zeros((len(all_hosts), 4), dtype=np.float32)

    for host, index in host_id.items():
        x[index] = np.log1p([
            host_activity[host],
            len(out_neighbors.get(host, ())),
            len(in_neighbors.get(host, ())),
            len(out_neighbors.get(host, ())) +
            len(in_neighbors.get(host, ())),
        ])

    context_array = np.array(
        [(host_id[s], host_id[d]) for s, d in sorted(context)],
        dtype=np.int64,
    )

    # Bidirectional message passing; original pairs remain directed.
    edge_index = torch.tensor(
        np.concatenate(
            [context_array, context_array[:, ::-1]]
        ).T.copy(),
        dtype=torch.long,
    )

    x = torch.tensor(x, dtype=torch.float32)

    known_pairs = context | training | validation
    n = len(all_hosts)

    def sample_unobserved(count):
        selected = set()
        attempts = 0

        while len(selected) < count:
            attempts += 1

            if attempts > max(10000, count * 100):
                raise RuntimeError(
                    "Unable to sample enough unobserved pairs"
                )

            a = int(rng.integers(n))
            b = int(rng.integers(n))

            if a == b:
                continue

            pair = (all_hosts[a], all_hosts[b])

            if pair in known_pairs or pair in selected:
                continue

            selected.add(pair)

        return sorted(selected)

    def make_samples(positives):
        positives = sorted(positives)
        negatives = sample_unobserved(len(positives))

        pairs = positives + negatives

        indices = torch.tensor(
            [(host_id[s], host_id[d]) for s, d in pairs],
            dtype=torch.long,
        )

        labels = torch.tensor(
            [1.0] * len(positives) +
            [0.0] * len(negatives),
            dtype=torch.float32,
        )

        return indices, labels

    if not context or not training or not validation:
        raise ValueError(
            "Insufficient temporal graph relationships"
        )

    train_pairs, train_y = make_samples(training)
    val_pairs, val_y = make_samples(validation)

    model = InductiveHostGAT()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.003
    )

    print("=== AGENT 5 INDUCTIVE GAT TRAINING ===")
    print("Nodes:", n)
    print("Context edges:", len(context))
    print("Training positives:", len(training))
    print("Validation positives:", len(validation))

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        logits = model(x, edge_index, train_pairs)

        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, train_y
        )

        loss.backward()
        optimizer.step()

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} "
                f"loss={loss.item():.4f}",
                flush=True,
            )

    model.eval()

    with torch.no_grad():
        scores = torch.sigmoid(
            model(x, edge_index, val_pairs)
        ).numpy()

    metrics = {
        "task": "temporal_authentication_link_prediction",
        "not_lateral_movement_detection": True,
        "dataset": "LANL cyber1 58-day sampled events",
        "context_days": [0, 3],
        "training_days": [4, 6],
        "validation_day": 7,
        "node_features": [
            "log_host_activity",
            "log_out_degree",
            "log_in_degree",
            "log_total_degree",
        ],
        "unseen_node_features": "zero historical features",
        "nodes": n,
        "context_relationships": len(context),
        "training_positive_relationships": len(training),
        "validation_positive_relationships": len(validation),
        "negative_label_semantics": (
            "random unobserved pairs, not verified benign"
        ),
        "roc_auc_against_sampled_unobserved": float(
            roc_auc_score(val_y.numpy(), scores)
        ),
        "average_precision_against_sampled_unobserved": float(
            average_precision_score(val_y.numpy(), scores)
        ),
        "epochs": epochs,
        "seed": seed,
    }

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    checkpoint = output / "gat_model.pt"
    report = output / "metrics.json"

    if checkpoint.exists() or report.exists():
        raise FileExistsError(
            "Agent 5 GAT output already exists"
        )

    torch.save(model.state_dict(), checkpoint)
    report.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(metrics, indent=2))

    return metrics


def export_agent5_observations(
    data_path="data/lanl_agent5_v1/temporal_features.csv",
    checkpoint_path="results/lanl_agent5_gat_v1/gat_model.pt",
    output_dir="data/lanl_agent5_v1",
):
    """Export 44-dimensional frozen-GAT + causal-behavior observations.

    The GAT was fitted using Days 0-6 only, with Day 7 used for
    link-prediction validation. Its message-passing graph contains
    only cross-host relationships observed during Days 0-3.

    Only historical graph hosts receive embeddings. Unseen or
    self-authentication-only hosts receive a zero embedding and
    an explicit known-host flag of zero.

    Labels and identifiers remain metadata, never ML input features.
    """
    import csv
    import json
    from collections import Counter, defaultdict
    from pathlib import Path

    import numpy as np
    import torch

    data_path = Path(data_path)
    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir)

    output_path = output_dir / "a3c_observations.csv"
    manifest_path = output_dir / "a3c_observations.manifest.json"

    if output_path.exists() or manifest_path.exists():
        raise FileExistsError(
            "Observation output already exists; refusing to overwrite."
        )

    # Reconstruct the exact historical graph used by the trained GAT.
    context = set()
    activity = Counter()
    out_neighbors = defaultdict(set)
    in_neighbors = defaultdict(set)

    with data_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            day = int(row["day"])
            if day > 3:
                break

            src = row["source_computer"]
            dst = row["destination_computer"]

            activity[src] += 1
            activity[dst] += 1

            if src != dst:
                context.add((src, dst))
                out_neighbors[src].add(dst)
                in_neighbors[dst].add(src)

    if not context:
        raise ValueError("No historical cross-host graph edges.")

    hosts = sorted({h for src, dst in context for h in (src, dst)})
    host_id = {host: i for i, host in enumerate(hosts)}

    features = np.array(
        [
            np.log1p([
                activity[host],
                len(out_neighbors[host]),
                len(in_neighbors[host]),
                len(out_neighbors[host]) + len(in_neighbors[host]),
            ])
            for host in hosts
        ],
        dtype=np.float32,
    )

    pairs = np.array(
        [(host_id[src], host_id[dst]) for src, dst in sorted(context)],
        dtype=np.int64,
    )

    edge_index = torch.tensor(
        np.concatenate((pairs, pairs[:, ::-1]), axis=0).T.copy(),
        dtype=torch.long,
    )

    x = torch.from_numpy(features)

    model = InductiveHostGAT()
    state = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state, strict=True)
    model.eval()

    with torch.no_grad():
        z = torch.relu(model.gat1(x, edge_index))
        z = model.gat2(z, edge_index).numpy()

    if z.shape != (len(hosts), 16) or not np.isfinite(z).all():
        raise ValueError("Invalid historical GAT embeddings.")

    behavior_names = (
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

    count_names = {
        "source_degree",
        "destination_degree",
        "source_auth_count",
        "source_failure_count",
        "recent_source_auth_count",
    }

    embedding_names = (
        [f"gat_source_{i:02d}" for i in range(16)]
        + [f"gat_destination_{i:02d}" for i in range(16)]
    )

    observation_names = (
        embedding_names
        + list(behavior_names)
        + ["source_known", "destination_known"]
    )

    assert len(observation_names) == 44

    metadata_names = (
        "event_id",
        "timestamp",
        "day",
        "split",
        "source_computer",
        "destination_computer",
        "label_status",
    )

    zero = np.zeros(16, dtype=np.float32)
    counts = Counter()

    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_path = output_dir / "a3c_observations.csv.partial"

    if temporary_path.exists():
        raise FileExistsError(temporary_path)

    try:
        with data_path.open(newline="", encoding="utf-8") as src, \
             temporary_path.open("w", newline="", encoding="utf-8") as dst:

            reader = csv.DictReader(src)
            writer = csv.writer(dst)
            writer.writerow(list(metadata_names) + observation_names)

            for row in reader:
                source = row["source_computer"]
                destination = row["destination_computer"]

                source_known = int(source in host_id)
                destination_known = int(destination in host_id)

                source_embedding = (
                    z[host_id[source]] if source_known else zero
                )
                destination_embedding = (
                    z[host_id[destination]] if destination_known else zero
                )

                behavior = []
                for name in behavior_names:
                    value = float(row[name])
                    if name in count_names:
                        if value < 0:
                            raise ValueError(f"Negative count: {name}")
                        value = float(np.log1p(value))
                    behavior.append(value)

                observation = (
                    source_embedding.tolist()
                    + destination_embedding.tolist()
                    + behavior
                    + [source_known, destination_known]
                )

                if len(observation) != 44 or not np.isfinite(
                    observation
                ).all():
                    raise ValueError("Invalid A3C observation.")

                writer.writerow(
                    [row[name] for name in metadata_names]
                    + observation
                )

                counts["total"] += 1
                counts[row["split"]] += 1
                counts[
                    (row["split"], row["label_status"])
                ] += 1

                if not (source_known and destination_known):
                    counts["events_with_unknown_host"] += 1

        temporary_path.rename(output_path)

    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise

    report = {
        "dataset": "LANL cyber1 58-day sampled events",
        "observation_dimensions": 44,
        "observation_features": observation_names,
        "metadata_columns": list(metadata_names),
        "historical_graph_days": [0, 3],
        "gat_fitting_days": [4, 6],
        "gat_validation_day": 7,
        "historical_gat_hosts": len(hosts),
        "historical_graph_relationships": len(context),
        "observations": counts["total"],
        "events_with_unknown_host": counts[
            "events_with_unknown_host"
        ],
        "split_counts": {
            split: {
                label: counts[(split, label)]
                for label in ("known_redteam", "unlabeled")
            }
            for split in ("train", "validation", "test")
        },
        "labels_are_features": False,
        "unlabeled_is_verified_benign": False,
        "graph_representation": "frozen historical GAT",
        "mode": "passive_ids",
    }

    manifest_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps({
        key: value for key, value in report.items()
        if key != "observation_features"
    }, indent=2))

    return report
