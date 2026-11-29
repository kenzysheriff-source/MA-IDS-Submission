
"""MA-IDS Agent 3: ADFA-LD n-gram SAC experiment.

- Scenario-level attack splits and trace-level normal splits
- Training-only syscall n-gram vocabulary
- SAC continuous risk scoring
- Logistic Regression comparison
- Validation-only model/threshold selection
- Window-level and trace-level evaluation
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import gymnasium as gym
import joblib
import numpy as np
from gymnasium import spaces
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
try:
    from scripts.prepare_adfa_splits import prepare_split_groups
except ModuleNotFoundError as exc:
    if exc.name != "scripts":
        raise
    from prepare_adfa_splits import prepare_split_groups
from scripts.syscall_encoder import make_gru_features


ROOT = Path("data/ADFA-LD/ADFA-LD")
NGRAM_SIZES = (3, 5, 7)
WINDOW = 30
MAX_WINDOWS = 64
EPISODE_LENGTH = 256
VOCAB_PER_N = 128


def files_in(folder):
    return sorted(
        p for p in folder.rglob("*.txt")
        if p.is_file() and "Zone.Identifier" not in str(p)
    )


def read_trace(path):
    values = path.read_text(errors="replace").split()
    try:
        return tuple(int(x) for x in values)
    except ValueError as exc:
        raise ValueError(f"Invalid syscall file: {path}") from exc


def trace_windows(seq):
    if len(seq) < WINDOW:
        return []
    starts = list(range(0, len(seq) - WINDOW + 1, WINDOW))
    if len(starts) > MAX_WINDOWS:
        take = np.linspace(
            0, len(starts) - 1, MAX_WINDOWS
        ).astype(int)
        starts = [starts[i] for i in take]
    return [tuple(seq[s:s + WINDOW]) for s in starts]


def split_sources(seed):
    rng = np.random.default_rng(seed)

    normal_train = files_in(ROOT / "Training_Data_Master")
    normal_holdout = files_in(ROOT / "Validation_Data_Master")

    if not normal_train or len(normal_holdout) < 2:
        raise RuntimeError("Missing normal training/validation traces")

    rng.shuffle(normal_holdout)
    midpoint = len(normal_holdout) // 2

    groups = {
        "train": [(p, 0, "Normal") for p in normal_train],
        "val": [(p, 0, "Normal") for p in normal_holdout[:midpoint]],
        "test": [(p, 0, "Normal") for p in normal_holdout[midpoint:]],
    }

    attacks = defaultdict(list)
    attack_root = ROOT / "Attack_Data_Master"

    for folder in sorted(attack_root.iterdir()):
        if folder.is_dir():
            category = folder.name.rsplit("_", 1)[0]
            attacks[category].append(folder)

    if not attacks:
        raise RuntimeError("No attack scenarios found")

    for category, folders in sorted(attacks.items()):
        folders = sorted(folders)
        rng.shuffle(folders)

        n = len(folders)
        if n < 3:
            raise RuntimeError(
                f"{category}: fewer than 3 scenario groups"
            )

        n_train = max(1, int(0.7 * n))
        n_val = max(1, int(0.1 * n))
        if n_train + n_val >= n:
            n_train, n_val = n - 2, 1

        partitions = {
            "train": folders[:n_train],
            "val": folders[n_train:n_train + n_val],
            "test": folders[n_train + n_val:],
        }

        print(category, {
            name: len(part) for name, part in partitions.items()
        })

        for split, selected in partitions.items():
            for folder in selected:
                for path in files_in(folder):
                    groups[split].append((path, 1, category))

    return groups

def load_data(groups):
    """Build trace-safe splits and remove exact cross-split duplicates."""
    data = {}
    manifest = []
    seen_hashes = {}
    duplicate_summary = defaultdict(int)

    # Fixed priority: training -> validation -> testing.
    for split in ("train", "val", "test"):
        records = groups[split]
        X, y, category, trace_id = [], [], [], []

        for path, label, cat in records:
            seq = read_trace(path)

            digest = hashlib.sha256(
                np.asarray(seq, dtype=np.int32).tobytes()
            ).hexdigest()

            # Prevent identical traces from crossing splits.
            if digest in seen_hashes:
                previous_split = seen_hashes[digest]

                if previous_split != split:
                    duplicate_summary[
                        (previous_split, split)
                    ] += 1
                    continue

                # Also skip repeated traces inside one split.
                duplicate_summary[(split, split)] += 1
                continue

            seen_hashes[digest] = split

            w = trace_windows(seq)
            if not w:
                continue

            identity = str(path)

            manifest.append({
                "split": split,
                "path": identity,
                "label": int(label),
                "category": cat,
                "windows": len(w),
                "sha256": digest,
            })

            X.extend(w)
            y.extend([label] * len(w))
            category.extend([cat] * len(w))
            trace_id.extend([identity] * len(w))

        if not X:
            raise RuntimeError(
                f"No usable windows remain in {split}"
            )

        data[split] = {
            "sequences": X,
            "y": np.asarray(y, dtype=np.int8),
            "category": np.asarray(category),
            "trace_id": np.asarray(trace_id),
        }

    print("\n=== Duplicate trace summary ===")
    if duplicate_summary:
        for (origin, destination), count in sorted(
            duplicate_summary.items()
        ):
            print(
                f"{origin} -> {destination}: "
                f"{count} duplicate traces removed"
            )
    else:
        print("No duplicate traces found.")

    # Verify that no full-trace hashes cross partitions.
    split_hashes = defaultdict(set)

    for row in manifest:
        split_hashes[row["split"]].add(row["sha256"])

    for left, right in (
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ):
        overlap = split_hashes[left] & split_hashes[right]

        if overlap:
            raise RuntimeError(
                f"Data leakage remains: {left} vs {right}, "
                f"{len(overlap)} duplicate traces"
            )

    print("Cross-split duplicate check: PASSED")

    return data, manifest


def ngrams(seq, n):
    return (
        tuple(seq[i:i + n])
        for i in range(len(seq) - n + 1)
    )


def build_vocabulary(train_sequences):
    """Only training windows contribute to feature selection."""
    vocab = {}

    for n in NGRAM_SIZES:
        counts = Counter()
        for seq in train_sequences:
            counts.update(ngrams(seq, n))

        chosen = sorted(
            counts.items(),
            key=lambda item: (-item[1], item[0])
        )[:VOCAB_PER_N]

        vocab[n] = [term for term, _ in chosen]
        print(f"{n}-grams selected: {len(vocab[n])}")

    return vocab


def transform(sequences, vocab):
    lookups = {}
    offset = 0

    for n in NGRAM_SIZES:
        lookups[n] = {
            term: offset + i
            for i, term in enumerate(vocab[n])
        }
        offset += len(vocab[n])

    X = np.zeros(
        (len(sequences), offset), dtype=np.float32
    )

    for row, seq in enumerate(sequences):
        for n in NGRAM_SIZES:
            lookup = lookups[n]
            denominator = max(len(seq) - n + 1, 1)

            for term in ngrams(seq, n):
                index = lookup.get(term)
                if index is not None:
                    X[row, index] += 1.0 / denominator

    return X


class RiskEnv(gym.Env):
    """Continuous risk scoring; action-independent next state."""

    def __init__(self, X, y, seed):
        super().__init__()
        self.X = X
        self.y = y
        self.rng = np.random.default_rng(seed)
        self.position = 0
        self.current = 0

        self.observation_space = spaces.Box(
            -np.inf, np.inf,
            shape=(X.shape[1],),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(1,), dtype=np.float32,
        )

    def sample_observation(self):
        self.current = int(
            self.rng.integers(0, len(self.y))
        )
        return self.X[self.current]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.position = 0
        return self.sample_observation(), {}

    def step(self, action):
        risk = float(np.clip(action[0], 0, 1))
        label = int(self.y[self.current])

        # Weighted squared-error reward for risk scoring.
        weight = 2.0 if label else 1.0
        reward = -weight * (risk - label) ** 2

        self.position += 1
        done = self.position >= EPISODE_LENGTH

        observation = (
            np.zeros(
                self.observation_space.shape,
                dtype=np.float32,
            )
            if done else self.sample_observation()
        )

        return observation, reward, done, False, {}


def sac_scores(model, X):
    outputs = []
    for start in range(0, len(X), 4096):
        action, _ = model.predict(
            X[start:start + 4096],
            deterministic=True,
        )
        outputs.append(np.asarray(action).reshape(-1))
    return np.concatenate(outputs)


def measure(y, scores, threshold):
    pred = (scores >= threshold).astype(int)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y, pred, average="binary",
            zero_division=0,
        )
    )

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_positive_rate": float(
            fp / max(1, fp + tn)
        ),
        "pr_auc": (
            float(average_precision_score(y, scores))
            if len(np.unique(y)) == 2 else None
        ),
        "tp": int(tp), "fp": int(fp),
        "fn": int(fn), "tn": int(tn),
    }


def choose_threshold(y, scores):
    candidates = np.unique(np.r_[
        0.5,
        np.quantile(scores, np.linspace(0, 1, 201)),
    ])

    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in candidates:
        f1 = measure(y, scores, threshold)["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)

    return best_threshold


def trace_scores(data, scores):
    """Maximum risk among windows belonging to each trace."""
    by_trace = {}

    for tid, label, category, score in zip(
        data["trace_id"],
        data["y"],
        data["category"],
        scores,
    ):
        if tid not in by_trace:
            by_trace[tid] = {
                "label": int(label),
                "category": str(category),
                "score": float(score),
            }
        else:
            by_trace[tid]["score"] = max(
                by_trace[tid]["score"],
                float(score),
            )

    rows = list(by_trace.values())
    return (
        np.asarray([r["label"] for r in rows]),
        np.asarray([r["score"] for r in rows]),
        rows,
    )


def category_report(data, scores, threshold):
    result = {}

    for cat in np.unique(data["category"]):
        mask = data["category"] == cat
        result[str(cat)] = {
            "windows": int(mask.sum()),
            "flag_rate": float(
                (scores[mask] >= threshold).mean()
            ),
        }

    return result


class SaveBest(BaseCallback):
    def __init__(self, X, y, path, interval):
        super().__init__()
        self.X = X
        self.y = y
        self.path = str(path)
        self.interval = interval
        self.best = float("-inf")
        self.history = []

    def _on_step(self):
        if self.num_timesteps % self.interval != 0:
            return True

        scores = sac_scores(self.model, self.X)
        ap = float(average_precision_score(self.y, scores))

        row = {
            "step": int(self.num_timesteps),
            "validation_pr_auc": ap,
        }
        self.history.append(row)
        print(f"Step {self.num_timesteps}: val PR-AUC={ap:.4f}")

        if ap > self.best:
            self.best = ap
            self.model.save(self.path)

        return True


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timesteps", type=int, default=5000)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument(
        "--encoder",
        choices=["ngram", "gru"],
        default="ngram",
    )
    parser.add_argument(
        "--gru-epochs",
        type=int,
        default=15,
    )

    args = parser.parse_args()

    if args.timesteps <= 0 or args.eval_interval <= 0:
        parser.error("Timesteps and eval interval must be positive")

    rng = np.random.default_rng(args.seed)

    output = (
        Path("results/adfa_ld_encoder_comparison")
        / args.encoder
        / "privilege_escalation"
        / f"seed{args.seed}"
    )

    output.mkdir(parents=True, exist_ok=True)

    print("Loading frozen ADFA-LD dataset...")

    groups = prepare_split_groups(
        root=ROOT,
        split_seed=42,
        out="data/processed/adfa_ld_frozen",
    )

    data, manifest = load_data(groups)

    (output / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    for name in ("train", "val", "test"):
        d = data[name]
        print(
            f"{name}: "
            f"{len(d['y'])} windows, "
            f"{int(d['y'].sum())} attacks, "
            f"{len(set(d['trace_id']))} traces"
        )

    # ---------------------------------------
    # FEATURE EXTRACTION
    # ---------------------------------------

    if args.encoder == "ngram":
        print("\nUsing n-gram feature representation...")

        vocab = build_vocabulary(
            data["train"]["sequences"]
        )

        vocab_json = {
            str(n): [list(x) for x in terms]
            for n, terms in vocab.items()
        }

        (output / "vocabulary.json").write_text(
            json.dumps(vocab_json, indent=2)
        )

        X_train = transform(
            data["train"]["sequences"], vocab
        )

        X_val = transform(
            data["val"]["sequences"], vocab
        )

    else:
        print("\nTraining GRU syscall encoder...")

        (
            X_train,
            X_val,
            gru_model,
            gru_vocab,
            gru_device,
        ) = make_gru_features(
            data=data,
            output=output,
            seed=args.seed,
            epochs=args.gru_epochs,
        )

    # ---------------------------------------
    # NORMALIZATION
    # ---------------------------------------

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        X_train
    ).astype(np.float32)

    X_val = scaler.transform(
        X_val
    ).astype(np.float32)

    joblib.dump(
        scaler,
        output / "scaler.joblib",
    )

    y_train = data["train"]["y"]
    y_val = data["val"]["y"]

    if len(np.unique(y_train)) != 2:
        raise RuntimeError(
            "Training split must contain both classes"
        )

    if len(np.unique(y_val)) != 2:
        raise RuntimeError(
            "Validation split must contain both classes"
        )

    print("\nFeature dimensions:", X_train.shape[1])
    print("Training windows:", len(X_train))
    print("Validation windows:", len(X_val))

    # ---------------------------------------
    # LOGISTIC REGRESSION BASELINE
    # ---------------------------------------

    print("\nTraining Logistic Regression baseline...")

    baseline = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=args.seed,
    )

    baseline.fit(X_train, y_train)

    joblib.dump(
        baseline,
        output / "logistic_baseline.joblib",
    )

    baseline_val = baseline.predict_proba(X_val)[:, 1]

    baseline_threshold = choose_threshold(
        y_val,
        baseline_val,
    )

    # ---------------------------------------
    # SAC TRAINING
    # ---------------------------------------

    print("\nTraining SAC...")

    env = Monitor(
        RiskEnv(X_train, y_train, args.seed)
    )

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=50000,
        learning_starts=1000,
        batch_size=128,
        gamma=0.0,
        tau=0.005,
        ent_coef="auto",
        policy_kwargs={
            "net_arch": [128, 128]
        },
        seed=args.seed,
        device="cpu",
        verbose=1,
    )

    # Evaluate checkpoints on ALL validation windows.
    # Keep test data outside model selection.
    callback = SaveBest(
        X_val,
        y_val,
        output / "best_checkpoint",
        args.eval_interval,
    )

    model.learn(
        total_timesteps=args.timesteps,
        callback=callback,
    )

    if not (output / "best_checkpoint.zip").exists():
        model.save(output / "best_checkpoint")

    # ---------------------------------------
    # LOAD BEST SAC CHECKPOINT
    # ---------------------------------------

    sac = SAC.load(
        output / "best_checkpoint",
        device="cpu",
    )

    sac_val = sac_scores(sac, X_val)

    sac_threshold = choose_threshold(
        y_val,
        sac_val,
    )

    best_checkpoint_step = (
        max(
            callback.history,
            key=lambda row: row["validation_pr_auc"],
        )["step"]
        if callback.history
        else args.timesteps
    )

    # ---------------------------------------
    # VALIDATION RESULTS ONLY
    # ---------------------------------------

    validation_results = {
        "experiment": "adfa_ld_encoder_comparison",
        "encoder": args.encoder,
        "seed": args.seed,
        "split_seed": 42,
        "timesteps": args.timesteps,
        "best_sac_checkpoint_step": best_checkpoint_step,
        "feature_dimensions": int(X_train.shape[1]),
        "SAC": measure(
            y_val,
            sac_val,
            sac_threshold,
        ),
        "LogisticRegression": measure(
            y_val,
            baseline_val,
            baseline_threshold,
        ),
        "sac_threshold": float(sac_threshold),
        "baseline_threshold": float(baseline_threshold),
        "sac_checkpoint_history": callback.history,
    }

    (output / "validation_metrics.json").write_text(
        json.dumps(validation_results, indent=2)
    )

    print("\n=== VALIDATION COMPARISON ===")
    print(json.dumps(validation_results, indent=2))

    print("\nBest SAC checkpoint:", best_checkpoint_step)
    print("Validation experiment complete.")
    print("Results saved to:", output)

    env.close()


if __name__ == "__main__":
    main()
