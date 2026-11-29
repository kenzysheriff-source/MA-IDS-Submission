import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from gymnasium import spaces
from sklearn.preprocessing import RobustScaler
from stable_baselines3.common.monitor import Monitor

from ma_ids.config.settings import load_settings
from ma_ids.agents.behavior_analyst import BehaviorAnalystAgent

SOURCE = Path("data/cert_behavior_v1/behavior_windows.csv")
OUT = Path("results/agent2_cert_ppo_pilot_v1")

FEATURES = [
    "logon_events", "logoff_events",
    "device_connects", "device_disconnects",
    "http_events", "email_events",
    "file_events", "off_hours_ratio",
]

SEED = 42
STEPS = (25000, 50000, 100000)
BUDGET = 0.01
RATIO = 20


class CertProxyEnv(gym.Env):
    """
    PPO contextual-bandit-like environment.

    Label 1: confirmed-positive CERT window.
    Label 0: sampled UNLABELED window, not verified benign.

    Rewards are experimental proxy utilities, not ground truth.
    """
    metadata = {"render_modes": []}

    def __init__(self, X, labels, seed=42, episode_length=256):
        super().__init__()
        self.X = np.asarray(X, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.rng = np.random.default_rng(seed)
        self.episode_length = episode_length
        self.pos = np.flatnonzero(self.labels == 1)
        self.unl = np.flatnonzero(self.labels == 0)

        if not len(self.pos) or not len(self.unl):
            raise ValueError("Both training evidence groups required")

        self.observation_space = spaces.Box(
            -np.inf, np.inf,
            shape=(self.X.shape[1],),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.t = 0
        # Sample at the same 1:20 positive/unlabeled
        # approximate ratio as our RF comparison.
        is_positive = self.rng.random(
            self.episode_length
        ) < (1 / (RATIO + 1))

        self.indices = np.empty(self.episode_length, dtype=int)
        self.indices[is_positive] = self.rng.choice(
            self.pos, size=int(is_positive.sum()), replace=True
        )
        self.indices[~is_positive] = self.rng.choice(
            self.unl, size=int((~is_positive).sum()), replace=True
        )
        return self.X[self.indices[0]], {}

    def step(self, action):
        label = int(self.labels[self.indices[self.t]])
        action = int(action)

        # Positive: reward detecting confirmed suspicious activity.
        # Unlabeled: modest penalty for creating alerts,
        # without asserting that an alert is false.
        if label == 1:
            reward = 5.0 if action == 1 else -5.0
        else:
            reward = -0.5 if action == 1 else 0.0

        self.t += 1
        terminated = self.t >= self.episode_length
        obs = (
            np.zeros(self.observation_space.shape, np.float32)
            if terminated else self.X[self.indices[self.t]]
        )

        return obs, reward, terminated, False, {
            "evidence_group": label
        }


def features(frame):
    X = frame[FEATURES].to_numpy(dtype=np.float32).copy()
    X[:, :7] = np.log1p(np.maximum(X[:, :7], 0))
    return X


def scores(model, X):
    result = []
    with torch.no_grad():
        for start in range(0, len(X), 4096):
            batch = torch.as_tensor(
                X[start:start + 4096],
                dtype=torch.float32,
                device=model.device,
            )
            probs = model.policy.get_distribution(
                batch
            ).distribution.probs[:, 1]
            result.append(probs.cpu().numpy())

    return np.concatenate(result)


def evaluate(frame, score_array):
    positive = frame["label_status"].eq(
        "confirmed_positive"
    ).to_numpy()
    unlabeled = ~positive

    background = np.sort(score_array[unlabeled])[::-1]
    allowed = int(np.floor(BUDGET * len(background)))

    cutoff = np.float32(background[allowed])
    threshold = float(np.nextafter(
        cutoff, np.float32(np.inf)
    ))

    predicted = score_array >= threshold

    return {
        "threshold": threshold,
        "confirmed_total": int(positive.sum()),
        "confirmed_detected": int((positive & predicted).sum()),
        "confirmed_coverage": float(predicted[positive].mean()),
        "unlabeled_total": int(unlabeled.sum()),
        "unlabeled_alerts": int((unlabeled & predicted).sum()),
        "unlabeled_alert_rate": float(predicted[unlabeled].mean()),
        "total_alerts": int(predicted.sum()),
    }


def main():
    if OUT.exists():
        raise FileExistsError(
            f"Experiment already exists: {OUT}"
        )

    torch.set_num_threads(4)
    df = pd.read_csv(SOURCE)
    df["day"] = pd.to_datetime(df["day"])

    days = np.sort(df["day"].unique())
    train_end = days[int(len(days) * .60)]
    val_end = days[int(len(days) * .80)]

    train = df[df["day"] < train_end]
    val = df[
        (df["day"] >= train_end) &
        (df["day"] < val_end)
    ]

    scaler = RobustScaler()
    train_unlabeled = train[
        train["label_status"] == "unlabeled_background"
    ]
    scaler.fit(features(train_unlabeled))

    X_train = scaler.transform(features(train)).astype(np.float32)
    X_val = scaler.transform(features(val)).astype(np.float32)

    y_proxy = train["label_status"].eq(
        "confirmed_positive"
    ).to_numpy(dtype=np.int64)

    env = Monitor(CertProxyEnv(X_train, y_proxy, SEED))
    settings = load_settings()
    agent = BehaviorAnalystAgent(settings)
    model = agent._new_model(env, SEED)

    OUT.mkdir(parents=True)

    print("=== AGENT 2 CERT PPO PILOT ===", flush=True)
    print("Training windows:", len(train))
    print("Validation windows:", len(val))
    print("Confirmed training positives:", int(y_proxy.sum()))
    print("Reward: positive FLAG +5, ALLOW -5")
    print("Reward: unlabeled FLAG -0.5, ALLOW 0")
    print("Training ratio: approximately 1 positive to 20 unlabeled")
    print("Model selection: validation only", flush=True)

    results = {}
    previous = 0

    for target in STEPS:
        model.learn(
            total_timesteps=target - previous,
            reset_num_timesteps=False,
        )

        ckpt = OUT / f"ppo_{target}.zip"
        model.save(str(ckpt))

        metrics = evaluate(val, scores(model, X_val))
        results[str(target)] = {
            "checkpoint": str(ckpt),
            "validation": metrics,
        }

        print(
            f"\n=== {target} STEPS ===\n"
            + json.dumps(metrics, indent=2),
            flush=True,
        )
        previous = target

    winner = max(
        results,
        key=lambda step: (
            results[step]["validation"]["confirmed_coverage"],
            -results[step]["validation"]["unlabeled_alert_rate"],
        ),
    )

    report = {
        "experiment": "CERT PPO weak-supervision pilot",
        "seed": SEED,
        "training_steps": STEPS,
        "features": FEATURES,
        "selected_steps": winner,
        "checkpoints": results,
        "test_evaluated": False,
        "limitations": [
            "Unlabeled windows are not verified benign",
            "Rewards are proxy utilities, not ground truth",
            "Action-independent transitions",
            "This is not a temporal control environment",
            "Policy scores are not calibrated malicious probabilities",
            "Single-seed exploratory PPO pilot",
        ],
    }

    (OUT / "validation_results.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\n=== FROZEN VALIDATION SELECTION ===")
    print("Best checkpoint:", results[winner]["checkpoint"])
    print(json.dumps(results[winner]["validation"], indent=2))
    print("Saved:", OUT / "validation_results.json")


if __name__ == "__main__":
    main()
