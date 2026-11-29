
"""Supervised GRU feature encoder for the ADFA-LD SAC detector.

Fit vocabulary and encoder using training traces only.
Select the encoder checkpoint using validation PR-AUC.
Return frozen embeddings for downstream SAC training.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class SyscallGRU(nn.Module):
    def __init__(self, vocab_size, embed_dim=32, hidden_dim=64):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embed_dim, padding_idx=0
        )
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.classifier = nn.Linear(hidden_dim, 1)

    def encode(self, x):
        embedded = self.embedding(x)
        _, hidden = self.gru(embedded)
        return hidden[-1]

    def forward(self, x):
        features = self.encode(x)
        return self.classifier(features).squeeze(-1)


def build_vocabulary(train_sequences):
    values = sorted({
        int(token)
        for seq in train_sequences
        for token in seq
    })

    # 0 = padding, 1 = unseen syscall ID
    return {
        token: index + 2
        for index, token in enumerate(values)
    }


def encode_ids(sequences, vocabulary):
    if not sequences:
        raise ValueError("No syscall sequences provided")

    length = len(sequences[0])
    result = np.zeros(
        (len(sequences), length), dtype=np.int64
    )

    for i, sequence in enumerate(sequences):
        if len(sequence) != length:
            raise ValueError("Windows have different lengths")

        result[i] = [
            vocabulary.get(int(token), 1)
            for token in sequence
        ]

    return result


@torch.no_grad()
def predict_logits(model, X, device, batch_size=512):
    model.eval()
    outputs = []

    for start in range(0, len(X), batch_size):
        batch = torch.from_numpy(
            X[start:start + batch_size]
        ).to(device)

        logits = model(batch)
        outputs.append(logits.cpu().numpy())

    return np.concatenate(outputs)


@torch.no_grad()
def extract_embeddings(model, X, device, batch_size=512):
    model.eval()
    outputs = []

    for start in range(0, len(X), batch_size):
        batch = torch.from_numpy(
            X[start:start + batch_size]
        ).to(device)

        features = model.encode(batch)
        outputs.append(features.cpu().numpy())

    return np.concatenate(outputs).astype(np.float32)


def train_gru_encoder(
    train_sequences,
    y_train,
    val_sequences,
    y_val,
    output,
    seed=42,
    epochs=15,
    batch_size=256,
    learning_rate=1e-3,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Using CPU keeps the initial experiment reproducible
    # across WSL installations.
    device = torch.device("cpu")
    torch.set_num_threads(min(torch.get_num_threads(), 4))

    vocabulary = build_vocabulary(train_sequences)

    X_train = encode_ids(train_sequences, vocabulary)
    X_val = encode_ids(val_sequences, vocabulary)

    (output / "syscall_vocabulary.json").write_text(
        json.dumps(
            {str(key): val for key, val in vocabulary.items()},
            indent=2,
        )
    )

    train_labels = np.asarray(y_train, dtype=np.float32)
    val_labels = np.asarray(y_val, dtype=np.int64)

    positive = int(train_labels.sum())
    negative = len(train_labels) - positive

    if positive == 0 or negative == 0:
        raise RuntimeError("Both classes required for GRU training")
    if len(np.unique(val_labels)) != 2:
        raise RuntimeError("Both classes required for GRU validation")

    dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(train_labels),
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    model = SyscallGRU(
        vocab_size=len(vocabulary) + 2,
        embed_dim=32,
        hidden_dim=64,
    ).to(device)

    loss_function = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            negative / positive,
            dtype=torch.float32,
            device=device,
        )
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate
    )

    best_ap = float("-inf")
    best_epoch = None
    history = []
    checkpoint = output / "best_gru_encoder.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0

        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(batch_x)
            loss = loss_function(logits, batch_y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )
            optimizer.step()

            total_loss += float(loss.item()) * len(batch_x)
            total_examples += len(batch_x)

        logits = predict_logits(model, X_val, device)

        # Average precision depends on ranking only;
        # logits are valid scores for this purpose.
        ap = float(
            average_precision_score(val_labels, logits)
        )

        train_loss = total_loss / max(total_examples, 1)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_pr_auc": ap,
        })

        print(
            f"GRU epoch {epoch:02d}/{epochs} | "
            f"loss={train_loss:.4f} | "
            f"val PR-AUC={ap:.4f}",
            flush=True,
        )

        if ap > best_ap:
            best_ap = ap
            best_epoch = epoch

            torch.save({
                "model_state_dict": model.state_dict(),
                "vocab_size": len(vocabulary) + 2,
                "embed_dim": 32,
                "hidden_dim": 64,
                "best_epoch": best_epoch,
                "validation_pr_auc": best_ap,
            }, checkpoint)

    # Load only our locally created state dictionary.
    saved = torch.load(
        checkpoint, map_location=device,
        weights_only=True,
    )
    model.load_state_dict(saved["model_state_dict"])
    model.eval()

    (output / "gru_training_history.json").write_text(
        json.dumps(history, indent=2)
    )

    print(
        f"\nBest GRU epoch: {best_epoch} | "
        f"Validation PR-AUC: {best_ap:.4f}"
    )

    return model, vocabulary, device


def make_gru_features(
    data,
    output,
    seed=42,
    epochs=15,
):
    """Accept data produced by load_data() in the SAC script."""
    model, vocab, device = train_gru_encoder(
        train_sequences=data["train"]["sequences"],
        y_train=data["train"]["y"],
        val_sequences=data["val"]["sequences"],
        y_val=data["val"]["y"],
        output=output,
        seed=seed,
        epochs=epochs,
    )

    features = {}

    for split in ("train", "val"):
        X_ids = encode_ids(
            data[split]["sequences"], vocab
        )
        features[split] = extract_embeddings(
            model, X_ids, device
        )

    print(
        "GRU representation dimensions:",
        features["train"].shape[1],
    )

    return features["train"], features["val"], model, vocab, device
