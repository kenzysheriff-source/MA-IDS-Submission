
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
import joblib


FILE_CODES = {11, 15, 23}


def hashes(df, columns):
    return pd.util.hash_pandas_object(
        df[columns], index=False
    ).to_numpy(dtype=np.uint64)


def counts(df):
    positives = int(df["class"].sum())
    return {
        "total": len(df),
        "positive": positives,
        "background": len(df) - positives
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output = Path(args.output)

    if output.exists():
        raise FileExistsError(
            f"Output exists: {output}"
        )

    train = pd.read_csv(
        args.train, encoding="utf-8-sig"
    )
    test = pd.read_csv(
        args.test, encoding="utf-8-sig"
    )

    if list(train.columns) != list(test.columns):
        raise ValueError("Train/test columns differ")

    # Select the file-related Sysmon events.
    train = train[
        train["event.code"].isin(FILE_CODES)
    ].copy()

    test = test[
        test["event.code"].isin(FILE_CODES)
    ].copy()

    # Exclude the label and redundant task field.
    features = [
        c for c in train.columns
        if c not in ("class", "task")
    ]

    for name, df in (("train", train), ("test", test)):
        if df.empty:
            raise ValueError(f"{name}: empty dataset")

        if df[features + ["class"]].isna().any().any():
            raise ValueError(f"{name}: missing values")

        if not all(
            pd.api.types.is_numeric_dtype(df[c])
            for c in features
        ):
            raise ValueError(
                f"{name}: nonnumeric features"
            )

        if not set(df["class"].unique()).issubset({0, 1}):
            raise ValueError(
                f"{name}: invalid class labels"
            )

    # Group identical feature vectors so they cannot
    # cross the internal training/validation split.
    train_hashes = hashes(train, features)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=args.seed
    )

    train_idx, val_idx = next(
        splitter.split(
            train,
            train["class"],
            groups=train_hashes
        )
    )

    fit_data = train.iloc[train_idx]
    val_data = train.iloc[val_idx]

    if (
        fit_data["class"].nunique() != 2
        or val_data["class"].nunique() != 2
    ):
        raise ValueError(
            "One split lacks a class; retry with another seed"
        )

    assert not (
        set(train_hashes[train_idx])
        & set(train_hashes[val_idx])
    )

    # Exclude published test rows with feature vectors
    # already present in the supplied training partition.
    test_hashes = hashes(test, features)

    overlap = np.isin(
        test_hashes,
        np.unique(train_hashes)
    )

    clean_test = test.iloc[np.flatnonzero(~overlap)]

    # Fit scaling only on the internal training subset.
    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        fit_data[features]
    ).astype(np.float32)

    def transform(df):
        return scaler.transform(
            df[features]
        ).astype(np.float32)

    output.mkdir(parents=True)

    np.savez_compressed(
        output / "file_focused.npz",
        X_train=X_train,
        y_train=fit_data["class"].to_numpy(dtype=np.int8),
        X_val=transform(val_data),
        y_val=val_data["class"].to_numpy(dtype=np.int8),
        X_test=transform(test),
        y_test=test["class"].to_numpy(dtype=np.int8),
        X_test_overlap_excluded=transform(clean_test),
        y_test_overlap_excluded=clean_test[
            "class"
        ].to_numpy(dtype=np.int8)
    )

    joblib.dump(
        scaler,
        output / "scaler.joblib"
    )

    manifest = {
        "dataset": "SILRAD",
        "experiment": "file_focused_event_detection",
        "file_event_codes": sorted(FILE_CODES),
        "features": features,
        "excluded_columns": ["task"],
        "train": counts(fit_data),
        "validation": counts(val_data),
        "published_test": counts(test),
        "overlap_excluded_test": counts(clean_test),
        "overlapping_test_rows": int(overlap.sum()),
        "limitations": (
            "No execution identifiers available. "
            "Exact-duplicate exclusion does not prove "
            "independence between training and testing."
        )
    }

    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
