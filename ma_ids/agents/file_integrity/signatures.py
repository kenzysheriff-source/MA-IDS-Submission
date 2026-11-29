"""Local SHA-256 reference checker for MA-IDS Agent 4.

Passive detection only. No blocking or file modification.
"""

import csv
from dataclasses import asdict, dataclass
from pathlib import Path


CATEGORIES = {"known_malicious", "known_software"}
HEX = set("0123456789abcdef")


def validate_sha256(value):
    if not isinstance(value, str):
        raise ValueError("SHA-256 must be a string")

    value = value.strip().lower()

    if len(value) != 64 or any(ch not in HEX for ch in value):
        raise ValueError("Invalid SHA-256 value")

    return value


@dataclass(frozen=True)
class SignatureFinding:
    status: str
    sha256: str | None
    matched_sources: tuple[str, ...]
    alert: bool
    reasons: tuple[str, ...]
    mode: str = "passive_ids"

    def to_dict(self):
        return asdict(self)


class HashReferenceChecker:

    def __init__(self, entries):
        self.entries = {}

        for sha256, category, source in entries:
            digest = validate_sha256(sha256)

            if category not in CATEGORIES:
                raise ValueError(f"Invalid category: {category}")

            if not isinstance(source, str) or not source.strip():
                raise ValueError("Reference source is required")

            self.entries.setdefault(digest, []).append(
                (category, source.strip())
            )

    @classmethod
    def from_csv(cls, path):
        entries = []

        with Path(path).open(
            newline="", encoding="utf-8-sig"
        ) as stream:

            reader = csv.DictReader(stream)
            required = {"sha256", "category", "source"}

            if not required.issubset(reader.fieldnames or []):
                raise ValueError("Missing reference CSV columns")

            for row in reader:
                entries.append((
                    row["sha256"],
                    row["category"],
                    row["source"],
                ))

        return cls(entries)

    def check(self, current_sha256):
        if current_sha256 is None:
            return SignatureFinding(
                "unavailable", None, (), False, ()
            )

        digest = validate_sha256(current_sha256)
        matches = self.entries.get(digest, [])

        sources = tuple(
            sorted({source for _, source in matches})
        )

        categories = {
            category for category, _ in matches
        }

        if "known_malicious" in categories:
            return SignatureFinding(
                "known_malicious",
                digest,
                sources,
                True,
                ("malicious_hash_reference_match",),
            )

        if "known_software" in categories:
            return SignatureFinding(
                "known_software",
                digest,
                sources,
                False,
                (),
            )

        return SignatureFinding(
            "unknown", digest, (), False, ()
        )