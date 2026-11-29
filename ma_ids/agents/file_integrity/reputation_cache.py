
"""Persistent VirusTotal reputation cache for MA-IDS Agent 4.

Stores successful reputation reports only.
Does not modify monitored endpoint files.
"""

import sqlite3
import time
from pathlib import Path
from typing import Callable

from ma_ids.agents.file_integrity.signatures import (
    validate_sha256,
)


class CachedVirusTotalLookup:
    def __init__(
        self,
        lookup: Callable[[str], dict],
        database_path: str,
        ttl_seconds: int = 86400,
    ):
        if ttl_seconds <= 0:
            raise ValueError("Cache TTL must be positive")

        self.lookup = lookup
        self.database_path = Path(database_path)
        self.ttl_seconds = ttl_seconds

        self.database_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        with self._connect() as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS reputation_cache (
                    sha256 TEXT PRIMARY KEY,
                    malicious INTEGER NOT NULL,
                    suspicious INTEGER NOT NULL,
                    fetched_at REAL NOT NULL
                )
                """
            )

    def _connect(self):
        return sqlite3.connect(
            self.database_path,
            timeout=10,
        )

    def __call__(self, sha256: str) -> dict:
        digest = validate_sha256(sha256)
        now = time.time()

        with self._connect() as db:
            row = db.execute(
                """
                SELECT malicious, suspicious, fetched_at
                FROM reputation_cache
                WHERE sha256 = ?
                """,
                (digest,),
            ).fetchone()

        if row is not None:
            malicious, suspicious, fetched_at = row

            if (
                0 <= now - fetched_at < self.ttl_seconds
            ):
                return {
                    "status": "found",
                    "malicious": malicious,
                    "suspicious": suspicious,
                }

        # Expired or absent report: use the live API.
        response = self.lookup(digest)

        if not isinstance(response, dict):
            return {"status": "unavailable"}

        if response.get("status") != "found":
            # Never cache unavailable, not_found,
            # or rate_limited as a clean verdict.
            return response

        malicious = response.get("malicious")
        suspicious = response.get("suspicious")

        if (
            type(malicious) is not int
            or type(suspicious) is not int
            or malicious < 0
            or suspicious < 0
        ):
            return {"status": "unavailable"}

        with self._connect() as db:
            db.execute(
                """
                INSERT OR REPLACE INTO reputation_cache
                    (sha256, malicious, suspicious, fetched_at)
                VALUES (?, ?, ?, ?)
                """,
                (digest, malicious, suspicious, now),
            )

        return response
