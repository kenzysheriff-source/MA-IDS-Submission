
"""VirusTotal API client for MA-IDS Agent 4.

NIST SP 800-53 SI-7 aligned.
Passive IDS: hash lookups only, no file uploads or remediation.
"""

import os
from pathlib import Path

import requests
from dotenv import load_dotenv

from ma_ids.agents.file_integrity.signatures import (
    validate_sha256,
)


# Locate the project root and load the local environment file.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")


class VirusTotalClient:
    BASE_URL = "https://www.virustotal.com/api/v3/files"

    def __init__(self, api_key=None, timeout=10):
        self.api_key = api_key or os.environ.get("VT_API_KEY")
        self.timeout = timeout

        if not self.api_key:
            raise ValueError(
                "VirusTotal API key missing. "
                "Configure VT_API_KEY in your .env file."
            )

    def lookup(self, sha256):
        digest = validate_sha256(sha256)

        try:
            response = requests.get(
                f"{self.BASE_URL}/{digest}",
                headers={
                    "x-apikey": self.api_key,
                    "Accept": "application/json",
                },
                timeout=self.timeout,
            )

        except requests.RequestException:
            return {"status": "unavailable"}

        if response.status_code == 200:
            try:
                data = response.json()
                stats = data["data"]["attributes"]["last_analysis_stats"]

                malicious = stats["malicious"]
                suspicious = stats["suspicious"]

                if (
                    type(malicious) is not int
                    or type(suspicious) is not int
                    or malicious < 0
                    or suspicious < 0
                ):
                    raise ValueError("Invalid detection counts")

                return {
                    "status": "found",
                    "malicious": malicious,
                    "suspicious": suspicious,
                }

            except (KeyError, TypeError, ValueError):
                return {"status": "unavailable"}

        if response.status_code == 404:
            return {"status": "not_found"}

        if response.status_code == 429:
            return {"status": "rate_limited"}

        return {"status": "unavailable"}
