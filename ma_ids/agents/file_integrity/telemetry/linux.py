
from collections.abc import Mapping

import re
import shlex
from pathlib import PurePosixPath
from ma_ids.agents.file_integrity.integrity_engine import FileEvent


# Input must already be enriched by an audit event parser.
# These are normalized operation names, not raw auditd
# SYSCALL/PATH records.
SUPPORTED_OPERATIONS = {
    "create": "created",
    "modify": "modified",
    "delete": "deleted",
    "chmod": "permissions_changed",
    "chown": "permissions_changed",
}


def normalize_linux_audit(record: Mapping) -> FileEvent | None:
    """Convert a normalized Linux audit event to FileEvent.

    Expects a correlated event containing an explicit operation,
    file path and audit event identity.

    Does not infer an operation from raw syscall numbers.
    """

    if not isinstance(record, Mapping):
        raise TypeError("Expected a Linux audit event mapping")

    operation = str(record.get("operation") or "").lower().strip()
    action = SUPPORTED_OPERATIONS.get(operation)

    if action is None:
        return None

    event_id = str(record.get("event_id") or "").strip()
    endpoint_id = str(record.get("host") or "").strip()
    file_path = str(record.get("path") or "").strip()

    if not all((event_id, endpoint_id, file_path)):
        raise ValueError(
            "Linux audit event requires event_id, host and path"
        )

    return FileEvent(
        event_id=event_id,
        endpoint_id=endpoint_id,
        operating_system="linux",
        timestamp=str(record.get("timestamp") or ""),
        file_path=file_path,
        action=action,
        source="linux_audit_normalized",
        previous_sha256=None,
        current_sha256=None,
        signature_status="unknown",
    )



# Initial conservative parser for correlated raw auditd records.
# Only explicitly named syscalls are supported.
# Numeric syscall IDs require architecture-aware interpretation.

_AUDIT_HEADER = re.compile(
    r'\btype=(SYSCALL|PATH|CWD)\s+'
    r'msg=audit\((\d+(?:\.\d+)?):(\d+)\):'
)

_DELETE_SYSCALLS = {"unlink", "unlinkat", "rmdir"}
_PERMISSION_SYSCALLS = {
    "chmod", "fchmod", "fchmodat",
    "chown", "fchown", "lchown", "fchownat",
}

# Linux audit architecture c000003e = x86-64.
# Values are syscall identifiers, not threat labels.
_X86_64_SYSCALLS = {
    84: "rmdir",
    87: "unlink",
    90: "chmod",
    91: "fchmod",
    92: "chown",
    93: "fchown",
    94: "lchown",
    260: "fchownat",
    263: "unlinkat",
    268: "fchmodat",
    452: "fchmodat2",
}


def _resolve_audit_syscall(fields: dict) -> str | None:
    raw = str(fields.get("syscall", "")).strip().lower()

    # Named syscalls are accepted only when the name is
    # explicitly supported by this parser.
    if raw in _DELETE_SYSCALLS | _PERMISSION_SYSCALLS:
        return raw

    # Numeric values require a recognized architecture.
    if not raw.isdecimal():
        return None

    if str(fields.get("arch", "")).lower() != "c000003e":
        return None

    return _X86_64_SYSCALLS.get(int(raw))


def _parse_audit_line(line: str) -> dict | None:
    """Parse a recognized audit record without executing anything."""
    match = _AUDIT_HEADER.search(line)
    if not match:
        return None

    kind, timestamp, serial = match.groups()

    try:
        fields = {}
        payload = line[match.end():]

        for token in shlex.split(payload):
            if "=" in token:
                key, value = token.split("=", 1)
                fields[key] = value

    except ValueError:
        return None

    return {
        "type": kind,
        "timestamp": timestamp,
        "serial": serial,
        "fields": fields,
    }


def normalize_linux_audit_raw(
    lines: list[str],
    *,
    host: str,
) -> FileEvent | None:
    """Normalize ONE correlated audit event.

    Initial support:
      - successful named unlink/unlinkat/rmdir syscalls
      - successful named chmod/chown-family syscalls

    Requires a single unambiguous absolute target path.
    Does not infer numeric syscalls or verify log authenticity.
    """
    if not host or not host.strip():
        raise ValueError("Audit event host is required")

    parsed = [
        item
        for line in lines
        if (item := _parse_audit_line(line)) is not None
    ]

    if not parsed:
        return None

    identities = {
        (item["timestamp"], item["serial"])
        for item in parsed
    }

    if len(identities) != 1:
        raise ValueError(
            "Raw audit records have different event identities"
        )

    syscall_records = [
        item for item in parsed if item["type"] == "SYSCALL"
    ]

    if len(syscall_records) != 1:
        return None

    syscall_fields = syscall_records[0]["fields"]

    if syscall_fields.get("success") != "yes":
        return None

    syscall = _resolve_audit_syscall(syscall_fields)

    if syscall in _DELETE_SYSCALLS:
        action = "deleted"
        expected_types = {"DELETE"}

    elif syscall in _PERMISSION_SYSCALLS:
        action = "permissions_changed"
        expected_types = {"NORMAL"}

    else:
        # Numeric syscall IDs, open/openat, rename, etc.
        # need separate, carefully validated interpretation.
        return None

    candidates = set()

    for item in parsed:
        if item["type"] != "PATH":
            continue

        fields = item["fields"]

        if fields.get("nametype", "").upper() not in expected_types:
            continue

        name = fields.get("name", "")

        # Deliberately reject relative, missing,
        # and non-path values in this initial version.
        if not name.startswith("/"):
            continue

        if "/../" in name or name.endswith("/.."):
            continue

        candidates.add(str(PurePosixPath(name)))

    # No target, or several possible targets:
    # do not fabricate a file event.
    if len(candidates) != 1:
        return None

    timestamp, serial = next(iter(identities))

    return FileEvent(
        event_id=f"audit:{timestamp}:{serial}",
        endpoint_id=host.strip(),
        operating_system="linux",
        timestamp=timestamp,
        file_path=next(iter(candidates)),
        action=action,
        source="linux_audit_raw",
        previous_sha256=None,
        current_sha256=None,
        signature_status="unknown",
    )
