
"""Passive Windows Sysmon file-event adapter for MA-IDS."""

from collections.abc import Mapping

from ma_ids.agents.file_integrity.integrity_engine import FileEvent
import xml.etree.ElementTree as ET

# Supported Sysmon file events.
# Event 2 (file creation time changed) and Event 15
# (alternate data stream creation) require separate handling.
SUPPORTED_EVENTS = {
    11: "created",
    23: "deleted",
    26: "deleted",
}


def normalize_windows_sysmon(record: Mapping) -> FileEvent | None:
    """Parse a normalized Sysmon EventData dictionary.

    Expected input:
        EventID, EventRecordID, Computer, UtcTime, TargetFilename

    This adapter does not read or modify endpoint files.
    """

    if not isinstance(record, Mapping):
        raise TypeError("Expected a Sysmon event mapping")

    try:
        event_code = int(record.get("EventID", -1))
    except (TypeError, ValueError):
        return None

    action = SUPPORTED_EVENTS.get(event_code)
    if action is None:
        return None

    path = str(record.get("TargetFilename") or "").strip()
    event_id = str(record.get("EventRecordID") or "").strip()
    computer = str(record.get("Computer") or "").strip()

    if not all((path, event_id, computer)):
        raise ValueError(
            "Sysmon file event requires TargetFilename, "
            "EventRecordID and Computer"
        )

    if event_id.lower() in ("none", "0"):
        raise ValueError("Invalid Windows event record ID")

    timestamp = str(record.get("UtcTime") or "").strip()

    return FileEvent(
        event_id=event_id,
        endpoint_id=computer,
        operating_system="windows",
        timestamp=timestamp,
        file_path=path,
        action=action,
        source="windows_sysmon",
        # Sysmon event metadata is not itself an
        # independent trusted hash-baseline comparison.
        previous_sha256=None,
        current_sha256=None,
        signature_status="unknown",
    )


def normalize_windows_sysmon_xml(xml_text: str) -> FileEvent | None:
    """Normalize one Windows Sysmon Event Log XML record.

    Supported Sysmon events: 11, 23, 26.

    Parses Microsoft Windows Event Log XML, including the
    default XML namespace.

    Does not verify XML authenticity or modify endpoint files.
    """

    if not isinstance(xml_text, str):
        raise TypeError("Expected Windows event XML text")

    if len(xml_text) > 1_000_000:
        raise ValueError("Sysmon XML exceeds size limit")

    namespace = {
        "e": "http://schemas.microsoft.com/win/2004/08/events/event"
    }

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError("Invalid Windows event XML") from exc

    expected_root = (
        "{http://schemas.microsoft.com/win/2004/08/events/event}"
        "Event"
    )

    if root.tag != expected_root:
        raise ValueError("Unexpected Windows event XML root")

    system = root.find("e:System", namespace)
    event_data = root.find("e:EventData", namespace)

    if system is None or event_data is None:
        raise ValueError(
            "Windows event requires System and EventData"
        )

    provider = system.find("e:Provider", namespace)

    if provider is None:
        raise ValueError("Missing Windows event provider")

    provider_name = provider.get("Name", "")

    if provider_name != "Microsoft-Windows-Sysmon":
        return None

    def required_system_text(tag):
        element = system.find(f"e:{tag}", namespace)
        if element is None or not element.text:
            raise ValueError(f"Missing Windows {tag}")
        return element.text.strip()

    event_id = required_system_text("EventID")

    try:
        code = int(event_id)
    except ValueError:
        return None

    if code not in SUPPORTED_EVENTS:
        return None

    record_id = required_system_text("EventRecordID")
    computer = required_system_text("Computer")

    channel_element = system.find("e:Channel", namespace)
    if (
        channel_element is None
        or channel_element.text is None
        or channel_element.text.strip()
        != "Microsoft-Windows-Sysmon/Operational"
    ):
        raise ValueError("Unexpected Windows event channel")

    fields = {}

    for item in event_data.findall("e:Data", namespace):
        name = item.get("Name")
        if not name:
            continue

        if name in fields:
            raise ValueError(
                f"Duplicate Sysmon EventData field: {name}"
            )

        fields[name] = item.text or ""

    # Do not use an XML field named EventID, Computer,
    # or EventRecordID to override trusted System metadata.
    record = {
        **fields,
        "EventID": code,
        "EventRecordID": record_id,
        "Computer": computer,
    }

    timestamp = fields.get("UtcTime", "").strip()

    if not timestamp:
        time_created = system.find(
            "e:TimeCreated", namespace
        )
        if time_created is not None:
            timestamp = time_created.get("SystemTime", "")

    record["UtcTime"] = timestamp

    event = normalize_windows_sysmon(record)

    if event is None:
        return None

    # Preserve the distinction between normalized dictionaries
    # and parsed Windows Event Log XML.
    from dataclasses import replace

    return replace(
        event,
        source="windows_sysmon_xml",
    )
