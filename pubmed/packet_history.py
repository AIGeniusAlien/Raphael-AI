"""Server-recorded intake lineage, not a clinical/evidence approval certificate."""
import hashlib
import json
import re

from pubmed.intake_packet import MAX_PACKET_ITEMS

MAX_HISTORY_PAGE = 20
MAX_PACKET_HISTORY = 1000
INTAKE_EVENT = "intake_evidence_source_packet"
LEGACY_RESOURCE = "evidence_source_packet"
PIN_PREFIX = LEGACY_RESOURCE + ":sha256:"
PINNED = "exact_intake_audit_recorded"
LEGACY = "legacy_manifest_unpinned"
MAX_MANIFEST_BYTES = 16000
STATUS = {"pending", "approved", "revoked", "superseded"}
ITEM_KEYS = {"source_id", "version", "version_sha256", "snapshot_sha256",
             "status_at_intake", "deduplicated"}


def _positive(value):
    return type(value) is int and value > 0


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def encode_manifest(packet_id, tenant, actor_id, created_at, items):
    """Bind the stored header and ordered source identities to a canonical hash."""
    if not (_positive(packet_id) and _positive(actor_id) and isinstance(tenant, str)
            and tenant and isinstance(created_at, str) and created_at):
        raise ValueError("Invalid packet header.")
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_PACKET_ITEMS:
        raise ValueError("Invalid packet count.")
    seen = set()
    for item in items:
        if (not isinstance(item, dict) or set(item) != ITEM_KEYS
                or not _positive(item["source_id"]) or not _positive(item["version"])
                or not _digest(item["version_sha256"]) or
                (item["snapshot_sha256"] is not None and not _digest(item["snapshot_sha256"]))
                or not isinstance(item["status_at_intake"], str)
                or item["status_at_intake"] not in STATUS
                or type(item["deduplicated"]) is not bool
                or (not item["deduplicated"] and item["status_at_intake"] != "pending")
                or item["source_id"] in seen):
            raise ValueError("Invalid packet item.")
        seen.add(item["source_id"])
    payload = {"schema": 1, "packet_id": packet_id, "tenant": tenant, "actor_id": actor_id,
               "created_at": created_at, "items": items}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ValueError("Invalid packet size.")
    return raw, hashlib.sha256(raw.encode()).hexdigest()


def verify_manifest(row):
    """Check exact serialized manifest, including row header and membership order."""
    raw = row["manifest_json"]
    if not isinstance(raw, str) or len(raw) > MAX_MANIFEST_BYTES:
        raise ValueError("Invalid manifest size.")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Invalid manifest.")
    canonical, digest = encode_manifest(row["id"], row["tenant"], row["actor_id"],
                                         row["created_at"], parsed["items"])
    if raw != canonical or row["manifest_sha256"] != digest:
        raise ValueError("Manifest integrity mismatch.")
    return parsed["items"]


def summary(row, items):
    dedup = sum(item["deduplicated"] for item in items)
    return {"packet_id": row["id"], "submitted_by_account_id": row["actor_id"], "created_at": row["created_at"],
            "manifest_sha256": row["manifest_sha256"], "item_count": len(items),
            "created_pending": len(items) - dedup, "deduplicated": dedup,
            "auto_approved": False, "indexed": False}


def audit_resource(digest):
    """Encode the exact new manifest digest in its separate intake audit row."""
    if not _digest(digest):
        raise ValueError("Invalid packet audit digest.")
    return PIN_PREFIX + digest


def reconcile_history(headers, anchors):
    """Check all tenant packet/audit membership, without reading excerpt bodies.

    A legacy intake event proves recorded membership only; the old manifest hash
    was not independently pinned. Do not silently upgrade such a record.
    """
    if len(headers) > MAX_PACKET_HISTORY or len(anchors) > MAX_PACKET_HISTORY:
        raise ValueError("Packet history exceeds bounded inventory.")
    expected = {}
    for header in headers:
        identifier = header["id"]
        if (not _positive(identifier) or identifier in expected
                or not _positive(header["actor_id"]) or not _digest(header["manifest_sha256"])):
            raise ValueError("Invalid packet header.")
        expected[identifier] = header
    result = {}
    for anchor in anchors:
        identifier = anchor["resource_id"]
        if not _positive(identifier) or identifier not in expected:
            raise ValueError("Unexpected packet audit membership.")
        header = expected.pop(identifier)
        if anchor["actor_id"] != header["actor_id"]:
            raise ValueError("Packet audit actor differs.")
        resource = anchor["resource_type"]
        if resource == audit_resource(header["manifest_sha256"]):
            result[identifier] = PINNED
        elif resource == LEGACY_RESOURCE:
            result[identifier] = LEGACY
        else:
            raise ValueError("Packet audit digest differs.")
    if expected:
        raise ValueError("Packet intake audit missing.")
    return result
