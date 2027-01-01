"""Exact durable local quarantine history, not clinical or external clearance.

Receipts live in the same synthetic SQLite database as observations and audit
events. They detect missing/rewritten individual records, not an adversary
capable of rewriting all copies or restoring the entire database.
"""
import json
import re
from pubmed.monitoring import compare_observation, timestamp, validated_metadata
from pubmed.provenance import sha256
from pubmed.review_receipts import canonical, digest

SCHEMA = """
CREATE TABLE IF NOT EXISTS dev_evidence_quarantine_receipts (
 source_id INTEGER PRIMARY KEY,
 tenant TEXT NOT NULL,
 quarantine_json TEXT NOT NULL,
 quarantine_sha256 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS dev_evidence_quarantines_tenant
 ON dev_evidence_quarantine_receipts(tenant,source_id);
"""
EVENT = "metadata_changed_quarantined"
RECEIPT_EVENT = "record_evidence_quarantine_receipt"
LEGACY_EVENT = "reconcile_legacy_quarantine_receipt"
RESOURCE = "evidence_observation"
MAX_RECEIPTS = 1000
MAX_RECEIPT_BYTES = 16000
MAX_SNAPSHOT_BYTES = 32768
MAX_HISTORY_BYTES = 32 * 1024 * 1024
BASES = {"confirmed_observation", "legacy_audit_reconciled"}
FIELDS = {"schema", "basis", "tenant", "source_id", "observation_id", "url",
          "version_sha256", "original_snapshot_sha256", "snapshot_sha256",
          "review_approval_sha256", "reviewed_by", "reviewed_at",
          "recorded_by", "recorded_at", "observed_at", "audit_id", "audit_at"}


def _hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _positive(value):
    return type(value) is int and value > 0


def encode(payload):
    if (not isinstance(payload, dict) or set(payload) != FIELDS
            or type(payload["schema"]) is not int or payload["schema"] != 1
            or payload["basis"] not in BASES
            or not all(_positive(payload[k]) for k in ("source_id", "observation_id", "reviewed_by", "recorded_by", "audit_id"))
            or not all(isinstance(payload[k], str) and 0 < len(payload[k]) <= limit
                       for k, limit in (("tenant", 200), ("url", 2048)))
            or not all(_hash(payload[k]) for k in ("version_sha256", "original_snapshot_sha256", "snapshot_sha256"))
            or (payload["review_approval_sha256"] is not None and not _hash(payload["review_approval_sha256"]))
            or (payload["basis"] == "confirmed_observation" and payload["review_approval_sha256"] is None)):
        raise ValueError("Invalid quarantine receipt.")
    for key in ("reviewed_at", "recorded_at", "observed_at", "audit_at"):
        timestamp(payload[key])
    raw = canonical(payload)
    if len(raw) > MAX_RECEIPT_BYTES:
        raise ValueError("Quarantine receipt exceeds size budget.")
    return raw, digest(raw)


def verify(row):
    raw = row["quarantine_json"]
    if not isinstance(raw, str) or len(raw) > MAX_RECEIPT_BYTES:
        raise ValueError("Invalid quarantine receipt size.")
    payload = json.loads(raw)
    exact, pin = encode(payload)
    if (raw != exact or pin != row["quarantine_sha256"]
            or payload["source_id"] != row["source_id"] or payload["tenant"] != row["tenant"]):
        raise ValueError("Quarantine receipt identity or digest mismatch.")
    return payload


def _snapshot(raw, pin):
    if (not isinstance(raw, str) or len(raw.encode("utf-8")) > MAX_SNAPSHOT_BYTES
            or not _hash(pin) or sha256(raw) != pin):
        raise ValueError("Quarantine snapshot is missing or altered.")
    return json.loads(raw)


def payload(row, anchor, basis, approval_pin):
    """Capture the exact existing changed-metadata observation and audit event."""
    original = _snapshot(row["original_snapshot_json"], row["original_snapshot_sha256"])
    candidate = _snapshot(row["snapshot_json"], row["snapshot_sha256"])
    identity, _, _ = validated_metadata(original)
    if (row["source_status"] != "revoked" or row["outcome"] != EVENT
            or row["source_version_sha256"] != row["version_sha256"]
            or row["recorder_tenant"] != row["tenant"] or row["reviewer_tenant"] != row["tenant"]
            or anchor["resource_id"] != row["source_id"] or anchor["actor_id"] != row["recorded_by"]
            or anchor["tenant"] != row["tenant"] or identity[2] != row["url"]
            or compare_observation(original, candidate) != (EVENT, row["observed_at"])):
        raise ValueError("Quarantine observation/audit lineage differs.")
    return {"schema": 1, "basis": basis, "tenant": row["tenant"],
            "source_id": row["source_id"], "observation_id": row["id"], "url": row["url"],
            "version_sha256": row["version_sha256"], "original_snapshot_sha256": row["original_snapshot_sha256"],
            "snapshot_sha256": row["snapshot_sha256"], "review_approval_sha256": approval_pin,
            "reviewed_by": row["reviewed_by"], "reviewed_at": row["reviewed_at"],
            "recorded_by": row["recorded_by"], "recorded_at": row["recorded_at"],
            "observed_at": row["observed_at"], "audit_id": anchor["id"], "audit_at": anchor["created_at"]}


def indexed(rows, key):
    result = {}
    for row in rows:
        identifier = row[key]
        if not _positive(identifier) or identifier in result or len(result) >= MAX_RECEIPTS:
            raise ValueError("Missing, duplicate or excessive quarantine history.")
        result[identifier] = row
    return result


def reconcile(observations, anchors, receipts, receipt_events, *, legacy=False):
    """Every quarantine has exactly one audit event and (after migration) receipt."""
    obs = indexed(observations, "source_id")
    audit = indexed(anchors, "resource_id")
    pins = indexed(receipts, "source_id")
    events = indexed(receipt_events, "resource_id")
    if (set(obs) != set(audit) or (not legacy and
            (set(obs) != set(pins) or {row["id"] for row in obs.values()} != set(events)))
            or (legacy and (pins or events))):
        raise ValueError("Quarantine membership differs from recorded audit/receipt history.")
    return obs, audit, pins, events


def verify_event(receipt, event):
    """The independent receipt-created marker cannot masquerade as migration."""
    expected = RECEIPT_EVENT if receipt["basis"] == "confirmed_observation" else LEGACY_EVENT
    actor = receipt["recorded_by"] if expected == RECEIPT_EVENT else None
    if (event["resource_id"] != receipt["observation_id"] or event["tenant"] != receipt["tenant"]
            or event["event"] != expected or event["actor_id"] != actor):
        raise ValueError("Quarantine receipt audit marker differs.")
