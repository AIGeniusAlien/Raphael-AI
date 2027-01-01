"""Exact local approval receipts and lifecycle reconciliation, not signatures.

A receipt is independent of the mutable source/chunk/FTS rows, but stored in
the same synthetic SQLite database. A privileged writer who alters every
copy and audit anchor can still defeat this check.
"""
import hashlib
import json
import re
from datetime import datetime

SCHEMA = """
CREATE TABLE IF NOT EXISTS dev_evidence_review_receipts (
 source_id INTEGER PRIMARY KEY,
 tenant TEXT NOT NULL,
 approval_json TEXT NOT NULL,
 approval_sha256 TEXT NOT NULL,
 state TEXT NOT NULL CHECK(state IN ('approved','revoked','superseded')),
 state_sha256 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS dev_evidence_receipts_tenant
 ON dev_evidence_review_receipts(tenant,source_id);
CREATE INDEX IF NOT EXISTS dev_evidence_review_audit_anchor
 ON dev_audit(tenant,event,resource_type,resource_id);
"""
EVENT = "record_evidence_review_receipt"
RESOURCE = "evidence_source"
STATES = {"approved", "revoked", "superseded"}
MAX_RECEIPT_BYTES = 16000
FIELDS = ("tenant", "url", "version", "version_sha256", "content_sha256",
          "snapshot_sha256", "created_by", "created_at", "reviewed_by", "reviewed_at")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def _hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _positive(value):
    return type(value) is int and value > 0


def _timestamp(value):
    if not isinstance(value, str) or len(value) > 80:
        return False
    try:
        parsed = datetime.fromisoformat(value)
        return parsed.tzinfo is not None
    except ValueError:
        return False


def approval_payload(source):
    """Use the actual immutable source version and server-selected reviewer."""
    return {"schema": 1, "source_id": source["id"], **{key: source[key] for key in FIELDS}}


def encode(payload):
    if (not isinstance(payload, dict) or set(payload) != set(FIELDS) | {"source_id", "schema"}
            or type(payload["schema"]) is not int or payload["schema"] != 1
            or not all(_positive(payload[key]) for key in ("source_id", "version", "created_by", "reviewed_by"))
            or not all(isinstance(payload[key], str) and 0 < len(payload[key]) <= limit
                       for key, limit in (("tenant", 200), ("url", 2048)))
            or not all(_timestamp(payload[key]) for key in ("created_at", "reviewed_at"))
            or not all(_hash(payload[key]) for key in ("version_sha256", "content_sha256"))
            or (payload["snapshot_sha256"] is not None and not _hash(payload["snapshot_sha256"]))):
        raise ValueError("Invalid approval receipt metadata.")
    raw = canonical(payload)
    if len(raw) > MAX_RECEIPT_BYTES:
        raise ValueError("Approval receipt exceeds size budget.")
    return raw, digest(raw)


def state_digest(approval_sha256, state):
    if not _hash(approval_sha256) or state not in STATES:
        raise ValueError("Invalid receipt disposition.")
    return digest(canonical({"approval_sha256": approval_sha256, "state": state}))


def verify(row):
    raw = row["approval_json"]
    if not isinstance(raw, str) or len(raw) > MAX_RECEIPT_BYTES:
        raise ValueError("Invalid approval receipt size.")
    payload = json.loads(raw)
    exact, pin = encode(payload)
    if (raw != exact or pin != row["approval_sha256"]
            or payload["source_id"] != row["source_id"] or payload["tenant"] != row["tenant"]
            or row["state_sha256"] != state_digest(pin, row["state"])):
        raise ValueError("Approval receipt integrity mismatch.")
    return payload


def verify_source(row, source):
    if row["state"] != "approved" or source["status"] != "approved" or verify(row) != approval_payload(source):
        raise ValueError("Exact approved version differs from recorded review.")


def reconcile(receipts, sources, anchors, *, require_current=True):
    """Compare all recorded receipt states/IDs, and every current approved ID.

    Sources are intentionally lightweight membership rows. Full exact version
    checks remain at matched/citation/dispatch boundaries, keeping unrelated
    nonmatching excerpt content out of search candidate verification.
    A narrowly scoped historical/migration caller may allow a never-pinned
    legacy active approval, but recorded receipt/anchor membership is still
    mandatory. Return verified immutable identity metadata for history checks.
    """
    states = {row["id"]: row["status"] for row in sources}
    recorded = {}
    for row in receipts:
        payload = verify(row)
        identifier = row["source_id"]
        if identifier in recorded or states.get(identifier) != row["state"]:
            raise ValueError("Receipt/source membership differs.")
        recorded[identifier] = (row["state"], payload)
    if require_current and {i for i, state in states.items() if state == "approved"} != {
            i for i, (state, _) in recorded.items() if state == "approved"}:
        raise ValueError("An approved source has no recorded receipt.")
    expected = {i: payload["reviewed_by"] for i, (_, payload) in recorded.items()}
    for anchor in anchors:
        identifier = anchor["resource_id"]
        if identifier not in expected or expected[identifier] != anchor["actor_id"]:
            raise ValueError("Receipt audit anchor differs.")
        del expected[identifier]
    if expected:
        raise ValueError("Receipt audit anchor missing.")
    return recorded


def verify_historical_source(recorded, source):
    """Verify exact historical receipt content regardless of disposition.

    Only accept the verified (state, payload) pair returned by reconcile().
    A closed receipt is not permission to retrieve or reapprove the excerpt.
    """
    state, payload = recorded
    if state != source["status"] or payload != approval_payload(source):
        raise ValueError("Exact historical version differs from recorded review.")
