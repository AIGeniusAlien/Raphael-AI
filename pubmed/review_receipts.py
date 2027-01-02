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
RESOURCE = "evidence_source"  # legacy membership-only audit
APPROVAL_PREFIX = "evidence_review:v1:"
CLOSE_EVENT = "close_evidence_review_receipt"
CLOSE_PREFIX = "evidence_review_close:v1:"
EXACT = "exact_approval_audit_recorded"
LEGACY = "legacy_approval_audit_unpinned"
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


def approval_resource(pin):
    if not _hash(pin):
        raise ValueError("Invalid approval audit digest.")
    return APPROVAL_PREFIX + pin


def closure_resource(pin, state, actor_id, created_at):
    if (state not in {"superseded", "revoked"} or not _hash(pin)
            or (actor_id is not None and not _positive(actor_id)) or not _timestamp(created_at)):
        raise ValueError("Invalid review closure audit.")
    value = {"schema": 1, "approval_sha256": pin, "state": state,
             "actor_id": actor_id, "created_at": created_at}
    return CLOSE_PREFIX + state + ":" + digest(canonical(value))


def verify_anchors(row, payload, anchors, closures):
    """Verify an exact original review and ordered terminal transitions.

    A legacy generic approval marker has no original digest. Historical closed
    legacy receipts may lack closure events; never reconstruct them at startup.
    New exact approvals must have a closure marker for a terminal receipt.
    """
    if (len(anchors) != 1 or anchors[0]["resource_id"] != row["source_id"]
            or anchors[0]["actor_id"] != payload["reviewed_by"]):
        raise ValueError("Review receipt audit anchor differs.")
    resource = anchors[0]["resource_type"]
    if resource == approval_resource(row["approval_sha256"]):
        status = EXACT
    elif resource == RESOURCE:
        status = LEGACY
    else:
        raise ValueError("Original approval digest differs.")
    if len(closures) > 2:
        raise ValueError("Too many review closure events.")
    states = []
    for event in closures:
        resource = event["resource_type"]
        if event["resource_id"] != row["source_id"] or not isinstance(resource, str):
            raise ValueError("Review closure membership differs.")
        state = next((s for s in ("superseded", "revoked") if
                      resource == closure_resource(row["approval_sha256"], s,
                                                   event["actor_id"], event["created_at"])), None)
        if state is None:
            raise ValueError("Review closure digest differs.")
        states.append(state)
    allowed = {"approved": [()], "superseded": [("superseded",)],
               "revoked": [("revoked",), ("superseded", "revoked")]}[row["state"]]
    if tuple(states) not in allowed and not (status == LEGACY and not states):
        raise ValueError("Review closure history differs from receipt state.")
    return status


def reconcile(receipts, sources, anchors, closures=(), *, require_current=True):
    """Compare complete bounded receipt, source, approval and closure membership.

    Full exact source-content checks remain at the matched/citation/dispatch
    boundaries. A legacy active approval may be allowed by historical callers,
    but recorded receipt and audit membership must always agree.
    """
    states = {row["id"]: row["status"] for row in sources}
    recorded = {}
    by_approval, by_closure = {}, {}
    for events, target in ((anchors, by_approval), (closures, by_closure)):
        for event in events:
            target.setdefault(event["resource_id"], []).append(event)
    for row in receipts:
        payload = verify(row)
        identifier = row["source_id"]
        if identifier in recorded or states.get(identifier) != row["state"]:
            raise ValueError("Receipt/source membership differs.")
        verify_anchors(row, payload, by_approval.pop(identifier, []), by_closure.pop(identifier, []))
        recorded[identifier] = (row["state"], payload)
    if require_current and {i for i, state in states.items() if state == "approved"} != {
            i for i, (state, _) in recorded.items() if state == "approved"}:
        raise ValueError("An approved source has no recorded receipt.")
    if by_approval or by_closure:
        raise ValueError("Orphan review audit membership.")
    return recorded


def verify_historical_source(recorded, source):
    """Verify exact historical receipt content regardless of disposition.

    Only accept the verified (state, payload) pair returned by reconcile().
    A closed receipt is not permission to retrieve or reapprove the excerpt.
    """
    state, payload = recorded
    if state != source["status"] or payload != approval_payload(source):
        raise ValueError("Exact historical version differs from recorded review.")
