"""Exact local source-intake header lineage, not source or clinical certification."""
import hashlib
import json
import re
from datetime import datetime

EVENT = "intake_evidence_source"
LEGACY_RESOURCE = "evidence_source"
PREFIX = "evidence_source_intake:v1:"
PINNED = "exact_intake_audit_recorded"
LEGACY = "legacy_intake_unpinned"
INVALID = "integrity_review_required"
MAX_HISTORY = 1000
FIELDS = ("id", "tenant", "url", "version", "version_sha256", "content_sha256",
          "snapshot_sha256", "created_by", "created_at")


def positive(value):
    return type(value) is int and value > 0


def digest_value(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def audit_resource(row):
    """Pin the original identity, version, content, discovery and submitter.

    Version/content hashes are independently reconstructed by excerpt checks
    before approval/deduplication. This deliberately excludes mutable review
    and monitoring fields. The same SQLite database stores this audit.
    """
    payload = {key: row[key] for key in FIELDS}
    if (not all(positive(payload[key]) for key in ("id", "version", "created_by"))
            or not all(isinstance(payload[key], str) and 0 < len(payload[key]) <= limit
                       for key, limit in (("tenant", 200), ("url", 2048), ("created_at", 80)))
            or not all(digest_value(payload[key]) for key in ("version_sha256", "content_sha256"))
            or (payload["snapshot_sha256"] is not None and not digest_value(payload["snapshot_sha256"]))
            or datetime.fromisoformat(payload["created_at"]).tzinfo is None):
        raise ValueError("Invalid source intake header.")
    raw = json.dumps({"schema": 1, **payload}, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return PREFIX + hashlib.sha256(raw.encode("ascii")).hexdigest()


def reconcile(headers, anchors, *, limit=MAX_HISTORY):
    """Return per-row state and tenant membership integrity, including orphans.

    Legacy generic intake events attest membership only; no historical digest
    is reconstructed or upgraded. A missing anchor is not a legacy review.
    """
    if len(headers) > limit or len(anchors) > limit:
        raise ValueError("Source intake history exceeds bounded inventory.")
    rows = {}
    for header in headers:
        identifier = header["id"]
        if not positive(identifier) or identifier in rows:
            raise ValueError("Invalid source intake membership.")
        rows[identifier] = []
    orphan = False
    for anchor in anchors:
        identifier = anchor["resource_id"]
        if not positive(identifier) or identifier not in rows:
            orphan = True
        else:
            rows[identifier].append(anchor)
    states = {}
    for header in headers:
        identifier = header["id"]
        matching = rows[identifier]
        state = INVALID
        try:
            expected = audit_resource(header)
            if (len(matching) == 1 and positive(matching[0]["actor_id"])
                    and matching[0]["actor_id"] == header["created_by"]):
                resource = matching[0]["resource_type"]
                if resource == expected:
                    state = PINNED
                elif resource == LEGACY_RESOURCE:
                    state = LEGACY
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
            pass
        states[identifier] = state
    return states, not orphan and all(state != INVALID for state in states.values())


WITHDRAW_EVENT = "revoke_evidence_source"
WITHDRAW_PREFIX = "evidence_source_withdrawal:v1:"  # pre-receipt exact audit
WITHDRAW_RECEIPT_PREFIX = "evidence_source_withdrawal:v2:"
WITHDRAW_MEMBERSHIP_PREFIX = "evidence_withdrawal_membership:v2:"
MAX_WITHDRAWALS = 4000

# Independent local copy of the terminal marker, not an external signature.
# No startup backfill: v1 and older generic events retain their actual basis.
WITHDRAWAL_SCHEMA = """
CREATE TABLE IF NOT EXISTS dev_evidence_withdrawal_receipts (
 source_id INTEGER PRIMARY KEY,
 tenant TEXT NOT NULL,
 actor_id INTEGER NOT NULL,
 resource_type TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS dev_evidence_withdrawal_receipts_tenant
 ON dev_evidence_withdrawal_receipts(tenant,source_id);
"""


def withdrawal_resource(header, actor_id, *, paired=False):
    """Bind the explicit withdrawal to the exact original source header."""
    if not positive(actor_id):
        raise ValueError("Invalid withdrawal actor.")
    raw = json.dumps({"schema": 2 if paired else 1, "intake": audit_resource(header), "actor_id": actor_id},
                     sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    prefix = WITHDRAW_RECEIPT_PREFIX if paired else WITHDRAW_PREFIX
    return prefix + hashlib.sha256(raw.encode("ascii")).hexdigest()


def withdrawal_membership_resource(header, actor_id):
    """Fail-safe terminal membership when the original header is damaged.

    This does not attest the damaged excerpt, intake hash or review history.
    """
    identifier, tenant = header["id"], header["tenant"]
    if (not positive(identifier) or not positive(actor_id)
            or not isinstance(tenant, str) or not 0 < len(tenant) <= 200):
        raise ValueError("Invalid withdrawal membership.")
    raw = json.dumps({"schema": 2, "source_id": identifier, "tenant": tenant, "actor_id": actor_id},
                     sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return WITHDRAW_MEMBERSHIP_PREFIX + hashlib.sha256(raw.encode("ascii")).hexdigest()


def withdrawal_integrity(headers, events, receipts=(), *, limit=MAX_WITHDRAWALS):
    """Require paired v2 audit/receipt membership even for never-reviewed items.

    Legacy generic and v1 records retain their original semantics, never
    silently acquire a receipt. Each new receipt must have exactly one matching
    v2 event and a terminal source. Either copy alone detects status rollback.
    """
    if len(events) > limit or len(receipts) > limit:
        raise ValueError("Source withdrawal history exceeds bounded inventory.")
    by_id = {row["id"]: row for row in headers}
    invalid = set()
    exact = set()
    legacy = set()
    paired = set()
    receipt_by_id = {}
    orphan = False
    for receipt in receipts:
        identifier = receipt["source_id"]
        if not positive(identifier) or identifier not in by_id:
            orphan = True
        elif identifier in receipt_by_id:
            invalid.add(identifier)
        else:
            receipt_by_id[identifier] = receipt
    for event in events:
        identifier = event["resource_id"]
        header = by_id.get(identifier)
        if header is None:
            orphan = True
            continue
        try:
            actor = event["actor_id"]
            if header["status"] != "revoked" or not positive(actor):
                raise ValueError("Withdrawal no longer terminal.")
            resource = event["resource_type"]
            if resource == LEGACY_RESOURCE:
                if identifier in exact or identifier in receipt_by_id:
                    raise ValueError("Mixed exact and legacy withdrawal events.")
                legacy.add(identifier)
                continue
            if not isinstance(resource, str) or identifier in exact or identifier in legacy:
                raise ValueError("Duplicate or mixed exact withdrawal.")
            receipt = receipt_by_id.get(identifier)
            if resource.startswith(WITHDRAW_PREFIX):
                if receipt is not None or resource != withdrawal_resource(header, actor):
                    raise ValueError("Invalid or downgraded v1 withdrawal marker.")
            else:
                expected = (withdrawal_membership_resource(header, actor)
                            if resource.startswith(WITHDRAW_MEMBERSHIP_PREFIX)
                            else withdrawal_resource(header, actor, paired=True))
                if (resource != expected or receipt is None
                        or receipt["tenant"] != header["tenant"]
                        or not positive(receipt["actor_id"]) or receipt["actor_id"] != actor
                        or receipt["resource_type"] != expected):
                    raise ValueError("Withdrawal receipt or event mismatch.")
                paired.add(identifier)
            exact.add(identifier)
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
            invalid.add(identifier)
    invalid.update(set(receipt_by_id) - paired)
    return invalid, orphan
