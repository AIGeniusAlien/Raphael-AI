"""Exact local routine observation history, not clinical currency or signatures."""
import json
import re
from pubmed.monitoring import compare_observation, timestamp, validated_metadata
from pubmed.provenance import sha256
from pubmed.review_receipts import canonical, digest

SCHEMA = """
CREATE TABLE IF NOT EXISTS dev_evidence_monitor_receipts (
 observation_id INTEGER PRIMARY KEY,
 source_id INTEGER NOT NULL,
 tenant TEXT NOT NULL,
 receipt_json TEXT NOT NULL,
 receipt_sha256 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS dev_evidence_monitor_receipts_source
 ON dev_evidence_monitor_receipts(tenant,source_id,observation_id);
"""
EVENT = "metadata_unchanged"
NEW = "record_evidence_monitor_receipt"
LEGACY = "reconcile_legacy_monitor_receipt"
RESOURCE = "evidence_source"
MAX_ROWS = 100
MAX_SNAPSHOT_BYTES = 32768
MAX_RECEIPT_BYTES = 16000
FIELDS = {"schema","basis","tenant","source_id","observation_id","url","version_sha256",
          "original_snapshot_sha256","snapshot_sha256","observed_at","recorded_by","recorded_at",
          "audit_id","audit_at","marker_id","marker_at"}


def positive(value):
    return type(value) is int and value > 0


def pin(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}",value) is not None


def snapshot(raw, expected):
    if (not isinstance(raw,str) or len(raw.encode("utf-8")) > MAX_SNAPSHOT_BYTES
            or not pin(expected) or sha256(raw) != expected):
        raise ValueError("Invalid monitoring snapshot.")
    return json.loads(raw)


def encode(value):
    if (not isinstance(value,dict) or set(value)!=FIELDS or type(value["schema"]) is not int
            or value["schema"]!=1 or value["basis"] not in {"confirmed_observation","legacy_audit_reconciled"}
            or not all(positive(value[k]) for k in ("source_id","observation_id","recorded_by","audit_id","marker_id"))
            or not all(isinstance(value[k],str) and 0<len(value[k])<=limit
                       for k,limit in (("tenant",200),("url",2048)))
            or not all(pin(value[k]) for k in ("version_sha256","original_snapshot_sha256","snapshot_sha256"))):
        raise ValueError("Invalid routine monitoring receipt.")
    for k in ("observed_at","recorded_at","audit_at","marker_at"):
        timestamp(value[k])
    raw=canonical(value)
    if len(raw)>MAX_RECEIPT_BYTES:
        raise ValueError("Monitoring receipt exceeds bound.")
    return raw,digest(raw)


def verify(row):
    raw=row["receipt_json"]
    if not isinstance(raw,str) or len(raw)>MAX_RECEIPT_BYTES:
        raise ValueError("Invalid receipt size.")
    value=json.loads(raw)
    exact,expected=encode(value)
    if (raw!=exact or expected!=row["receipt_sha256"] or
            any(value[k]!=row[k] for k in ("source_id","observation_id","tenant"))):
        raise ValueError("Monitoring receipt identity or digest differs.")
    return value


def observations(source, rows, anchors):
    """Match every routine observation to its original audit and chronological lineage."""
    if len(rows)!=len(anchors) or len(rows)>MAX_ROWS:
        raise ValueError("Routine observation/audit membership differs.")
    if not rows:
        return []
    original=snapshot(source["snapshot_json"],source["snapshot_sha256"])
    identity,_,_=validated_metadata(original)
    if (identity[2]!=source["url"] or source["status"] not in {"approved","revoked","superseded"}
            or not source["reviewed_by"] or not source["reviewed_at"]):
        raise ValueError("Routine history has no reviewed source identity.")
    prior=None
    previous_id=previous_audit=0
    result=[]
    for row,anchor in zip(rows,anchors):
        candidate=snapshot(row["snapshot_json"],row["snapshot_sha256"])
        if (not positive(row["id"]) or row["id"]<=previous_id or not positive(anchor["id"])
                or anchor["id"]<=previous_audit or row["source_id"]!=source["id"]
                or row["version_sha256"]!=source["version_sha256"] or row["outcome"]!=EVENT
                or row["recorder_tenant"]!=source["tenant"] or anchor["tenant"]!=source["tenant"]
                or anchor["resource_id"]!=source["id"] or anchor["actor_id"]!=row["recorded_by"]
                or timestamp(anchor["created_at"])<timestamp(row["recorded_at"])
                or compare_observation(original,candidate,prior)!=(EVENT,row["observed_at"])):
            raise ValueError("Routine observation lineage differs.")
        prior=row["observed_at"]
        previous_id,previous_audit=row["id"],anchor["id"]
        result.append({"schema":1,"tenant":source["tenant"],"source_id":source["id"],
            "observation_id":row["id"],"url":source["url"],"version_sha256":source["version_sha256"],
            "original_snapshot_sha256":source["snapshot_sha256"],"snapshot_sha256":row["snapshot_sha256"],
            "observed_at":prior,"recorded_by":row["recorded_by"],"recorded_at":row["recorded_at"],
            "audit_id":anchor["id"],"audit_at":anchor["created_at"]})
    # A later confirmed change cannot predate a previously recorded routine
    # observation. Never derive a current monitor from reordered history.
    if source["last_observation_outcome"]==EVENT:
        if (source["last_observed_at"]!=prior or source["last_snapshot_sha256"]!=rows[-1]["snapshot_sha256"]):
            raise ValueError("Latest routine observation differs.")
    elif (source["last_observation_outcome"]!="metadata_changed_quarantined"
            or timestamp(source["last_observed_at"])<=timestamp(prior)):
        raise ValueError("Routine observation order differs.")
    return result


def completed(value, marker, basis):
    event=NEW if basis=="confirmed_observation" else LEGACY
    actor=value["recorded_by"] if event==NEW else None
    if (marker["event"]!=event or marker["tenant"]!=value["tenant"]
            or marker["resource_id"]!=value["source_id"] or marker["actor_id"]!=actor
            or timestamp(marker["created_at"])<timestamp(value["audit_at"])):
        raise ValueError("Monitoring receipt marker differs.")
    result={**value,"basis":basis,"marker_id":marker["id"],"marker_at":marker["created_at"]}
    encode(result)
    return result


def reconcile(values, receipts, markers):
    """No missing/extra receipt or marker may masquerade as no observations."""
    if not len(values)==len(receipts)==len(markers)<=MAX_ROWS:
        raise ValueError("Routine receipt/marker membership differs.")
    stored={row["observation_id"]:verify(row) for row in receipts}
    audit={row["id"]:row for row in markers}
    if len(stored)!=len(receipts) or len(audit)!=len(markers):
        raise ValueError("Duplicate routine history.")
    for value in values:
        prior=stored.pop(value["observation_id"])
        marker=audit.pop(prior["marker_id"])
        if completed(value,marker,prior["basis"])!=prior:
            raise ValueError("Exact routine history differs from receipt.")
    if stored or audit:
        raise ValueError("Unexpected routine history.")
