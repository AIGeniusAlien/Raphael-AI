"""Reviewed local evidence intake and real lexical retrieval for synthetic development.

No source is fetched, seeded, or declared medically/legally verified. A clinician
attests permission and reviews the supplied excerpt before it can be retrieved.
This SQLite FTS5 backend is lexical search, not an embedding or hybrid model.
"""

import asyncio
import hashlib
import ipaddress
import os
import time
import threading
import json
import re
from datetime import date, datetime, timezone
from typing import Literal
from urllib.parse import parse_qsl, urlsplit, urlunsplit

from fastapi import APIRouter, Depends, HTTPException, Request, Query, Path
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, field_validator, model_validator
from sqlalchemy import text

from database import execute_sqlite_script
from dev_portal import _require_synthetic, COOKIE_NAME
from pubmed.provenance import DiscoveryReceipts, sha256, publication_safety_concern
from pubmed.excerpt_integrity import chunks as _chunks, version_digest, chunk_id as excerpt_chunk_id, verified_chunks, verify_chunk
from pubmed.intake_packet import validate_packet, MAX_PACKET_ITEMS, MAX_PACKET_WIRE_BYTES
from pubmed.packet_history import (
    encode_manifest, verify_manifest, summary as packet_summary, MAX_HISTORY_PAGE,
    STATUS as PACKET_STATUS, MAX_PACKET_HISTORY, INTAKE_EVENT, PINNED as PACKET_PINNED,
    audit_resource as packet_audit_resource, reconcile_history as reconcile_packet_history,
)
from pubmed.source_identity import pubmed_record_identity, clinvar_record_identity, clinicaltrial_record_identity
from pubmed.monitoring import compare_observation, monitor_summary, validated_metadata
from pubmed.trial_quarantine import confirmed_trial_change, trial_replacement_matches
from pubmed.topic_scope import (require_scope, snapshot_scope, inventory_template, empty_counts,
                                MAX_LINKED_VERSIONS, SQL_SCOPE_FILTER)
from pubmed import review_receipts, quarantine_receipts, monitor_receipts, source_intake_audit
from pubmed.concern_review import (
    DISPOSITIONS, MAX_REVIEWS_PER_CONCERN, exact_review_binding, independent_account, positive_quarantine,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS dev_evidence_sources (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 tenant TEXT NOT NULL,
 url TEXT NOT NULL,
 version INTEGER NOT NULL,
 title TEXT NOT NULL,
 body TEXT NOT NULL,
 content_sha256 TEXT NOT NULL,
 version_sha256 TEXT NOT NULL,
 license_declaration TEXT NOT NULL,
 permission_attested INTEGER NOT NULL CHECK(permission_attested=1),
 tier TEXT NOT NULL,
 source_type TEXT NOT NULL,
 org TEXT NOT NULL,
 jurisdiction TEXT NOT NULL,
 source_date TEXT,
 evidence_strength TEXT,
 status TEXT NOT NULL CHECK(status IN ('pending','approved','revoked','superseded')),
 created_by INTEGER NOT NULL REFERENCES dev_users(id),
 created_at TEXT NOT NULL,
 reviewed_by INTEGER REFERENCES dev_users(id),
 reviewed_at TEXT,
 UNIQUE(tenant,url,version),
 UNIQUE(tenant,url,version_sha256)
);
CREATE TABLE IF NOT EXISTS dev_evidence_source_packets (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 tenant TEXT NOT NULL,
 actor_id INTEGER NOT NULL REFERENCES dev_users(id),
 created_at TEXT NOT NULL,
 manifest_json TEXT NOT NULL,
 manifest_sha256 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS dev_evidence_packets_tenant ON dev_evidence_source_packets(tenant,id);
CREATE TABLE IF NOT EXISTS dev_evidence_discovery (
 source_id INTEGER PRIMARY KEY REFERENCES dev_evidence_sources(id),
 snapshot_json TEXT NOT NULL,
 snapshot_sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dev_evidence_observations (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 source_id INTEGER NOT NULL REFERENCES dev_evidence_sources(id),
 version_sha256 TEXT NOT NULL,
 snapshot_json TEXT NOT NULL,
 snapshot_sha256 TEXT NOT NULL,
 observed_at TEXT NOT NULL,
 outcome TEXT NOT NULL CHECK(outcome IN ('metadata_unchanged','metadata_changed_quarantined')),
 recorded_by INTEGER NOT NULL REFERENCES dev_users(id),
 recorded_at TEXT NOT NULL,
 UNIQUE(source_id,snapshot_sha256)
);
CREATE INDEX IF NOT EXISTS dev_evidence_observations_source ON dev_evidence_observations(source_id,id);
CREATE TABLE IF NOT EXISTS dev_evidence_concern_reviews (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 observation_id INTEGER NOT NULL REFERENCES dev_evidence_observations(id),
 version_sha256 TEXT NOT NULL,
 snapshot_sha256 TEXT NOT NULL,
 disposition TEXT NOT NULL CHECK(disposition IN ('hold_supported','insufficient_information_keep_hold','further_authorized_review_needed')),
 reviewed_by INTEGER NOT NULL REFERENCES dev_users(id),
 reviewed_at TEXT NOT NULL,
 UNIQUE(observation_id,reviewed_by)
);
CREATE TABLE IF NOT EXISTS dev_evidence_chunks (
 chunk_id TEXT PRIMARY KEY,
 source_id INTEGER NOT NULL REFERENCES dev_evidence_sources(id),
 ordinal INTEGER NOT NULL,
 body TEXT NOT NULL,
 UNIQUE(source_id,ordinal)
);
CREATE VIRTUAL TABLE IF NOT EXISTS dev_evidence_fts USING fts5(
 chunk_id UNINDEXED, title, body
);
CREATE INDEX IF NOT EXISTS dev_evidence_sources_tenant ON dev_evidence_sources(tenant,status);
CREATE INDEX IF NOT EXISTS dev_evidence_chunks_source ON dev_evidence_chunks(source_id);
CREATE INDEX IF NOT EXISTS dev_source_intake_audit ON dev_audit(tenant,event,resource_id)
 WHERE event='intake_evidence_source';
"""


def init_knowledge_schema(engine):
    _require_synthetic(engine)
    with engine.begin() as c:
        c.exec_driver_sql("BEGIN IMMEDIATE")
        execute_sqlite_script(c, SCHEMA)
        execute_sqlite_script(c, review_receipts.SCHEMA)
        execute_sqlite_script(c, source_intake_audit.WITHDRAWAL_SCHEMA)
        _init_quarantine_receipts(c)
        _init_monitor_receipts(c)
        from medical_terms import init_terms
        init_terms(c)
        _reconcile_pubmed_alias_holds(c)
        _reconcile_clinvar_alias_requirements(c)
        _reconcile_trial_alias_quarantines(c)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _url(value):
    if any(ord(character) <= 32 for character in value):
        raise ValueError("Source URL cannot contain whitespace or controls.")
    parsed = urlsplit(value)
    try:
        port = parsed.port
    except ValueError:
        raise ValueError("Invalid source URL port.")
    host = (parsed.hostname or "").lower().rstrip(".")
    # Raphael development never ingests proprietary Beam material. Keep this
    # boundary at the URL validator so manual and packet intake fail closed
    # before any excerpt is persisted or indexed.
    blocked_proprietary_hosts = {"beamtx.com", "beamtherapeutics.com"}
    if host in blocked_proprietary_hosts or any(host.endswith("." + blocked) for blocked in blocked_proprietary_hosts):
        raise ValueError("Proprietary Beam Therapeutics sources are not authorized for Raphael ingestion.")
    if parsed.scheme != "https" or parsed.username is not None or parsed.password is not None or port not in (None, 443):
        raise ValueError("Use a public HTTPS source URL without credentials or custom ports.")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise ValueError("Use a public source hostname, not an IP address.")
    labels = host.split(".")
    if len(labels) < 2 or any(not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in labels):
        raise ValueError("Use a valid public source hostname.")
    if labels[-1] in {"local", "localhost", "internal", "invalid", "test"}:
        raise ValueError("Private/local source hostnames are not accepted.")
    if any(key.lower() in {"key", "api_key", "token", "access_token", "auth", "signature", "password"}
           for key, _ in parse_qsl(parsed.query)):
        raise ValueError("Do not include credentials or signed access tokens in source URLs.")
    return urlunsplit(("https", host, parsed.path or "/", parsed.query, parsed.fragment))


class SourceIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=300)
    url: str = Field(min_length=8, max_length=2048)
    content: str = Field(min_length=10, max_length=200000)
    license_declaration: str = Field(min_length=8, max_length=2000)
    permission_attested: StrictBool
    tier: Literal["A", "B", "C", "D"] = "D"
    source_type: str = Field(default="manually_supplied_excerpt", min_length=1, max_length=100)
    org: str = Field(min_length=1, max_length=200)
    jurisdiction: str = Field(default="Unspecified", min_length=1, max_length=100)
    source_date: date | None = None
    evidence_strength: Literal["high", "moderate", "low", "very_low"] | None = None
    discovery_receipt: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{43}$")

    @field_validator("url")
    @classmethod
    def public_url(cls, value):
        return _url(value)

    @field_validator("permission_attested")
    @classmethod
    def permission_required(cls, value):
        if value is not True:
            raise ValueError("Attest that this supplied excerpt may be stored and used.")
        return value

    @field_validator("source_date")
    @classmethod
    def not_future(cls, value):
        if value is not None and value > datetime.now(timezone.utc).date():
            raise ValueError("Publication date cannot be in the future.")
        return value

    @model_validator(mode="after")
    def registered_source_identity(self):
        """Bind registered evidence families to official registry hosts."""
        registered_hosts = {
            "pubmed": {"pubmed.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov"},
            "clinvar": {"www.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov"},
            "clinicaltrials": {"clinicaltrials.gov", "www.clinicaltrials.gov"},
        }
        hosts = registered_hosts.get(self.source_type.lower())
        if hosts is None:
            return self
        host = (urlsplit(self.url).hostname or "").lower().rstrip(".")
        if host not in hosts and not any(host.endswith("." + allowed) for allowed in hosts):
            raise ValueError(f"{self.source_type} source must use its authorized registry hostname.")
        return self


class SourcePacketIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sources: list[SourceIn] = Field(min_length=1, max_length=MAX_PACKET_ITEMS)
    confirm_pending_only: StrictBool


class SourceReviewIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    provenance_reviewed: StrictBool = False


class SourceVersionCheckIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class ClinVarVersionCandidateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    discovery_receipt: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$")


class ObservationIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    discovery_receipt: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$")
    confirm_quarantine_if_changed: StrictBool


class ConcernReviewIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    snapshot_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    disposition: Literal["hold_supported", "insufficient_information_keep_hold", "further_authorized_review_needed"]
    confirm_review_without_clearance: StrictBool


class DiscoveryIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    specialty: str = Field(min_length=1, max_length=100)
    limit: StrictInt = Field(default=10, ge=1, le=20)


class DiscoveryScopeIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: Literal["pubmed", "clinvar", "clinicaltrials"]
    topic: str = Field(min_length=1, max_length=100)


class SearchIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=12, ge=1, le=30)
    use_terms: StrictBool = False
    discovery_scope: DiscoveryScopeIn | None = None


def _checked_chunks(source):
    try:
        return verified_chunks(source)
    except (ValueError, TypeError, KeyError):
        raise HTTPException(409, "Stored excerpt integrity requires review.") from None


def _checked_chunk(source, expected, ordinal, body, identifier):
    try:
        verify_chunk(source, expected, ordinal, body, identifier)
    except (ValueError, TypeError, KeyError):
        raise HTTPException(409, "Stored excerpt chunk integrity requires review.") from None


def _check_all_chunks(c, source):
    expected = _checked_chunks(source)
    stored = c.execute(text("SELECT ordinal,body,chunk_id FROM dev_evidence_chunks "
                            "WHERE source_id=:s ORDER BY ordinal"), {"s": source["id"]}).mappings().all()
    if len(stored) != len(expected):
        raise HTTPException(409, "Stored excerpt chunk count requires review.")
    for chunk in stored:
        _checked_chunk(source, expected, chunk["ordinal"], chunk["body"], chunk["chunk_id"])
    return [chunk["chunk_id"] for chunk in stored]


def _provenance(row):
    snapshot = row.get("snapshot_json")
    if snapshot is None:
        return None
    digest = row["snapshot_sha256"]
    if sha256(snapshot) != digest:
        raise HTTPException(409, "Stored discovery provenance integrity check failed.")
    try:
        parsed = json.loads(snapshot)
        if not isinstance(parsed, dict):
            raise ValueError("Expected an object.")
    except (ValueError, TypeError):
        raise HTTPException(409, "Stored discovery provenance integrity check failed.") from None
    return {**parsed, "snapshot_sha256": digest}


# Bound unchanged observations per version; a changed observation can still
# quarantine a source even when the routine history limit has been reached.
MAX_UNCHANGED_OBSERVATIONS = 100
_OBSERVATION_COLUMNS = (",m.observed_at AS last_observed_at,m.outcome AS last_observation_outcome,"
                        "m.snapshot_json AS last_snapshot_json,m.snapshot_sha256 AS last_snapshot_sha256,"
                        "m.version_sha256 AS last_version_sha256")
_OBSERVATION_JOIN = (" LEFT JOIN dev_evidence_observations m ON m.id=(SELECT MAX(o.id) "
                     "FROM dev_evidence_observations o WHERE o.source_id=s.id)")


def _source(c, source_id, tenant):
    row = c.execute(text("SELECT s.*,u.username AS reviewed_by_username,d.snapshot_json,d.snapshot_sha256" + _OBSERVATION_COLUMNS +
                         " FROM dev_evidence_sources s LEFT JOIN dev_users u ON u.id=s.reviewed_by "
                         "LEFT JOIN dev_evidence_discovery d ON d.source_id=s.id" + _OBSERVATION_JOIN +
                         " WHERE s.id=:id AND s.tenant=:t"),
                    {"id": source_id, "t": tenant}).mappings().first()
    if not row:
        raise HTTPException(404, "Source not found.")
    return dict(row)


def _monitor_state(source, provenance):
    if provenance is None:
        return None
    try:
        if source.get("last_observed_at") is not None:
            snapshot = _provenance({"snapshot_json": source["last_snapshot_json"],
                                    "snapshot_sha256": source["last_snapshot_sha256"]})
            expected_outcome, expected_at = compare_observation(provenance, snapshot)
            if (source["last_version_sha256"] != source["version_sha256"]
                    or expected_outcome != source["last_observation_outcome"]
                    or expected_at != source["last_observed_at"]):
                raise ValueError("Inconsistent observation history.")
        return monitor_summary(provenance, source.get("last_observed_at"), source.get("last_observation_outcome"))
    except (ValueError, TypeError, KeyError):
        raise HTTPException(409, "Stored metadata monitoring integrity check failed.") from None


MONITOR_RECEIPT_ERROR = "Stored routine monitoring history requires integrity review; metadata currency not inferred."


def _routine_values(c, source):
    params = {"t": source["tenant"], "s": source["id"], "e": monitor_receipts.EVENT,
              "r": monitor_receipts.RESOURCE, "limit": monitor_receipts.MAX_ROWS + 1}
    count,size = c.execute(text("SELECT count(*),coalesce(sum(length(CAST(snapshot_json AS BLOB))),0) "
        "FROM dev_evidence_observations WHERE source_id=:s AND outcome=:e"), params).one()
    if count > monitor_receipts.MAX_ROWS or size > monitor_receipts.MAX_ROWS * monitor_receipts.MAX_SNAPSHOT_BYTES:
        raise ValueError("Routine observation budget exceeded.")
    rows = c.execute(text("SELECT o.*,u.tenant AS recorder_tenant FROM dev_evidence_observations o "
        "LEFT JOIN dev_users u ON u.id=o.recorded_by WHERE o.source_id=:s AND o.outcome=:e ORDER BY o.id LIMIT :limit"),
        params).mappings().all()
    anchors = c.execute(text("SELECT id,tenant,actor_id,resource_id,created_at FROM dev_audit "
        "WHERE tenant=:t AND resource_id=:s AND resource_type=:r AND event=:e ORDER BY id LIMIT :limit"),
        params).mappings().all()
    return monitor_receipts.observations(source, rows, anchors)


def _routine_pins(c, source):
    params = {"t":source["tenant"],"s":source["id"],"limit":monitor_receipts.MAX_ROWS + 1,
              "bytes":monitor_receipts.MAX_RECEIPT_BYTES,"new":monitor_receipts.NEW,
              "old":monitor_receipts.LEGACY,"r":monitor_receipts.RESOURCE}
    receipts = c.execute(text("SELECT observation_id,source_id,tenant,receipt_sha256,"
        "CASE WHEN length(CAST(receipt_json AS BLOB))<=:bytes THEN receipt_json ELSE NULL END AS receipt_json "
        "FROM dev_evidence_monitor_receipts WHERE tenant=:t AND source_id=:s LIMIT :limit"),params).mappings().all()
    markers = c.execute(text("SELECT id,tenant,event,actor_id,resource_id,created_at FROM dev_audit "
        "WHERE tenant=:t AND resource_id=:s AND resource_type=:r AND event IN (:new,:old) LIMIT :limit"),
        params).mappings().all()
    return receipts,markers


def _check_routine_history(c, source):
    try:
        values = _routine_values(c, source)
        pins,markers = _routine_pins(c,source)
        monitor_receipts.reconcile(values,pins,markers)
    except (ValueError,TypeError,KeyError,RecursionError,OverflowError):
        raise HTTPException(409,MONITOR_RECEIPT_ERROR) from None


def _checked_monitor_state(c,source,provenance):
    _check_routine_history(c,source)
    return _monitor_state(source,provenance)


def _insert_monitor_receipt(c,value,basis):
    event = monitor_receipts.NEW if basis=="confirmed_observation" else monitor_receipts.LEGACY
    actor = value["recorded_by"] if event==monitor_receipts.NEW else None
    at = _now()
    result = c.execute(text("INSERT INTO dev_audit(tenant,actor_id,event,resource_type,resource_id,created_at) "
        "VALUES(:t,:a,:e,:r,:s,:at)"),{"t":value["tenant"],"a":actor,"e":event,
        "r":monitor_receipts.RESOURCE,"s":value["source_id"],"at":at})
    marker = {"id":result.lastrowid,"tenant":value["tenant"],"event":event,"actor_id":actor,
              "resource_id":value["source_id"],"created_at":at}
    payload = monitor_receipts.completed(value,marker,basis)
    raw,pin = monitor_receipts.encode(payload)
    c.execute(text("INSERT INTO dev_evidence_monitor_receipts(observation_id,source_id,tenant,receipt_json,receipt_sha256) "
        "VALUES(:o,:s,:t,:j,:h)"),{"o":value["observation_id"],"s":value["source_id"],
        "t":value["tenant"],"j":raw,"h":pin})


def _record_monitor_receipt(c,tenant,source_id):
    # Called after the new observation and its original audit are inserted,
    # but before commit. Never rewrite or implicitly re-pin earlier entries.
    try:
        source = _source(c,source_id,tenant)
        values = _routine_values(c,source)
        pins,markers = _routine_pins(c,source)
        if not values:
            raise ValueError("Missing routine observation.")
        monitor_receipts.reconcile(values[:-1],pins,markers)
        _insert_monitor_receipt(c,values[-1],"confirmed_observation")
    except (ValueError,TypeError,KeyError,RecursionError,OverflowError):
        raise HTTPException(409,MONITOR_RECEIPT_ERROR) from None


def _init_monitor_receipts(c):
    existed = c.exec_driver_sql("SELECT 1 FROM sqlite_master WHERE type='table' "
        "AND name='dev_evidence_monitor_receipts'").scalar()
    execute_sqlite_script(c,monitor_receipts.SCHEMA)
    if existed:
        return  # Never reconstruct a missing previously recorded receipt.
    # A retained newer marker proves that this is not a virgin legacy table.
    # Let startup/withdrawal remain available; affected source reads fail closed.
    if c.execute(text("SELECT 1 FROM dev_audit WHERE event IN (:new,:old) "
        "AND resource_type=:r LIMIT 1"),{"new":monitor_receipts.NEW,"old":monitor_receipts.LEGACY,
        "r":monitor_receipts.RESOURCE}).scalar():
        return
    count,size = c.execute(text("SELECT count(*),coalesce(sum(length(CAST(snapshot_json AS BLOB))),0) "
        "FROM dev_evidence_observations WHERE outcome=:e"),{"e":monitor_receipts.EVENT}).one()
    if count>MAX_INVENTORY_OBSERVATIONS or size>MAX_INVENTORY_BYTES:
        return
    keys = c.execute(text("SELECT DISTINCT s.tenant,s.id FROM dev_evidence_sources s "
        "JOIN dev_evidence_observations o ON o.source_id=s.id WHERE o.outcome=:e LIMIT :limit"),
        {"e":monitor_receipts.EVENT,"limit":MAX_INVENTORY_VERSIONS+1}).all()
    if len(keys)>MAX_INVENTORY_VERSIONS:
        return
    for tenant,source_id in keys:
        try:
            source = _source(c,source_id,tenant)
            values = _routine_values(c,source)
            # Check the legacy source version itself before pinning coherent
            # historical observations; never manufacture a human review.
            _checked_chunks(source)
            _monitor_state(source,_provenance(source))
        except (HTTPException,ValueError,TypeError,KeyError,RecursionError,OverflowError):
            continue  # Unpinned damaged legacy history remains read-blocked.
        # Savepoint prevents partial receipts/markers on any migration issue.
        try:
            with c.begin_nested():
                for value in values:
                    _insert_monitor_receipt(c,value,"legacy_audit_reconciled")
        except (ValueError,TypeError,KeyError,RecursionError,OverflowError):
            continue


SOURCE_INTAKE_ERROR = "Stored source intake or explicit withdrawal audit integrity requires review; no intake or approval changes committed."


def _source_intake_history(c, tenant):
    # Only the bounded immutable headers and original audit events, not
    # excerpt/snapshot bodies or later review/monitoring metadata.
    params = {"t": tenant, "limit": source_intake_audit.MAX_HISTORY + 1, "event": source_intake_audit.EVENT}
    headers = c.execute(text("SELECT s.id,s.tenant,s.version,s.created_by,s.status,"
        "CASE WHEN length(CAST(s.url AS BLOB))<=8192 THEN s.url ELSE NULL END AS url,"
        "CASE WHEN length(CAST(s.created_at AS BLOB))<=80 THEN s.created_at ELSE NULL END AS created_at,"
        "CASE WHEN length(CAST(s.version_sha256 AS BLOB))=64 THEN s.version_sha256 ELSE NULL END AS version_sha256,"
        "CASE WHEN length(CAST(s.content_sha256 AS BLOB))=64 THEN s.content_sha256 ELSE NULL END AS content_sha256,"
        "CASE WHEN d.source_id IS NULL THEN NULL WHEN length(CAST(d.snapshot_sha256 AS BLOB))=64 "
        "THEN d.snapshot_sha256 ELSE '' END AS snapshot_sha256 "
        "FROM dev_evidence_sources s LEFT JOIN dev_evidence_discovery d ON d.source_id=s.id "
        "WHERE s.tenant=:t LIMIT :limit"), params).mappings().all()
    anchors = c.execute(text("SELECT resource_id,actor_id,CASE WHEN length(CAST(resource_type AS BLOB))<=100 "
        "THEN resource_type ELSE NULL END AS resource_type FROM dev_audit WHERE tenant=:t AND event=:event "
        "LIMIT :limit"), params).mappings().all()
    try:
        states, consistent = source_intake_audit.reconcile(headers, anchors, limit=source_intake_audit.MAX_HISTORY)
        invalid, orphan = source_intake_audit.withdrawal_integrity(
            headers, _withdrawal_events(c, tenant), _withdrawal_receipts(c, tenant),
            limit=source_intake_audit.MAX_WITHDRAWALS)
        for identifier in invalid:
            states[identifier] = source_intake_audit.INVALID
        return states, consistent and not invalid and not orphan
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        raise HTTPException(409, SOURCE_INTAKE_ERROR) from None


def _checked_source_intake_history(c, tenant):
    states, consistent = _source_intake_history(c, tenant)
    if not consistent:
        raise HTTPException(409, SOURCE_INTAKE_ERROR)
    return states


def _withdrawal_events(c, tenant, source_id=None):
    return c.execute(text("SELECT resource_id,actor_id,CASE WHEN length(CAST(resource_type AS BLOB))<=100 "
        "THEN resource_type ELSE NULL END AS resource_type FROM dev_audit WHERE tenant=:t AND event=:e"
        + (" AND resource_id=:i" if source_id is not None else "") + " LIMIT :limit"),
        {"t": tenant, "e": source_intake_audit.WITHDRAW_EVENT, "i": source_id,
         "limit": source_intake_audit.MAX_WITHDRAWALS + 1}).mappings().all()


def _withdrawal_receipts(c, tenant, source_id=None):
    # A moved receipt must not disappear from the affected source's checks.
    # At tenant scope include both stored receipt ownership and actual source
    # ownership; direct checks use only the already-authorized source ID.
    where = ("r.source_id=:i" if source_id is not None else
             "r.source_id IN (SELECT source_id FROM dev_evidence_withdrawal_receipts WHERE tenant=:t "
             "UNION SELECT id FROM dev_evidence_sources WHERE tenant=:t)")
    return c.execute(text(
        "SELECT r.source_id,r.actor_id,"
        "CASE WHEN length(CAST(r.tenant AS BLOB))<=800 THEN r.tenant ELSE NULL END AS tenant,"
        "CASE WHEN length(CAST(r.resource_type AS BLOB))<=100 THEN r.resource_type ELSE NULL END AS resource_type "
        "FROM dev_evidence_withdrawal_receipts r "
        "WHERE " + where + " LIMIT :limit"),
        {"t": tenant, "i": source_id, "limit": source_intake_audit.MAX_WITHDRAWALS + 1}).mappings().all()


def _record_explicit_withdrawal(c, current, user, ctx):
    # A repeat never rewrites or reconstructs an existing event or receipt,
    # even if either one is missing, moved or damaged.
    if (_withdrawal_events(c, user["tenant"], current["id"])
            or _withdrawal_receipts(c, user["tenant"], current["id"])):
        return
    try:
        resource = source_intake_audit.withdrawal_resource(current, user["id"], paired=True)
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        # A corrupt header must never prevent a safety withdrawal. Preserve
        # paired terminal membership without attesting the broken bytes.
        resource = source_intake_audit.withdrawal_membership_resource(current, user["id"])
    c.execute(text("INSERT INTO dev_evidence_withdrawal_receipts(source_id,tenant,actor_id,resource_type) "
                   "VALUES(:i,:t,:a,:r)"),
              {"i": current["id"], "t": user["tenant"], "a": user["id"], "r": resource})
    ctx.audit(c, user, source_intake_audit.WITHDRAW_EVENT, resource, current["id"])


def _check_one_source_intake(c, source):
    anchors = c.execute(text("SELECT resource_id,actor_id,CASE WHEN length(CAST(resource_type AS BLOB))<=100 "
        "THEN resource_type ELSE NULL END AS resource_type FROM dev_audit WHERE tenant=:t AND event=:event "
        "AND resource_id=:i LIMIT 2"), {"t": source["tenant"], "event": source_intake_audit.EVENT,
                                      "i": source["id"]}).mappings().all()
    try:
        _, consistent = source_intake_audit.reconcile([source], anchors)
        invalid, orphan = source_intake_audit.withdrawal_integrity(
            [source], _withdrawal_events(c, source["tenant"], source["id"]),
            _withdrawal_receipts(c, source["tenant"], source["id"]),
            limit=source_intake_audit.MAX_WITHDRAWALS)
        consistent = consistent and not invalid and not orphan
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        consistent = False
    if not consistent:
        raise HTTPException(409, SOURCE_INTAKE_ERROR)


def _intake_status(result, states, consistent):
    return {**result, "intake_audit_status": states.get(result["id"], source_intake_audit.INVALID),
            "intake_history_status": "consistent" if consistent else source_intake_audit.INVALID}


def _source_json(c, source, include_body=True):
    result = {key: value for key, value in source.items() if key not in {
        "body", "snapshot_json", "snapshot_sha256", "last_observed_at", "last_observation_outcome",
        "last_snapshot_json", "last_snapshot_sha256", "last_version_sha256"}}
    provenance = _provenance(source)
    result["authorization_class"] = _authorization_class(source)
    result["review_scope"] = _review_scope(c, source, provenance)
    result["discovery_provenance"] = provenance
    result["metadata_monitor"] = _checked_monitor_state(c, source, provenance)
    if include_body:
        result["content"] = source["body"]
    result["permission_attested"] = bool(result["permission_attested"])
    result["review_status"] = "clinician_reviewed" if source["status"] == "approved" else source["status"]
    result["verification_notice"] = "Permission and content are clinician attestations, not independent legal or clinical verification."
    return result


def _authorization_class(source):
    """Describe the bounded intake basis without implying clinical authority."""
    registered = {"pubmed", "clinvar", "clinicaltrials"}
    return "authorized_registry_hostname" if str(source.get("source_type", "")).lower() in registered \
        else "manual_permission_attestation"

def _review_scope(c, source, provenance):
    """Report only current, receipt-bound review; not retrieval eligibility."""
    content_status = source["status"]
    if content_status == "approved":
        receipt = _review_receipt_status(c, source)
        content_status = receipt["status"]
        if content_status == "exact_review_recorded":
            if receipt.get("audit_status") != review_receipts.EXACT:
                content_status = "explicit_review_required"
            else:
                try:
                    _checked_chunks(source)
                    content_status = "clinician_attested"
                except HTTPException:
                    content_status = "integrity_review_required"
    if provenance is None:
        provenance_status = ("not_recorded" if str(source.get("source_type", "")).lower()
                             in {"pubmed", "clinvar", "clinicaltrials"}
                             else "not_applicable_for_manual_excerpt")
    else:
        provenance_status = ("exact_discovery_snapshot_reviewed" if content_status == "clinician_attested"
                             else content_status)
    return {
        "content": content_status,
        "provenance": provenance_status,
    }


def _tokens(query):
    return list(dict.fromkeys(re.findall(r"\b\w{2,64}\b", query.lower(), flags=re.UNICODE)))[:20]


def search_evidence(engine, tenant, query, top_k=12, *, include_discovery_provenance=False, discovery_scope=None, connection=None):
    """Return approved-current lexical matches with provenance and resolvable IDs.

    score is the fraction of query tokens in the chunk/title, not semantic
    similarity, clinical confidence, citation truth, or probability. Registry
    metadata is opt-in for clinician inspection, never implicitly sent into
    patient/model evidence context by existing callers.
    """
    if not isinstance(query, str) or len(query) > 1000 or not 1 <= top_k <= 30:
        raise ValueError("Bounded string query and top_k in 1..30 required.")
    params = {"t": tenant, "k": top_k}
    scope_sql = ""
    if discovery_scope is not None:
        provider, topic = require_scope(*discovery_scope)
        params.update(p=provider, topic=topic)
        # Guard invalid JSON before SQLite extraction; verify returned snapshot
        # hashes and canonical identity below. Filter before ranking/limit.
        scope_sql = SQL_SCOPE_FILTER
    tokens = _tokens(query)
    if not tokens:
        return []
    match = " OR ".join('"' + token + '"' for token in tokens)
    params["q"] = match
    if connection is None:
        # SQLite legacy transaction mode does not start a read transaction for
        # SELECT. Explicitly bind preflight, candidate checks and ranking to one
        # snapshot for model/assessment callers, without holding a lock during
        # their later provider requests.
        with engine.begin() as c:
            c.exec_driver_sql("BEGIN")
            return search_evidence(engine, tenant, query, top_k,
                                   include_discovery_provenance=include_discovery_provenance,
                                   discovery_scope=discovery_scope, connection=c)
    c = connection
    _check_retrieval_index(c, tenant)
    # Check every lexically matched approved source before the scope/limit can
    # hide damaged provenance or a recorded hold. Nonmatching source contents
    # and pending/historical excerpts are not turned into retrieval candidates.
    from pubmed.inventory_integrity import MATCHED_SOURCE_SQL
    candidates = c.execute(text(MATCHED_SOURCE_SQL), params).scalars().all()
    for source_id in candidates:
        source = _source(c, source_id, tenant)
        _, provenance, _ = _check_source_lineage(c, source)
        _check_approved_lineage(c, tenant, source, provenance)
    rows = c.execute(text("SELECT ch.chunk_id,ch.ordinal,ch.body AS chunk_body,s.*, "
                          "u.username AS reviewed_by_username,d.snapshot_json,d.snapshot_sha256,dev_evidence_fts.body AS indexed_body,dev_evidence_fts.title AS indexed_title,bm25(dev_evidence_fts) AS lexical_rank" +
                          _OBSERVATION_COLUMNS + " FROM dev_evidence_fts JOIN dev_evidence_chunks ch ON ch.chunk_id=dev_evidence_fts.chunk_id "
                          "JOIN dev_evidence_sources s ON s.id=ch.source_id "
                          "LEFT JOIN dev_users u ON u.id=s.reviewed_by LEFT JOIN dev_evidence_discovery d ON d.source_id=s.id" +
                          _OBSERVATION_JOIN + " WHERE dev_evidence_fts MATCH :q AND s.tenant=:t AND s.status='approved' "
                          + scope_sql + " ORDER BY lexical_rank,s.id,ch.ordinal LIMIT :k"),
                     params).mappings().all()
    results = []
    checked_sources = {}
    for row in rows:
        if row["id"] not in checked_sources:
            checked_sources[row["id"]] = _checked_chunks(row)
        _checked_chunk(row, checked_sources[row["id"]], row["ordinal"], row["chunk_body"], row["chunk_id"])
        if row["indexed_body"] != row["chunk_body"] or row["indexed_title"] != row["title"]:
            raise HTTPException(409, "Stored excerpt index integrity requires review.")
        words = set(_tokens(row["title"] + " " + row["chunk_body"]))
        # Do not truncate document tokens when computing term coverage.
        words = set(re.findall(r"\b\w{2,64}\b", (row["title"] + " " + row["chunk_body"]).lower()))
        age = (datetime.now(timezone.utc).date() - date.fromisoformat(row["source_date"])).days if row["source_date"] else None
        provenance = _provenance(row)
        metadata_monitor = _monitor_state(row, provenance)
        if discovery_scope is not None:
            try:
                if snapshot_scope(provenance, row["url"]) != (provider, topic):
                    raise ValueError("Scope mismatch.")
            except (ValueError, TypeError, KeyError):
                raise HTTPException(409, "Stored discovery scope requires integrity review.") from None
        results.append({
            "chunk_id": row["chunk_id"], "doc_id": f"local-source:{row['id']}", "title": row["title"],
            "tier": row["tier"], "source_type": row["source_type"], "org": row["org"],
            "jurisdiction": row["jurisdiction"], "source_date": row["source_date"], "url": row["url"],
            "section": f"Supplied excerpt chunk {row['ordinal'] + 1}", "evidence_strength": row["evidence_strength"],
            "text": row["chunk_body"], "score": sum(token in words for token in tokens) / len(tokens),
            "score_kind": "lexical_query_term_coverage", "lexical_rank": row["lexical_rank"],
            "retrieval_method": "sqlite_fts5_lexical", "source_id": row["id"], "source_version": row["version"],
            "content_sha256": row["content_sha256"], "version_sha256": row["version_sha256"],
            "reviewed_by": row["reviewed_by_username"], "reviewed_at": row["reviewed_at"],
            "source_age_days": age, "freshness_status": "date_unknown" if age is None else "older_than_two_years" if age > 730 else "dated_within_two_years",
            "review_status": "clinician_reviewed_not_independently_verified",
            "authorization_class": _authorization_class(row),
            **({"discovery_provenance": provenance, "metadata_monitor": metadata_monitor} if include_discovery_provenance else {}),
            "citation_path": f"/api/dev/knowledge/citations/{row['chunk_id']}",
        })
    return results


# Bound tenant-local verification before reading excerpt and snapshot bodies.
MAX_INVENTORY_VERSIONS = 1000
MAX_INVENTORY_CHUNKS = 20000
MAX_INVENTORY_OBSERVATIONS = 5000
MAX_INVENTORY_BYTES = 32 * 1024 * 1024
INVENTORY_LIMIT = "Evidence inventory exceeds the bounded development limit; no partial totals reported."
INVENTORY_INTEGRITY = "Stored evidence inventory requires integrity review; no partial totals reported."


def _inventory_budget(c, tenant):
    sources, source_bytes = c.execute(text(
        "SELECT count(*),coalesce(sum(length(CAST(s.body AS BLOB)) + length(CAST(s.title AS BLOB)) + "
        "length(CAST(s.url AS BLOB)) + length(CAST(s.license_declaration AS BLOB)) + "
        "coalesce(length(CAST(d.snapshot_json AS BLOB)),0)),0) "
        "FROM dev_evidence_sources s LEFT JOIN dev_evidence_discovery d ON d.source_id=s.id "
        "WHERE s.tenant=:t"), {"t": tenant}).one()
    chunks, chunk_bytes = c.execute(text(
        "SELECT count(*),coalesce(sum(length(CAST(ch.body AS BLOB))),0) "
        "FROM dev_evidence_chunks ch JOIN dev_evidence_sources s ON s.id=ch.source_id "
        "WHERE s.tenant=:t"), {"t": tenant}).one()
    observations, observation_bytes = c.execute(text(
        "SELECT count(*),coalesce(sum(length(CAST(o.snapshot_json AS BLOB))),0) "
        "FROM dev_evidence_observations o JOIN dev_evidence_sources s ON s.id=o.source_id "
        "WHERE s.tenant=:t"), {"t": tenant}).one()
    if (sources > MAX_INVENTORY_VERSIONS or chunks > MAX_INVENTORY_CHUNKS
            or observations > MAX_INVENTORY_OBSERVATIONS
            or source_bytes + chunk_bytes + observation_bytes > MAX_INVENTORY_BYTES):
        raise HTTPException(409, INVENTORY_LIMIT)


def _check_source_lineage(c, source):
    try:
        identifiers = _check_all_chunks(c, source)
        snapshot = _provenance(source)
        _checked_monitor_state(c, source, snapshot)
        if snapshot is None:
            if source["last_observation_outcome"] is not None:
                raise ValueError("Observation without original snapshot.")
            scope = None
        else:
            scope = snapshot_scope(snapshot, source["url"])
    except (ValueError, TypeError, KeyError, RecursionError):
        raise HTTPException(409, "Stored discovery scope requires integrity review.") from None
    return identifiers, snapshot, scope


REVIEW_RECEIPT_ERROR = "Stored source review receipts require integrity review; no evidence eligibility inferred."


_RECEIPT_COLUMNS = ("source_id,tenant,CASE WHEN length(CAST(approval_json AS BLOB))<=:bytes "
                    "THEN approval_json ELSE NULL END AS approval_json,approval_sha256,state,state_sha256")


def _receipt_row(c, source_id):
    return c.execute(text("SELECT " + _RECEIPT_COLUMNS + " FROM dev_evidence_review_receipts WHERE source_id=:id"),
                     {"id": source_id, "bytes": review_receipts.MAX_RECEIPT_BYTES}).mappings().first()


def _receipt_events(c, tenant, event, source_id=None):
    # Do not filter by resource_type: malformed/incorrect markers must not
    # disappear from membership. Keep payloads bounded before loading.
    limit = (3 if source_id is not None else 2 * MAX_INVENTORY_VERSIONS + 1)
    return c.execute(text("SELECT resource_id,actor_id,CASE WHEN length(CAST(resource_type AS BLOB))<=120 "
                          "THEN resource_type ELSE NULL END AS resource_type,"
                          "CASE WHEN length(CAST(created_at AS BLOB))<=80 THEN created_at ELSE NULL END AS created_at "
                          "FROM dev_audit WHERE tenant=:t AND event=:e"
                          + (" AND resource_id=:id" if source_id is not None else "")
                          + " ORDER BY id LIMIT :limit"),
                     {"t": tenant, "e": event, "id": source_id, "limit": limit}).mappings().all()


def _receipt_anchors(c, tenant, source_id=None):
    return _receipt_events(c, tenant, review_receipts.EVENT, source_id)


def _receipt_closures(c, tenant, source_id=None):
    return _receipt_events(c, tenant, review_receipts.CLOSE_EVENT, source_id)


def _check_review_receipt(c, source):
    try:
        row = _receipt_row(c, source["id"])
        if row is None:
            raise ValueError("No exact review receipt.")
        review_receipts.verify_source(row, source)
        return review_receipts.verify_anchors(row, review_receipts.verify(row),
            _receipt_anchors(c, source["tenant"], source["id"]),
            _receipt_closures(c, source["tenant"], source["id"]))
    except (ValueError, TypeError, KeyError, RecursionError):
        raise HTTPException(409, REVIEW_RECEIPT_ERROR) from None


def _review_receipt_status(c, source):
    """Clinician detail only; a checked receipt is not a clinical approval."""
    if source["status"] != "approved":
        return {"status": "not_currently_approved", "approval_sha256": None}
    row = _receipt_row(c, source["id"])
    if (row is None and not _receipt_anchors(c, source["tenant"], source["id"])
            and not _receipt_closures(c, source["tenant"], source["id"])):
        return {"status": "explicit_review_required", "approval_sha256": None}
    try:
        audit_status = _check_review_receipt(c, source)
    except HTTPException:
        return {"status": "integrity_review_required", "approval_sha256": None}
    return {"status": "exact_review_recorded", "approval_sha256": row["approval_sha256"], "audit_status": audit_status}


def _review_membership(c, tenant, *, require_current=True):
    try:
        # Refuse partial totals and bound the receipt/anchor scans separately.
        params = {"t": tenant, "limit": MAX_INVENTORY_VERSIONS + 1, "bytes": review_receipts.MAX_RECEIPT_BYTES}
        receipts = c.execute(text("SELECT " + _RECEIPT_COLUMNS + " FROM dev_evidence_review_receipts WHERE tenant=:t LIMIT :limit"),
                             params).mappings().all()
        sources = c.execute(text("SELECT id,status FROM dev_evidence_sources WHERE tenant=:t LIMIT :limit"),
                            params).mappings().all()
        anchors = _receipt_anchors(c, tenant)
        closures = _receipt_closures(c, tenant)
        if (any(len(rows) > MAX_INVENTORY_VERSIONS for rows in (receipts, sources, anchors))
                or len(closures) > 2 * MAX_INVENTORY_VERSIONS):
            raise ValueError("Review membership exceeds bounded inventory.")
        return review_receipts.reconcile(receipts, sources, anchors, closures, require_current=require_current)
    except (ValueError, TypeError, KeyError, RecursionError):
        raise HTTPException(409, REVIEW_RECEIPT_ERROR) from None


def _check_review_membership(c, tenant):
    _review_membership(c, tenant)
    _check_quarantine_receipts(c, tenant)


def _record_review_receipt(c, source, user, ctx):
    try:
        raw, pin = review_receipts.encode(review_receipts.approval_payload(source))
        state_pin = review_receipts.state_digest(pin, "approved")
    except (ValueError, TypeError, KeyError, RecursionError):
        raise HTTPException(409, REVIEW_RECEIPT_ERROR) from None
    c.execute(text("INSERT INTO dev_evidence_review_receipts "
                   "(source_id,tenant,approval_json,approval_sha256,state,state_sha256) "
                   "VALUES(:id,:t,:j,:h,'approved',:s)"),
              {"id": source["id"], "t": source["tenant"], "j": raw, "h": pin, "s": state_pin})
    ctx.audit(c, user, review_receipts.EVENT, review_receipts.approval_resource(pin), source["id"])


def _close_review_receipt(c, source_id, state, *, actor_id=None):
    row = _receipt_row(c, source_id)
    if row is None:
        return  # Legacy approvals never silently receive a receipt.
    try:
        payload = review_receipts.verify(row)
        review_receipts.verify_anchors(row, payload,
            _receipt_anchors(c, row["tenant"], source_id), _receipt_closures(c, row["tenant"], source_id))
        if row["state"] == state:
            return
        if row["state"] == "revoked" or (row["state"] == "superseded" and state != "revoked"):
            raise ValueError("Invalid terminal transition.")
        pin = review_receipts.state_digest(row["approval_sha256"], state)
        at = _now()
        resource = review_receipts.closure_resource(row["approval_sha256"], state, actor_id, at)
    except (ValueError, TypeError, KeyError, RecursionError):
        # Safe withdrawal still succeeds; do not rewrite a damaged receipt.
        # Its unresolved mismatch continues to block evidence retrieval.
        return
    c.execute(text("UPDATE dev_evidence_review_receipts SET state=:s,state_sha256=:h WHERE source_id=:id"),
              {"s": state, "h": pin, "id": source_id})
    c.execute(text("INSERT INTO dev_audit(tenant,actor_id,event,resource_type,resource_id,created_at) "
                   "VALUES(:t,:a,:e,:r,:i,:at)"),
              {"t": row["tenant"], "a": actor_id, "e": review_receipts.CLOSE_EVENT,
               "r": resource, "i": source_id, "at": at})


QUARANTINE_RECEIPT_ERROR = "Stored quarantine history requires integrity review; a missing hold is not clearance."


_QUARANTINE_JOIN = (" FROM dev_evidence_observations o JOIN dev_evidence_sources s ON s.id=o.source_id "
                    "LEFT JOIN dev_evidence_discovery d ON d.source_id=s.id "
                    "LEFT JOIN dev_users r ON r.id=o.recorded_by "
                    "LEFT JOIN dev_users v ON v.id=s.reviewed_by "
                    "WHERE s.tenant=:t AND o.outcome='metadata_changed_quarantined'")


def _quarantine_rows(c, tenant, source_id=None):
    params = {"t": tenant, "limit": quarantine_receipts.MAX_RECEIPTS + 1, "id": source_id}
    where = _QUARANTINE_JOIN + (" AND o.source_id=:id" if source_id is not None else "")
    count, size = c.execute(text(
        "SELECT count(*),coalesce(sum(length(CAST(o.snapshot_json AS BLOB)) + "
        "coalesce(length(CAST(d.snapshot_json AS BLOB)),0)),0)" + where), params).one()
    if count > quarantine_receipts.MAX_RECEIPTS or size > quarantine_receipts.MAX_HISTORY_BYTES:
        raise ValueError("Quarantine observation budget exceeded.")
    return c.execute(text(
        "SELECT o.*,s.tenant,s.url,s.status AS source_status,s.version_sha256 AS source_version_sha256,"
        "s.reviewed_by,s.reviewed_at,d.snapshot_json AS original_snapshot_json,"
        "d.snapshot_sha256 AS original_snapshot_sha256,r.tenant AS recorder_tenant,"
        "v.tenant AS reviewer_tenant" + where + " LIMIT :limit"), params).mappings().all()


def _quarantine_anchors(c, tenant, source_id=None):
    return c.execute(text("SELECT id,tenant,actor_id,resource_id,created_at FROM dev_audit WHERE tenant=:t "
                          "AND event=:e AND resource_type='evidence_source'"
                          + (" AND resource_id=:id" if source_id is not None else "")
                          + " LIMIT :limit"),
                     {"t": tenant, "e": quarantine_receipts.EVENT, "id": source_id,
                      "limit": quarantine_receipts.MAX_RECEIPTS + 1}).mappings().all()


def _quarantine_pins(c, tenant):
    return c.execute(text("SELECT source_id,tenant,CASE WHEN length(CAST(quarantine_json AS BLOB))<=:bytes "
                          "THEN quarantine_json ELSE NULL END AS quarantine_json,quarantine_sha256 "
                          "FROM dev_evidence_quarantine_receipts WHERE tenant=:t LIMIT :limit"),
                     {"t": tenant, "bytes": quarantine_receipts.MAX_RECEIPT_BYTES,
                      "limit": quarantine_receipts.MAX_RECEIPTS + 1}).mappings().all()


def _quarantine_approval_pin(c, row):
    approval = _receipt_row(c, row["source_id"])
    if approval is None:
        # Only legacy history can lack a review receipt. Do not turn a lost
        # prior anchor into a harmless pre-upgrade state.
        if _receipt_anchors(c, row["tenant"], row["source_id"]):
            raise ValueError("Missing prior approval receipt.")
        reviewed = c.execute(text("SELECT 1 FROM dev_audit WHERE tenant=:t AND resource_type='evidence_source' "
                                  "AND resource_id=:id AND event='approve_evidence_source' AND actor_id=:a LIMIT 1"),
                             {"t": row["tenant"], "id": row["source_id"], "a": row["reviewed_by"]}).scalar()
        if not reviewed:
            raise ValueError("Legacy quarantine has no recorded source approval.")
        return None
    payload = review_receipts.verify(approval)
    anchors = _receipt_anchors(c, row["tenant"], row["source_id"])
    if (approval["state"] != "revoked" or len(anchors) != 1
            or anchors[0]["actor_id"] != row["reviewed_by"]
            or any(payload[k] != row[k] for k in ("tenant", "url", "version_sha256", "reviewed_by", "reviewed_at"))
            or payload["snapshot_sha256"] != row["original_snapshot_sha256"]):
        raise ValueError("Quarantine original approval differs.")
    return approval["approval_sha256"]


def _insert_quarantine_receipt(c, payload):
    raw, pin = quarantine_receipts.encode(payload)
    c.execute(text("INSERT INTO dev_evidence_quarantine_receipts "
                   "(source_id,tenant,quarantine_json,quarantine_sha256) VALUES(:i,:t,:j,:h)"),
              {"i": payload["source_id"], "t": payload["tenant"], "j": raw, "h": pin})


def _quarantine_receipt_events(c, tenant):
    return c.execute(text("SELECT tenant,event,actor_id,resource_id FROM dev_audit WHERE tenant=:t "
                          "AND resource_type=:r AND event IN (:new,:old) LIMIT :limit"),
                     {"t": tenant, "r": quarantine_receipts.RESOURCE, "new": quarantine_receipts.RECEIPT_EVENT,
                      "old": quarantine_receipts.LEGACY_EVENT, "limit": quarantine_receipts.MAX_RECEIPTS + 1}).mappings().all()


def _record_quarantine_marker(c, payload):
    legacy = payload["basis"] == "legacy_audit_reconciled"
    c.execute(text("INSERT INTO dev_audit(tenant,actor_id,event,resource_type,resource_id,created_at) "
                   "VALUES(:t,:a,:e,:r,:id,:at)"),
              {"t": payload["tenant"], "a": None if legacy else payload["recorded_by"],
               "e": quarantine_receipts.LEGACY_EVENT if legacy else quarantine_receipts.RECEIPT_EVENT,
               "r": quarantine_receipts.RESOURCE, "id": payload["observation_id"], "at": _now()})


def _check_quarantine_receipts(c, tenant, *, legacy=False):
    """Reconcile all recorded changed-metadata holds even when no candidate matches."""
    try:
        observations, anchors, pins, events = quarantine_receipts.reconcile(
            _quarantine_rows(c, tenant), _quarantine_anchors(c, tenant),
            _quarantine_pins(c, tenant), _quarantine_receipt_events(c, tenant), legacy=legacy)
        for source_id, row in observations.items():
            stored = None if legacy else quarantine_receipts.verify(pins[source_id])
            expected = quarantine_receipts.payload(row, anchors[source_id],
                "legacy_audit_reconciled" if legacy else stored["basis"], _quarantine_approval_pin(c, row))
            # Validate the expected structure in both paths; migration is a
            # record reconciliation, never a new clinician attestation.
            quarantine_receipts.encode(expected)
            if legacy:
                _insert_quarantine_receipt(c, expected)
                _record_quarantine_marker(c, expected)
            else:
                if expected != stored:
                    raise ValueError("Quarantine history differs from recorded receipt.")
                quarantine_receipts.verify_event(stored, events[stored["observation_id"]])
    except (ValueError, TypeError, KeyError, RecursionError):
        raise HTTPException(409, QUARANTINE_RECEIPT_ERROR) from None


def _init_quarantine_receipts(c):
    existed = c.exec_driver_sql("SELECT 1 FROM sqlite_master WHERE type='table' "
                               "AND name='dev_evidence_quarantine_receipts'").scalar()
    execute_sqlite_script(c, quarantine_receipts.SCHEMA)
    tenants = c.execute(text("SELECT tenant FROM dev_evidence_quarantine_receipts UNION "
                             "SELECT tenant FROM dev_audit WHERE event=:e AND resource_type='evidence_source' UNION "
                             "SELECT tenant FROM dev_audit WHERE event IN (:new,:old) AND resource_type=:r UNION "
                             "SELECT s.tenant FROM dev_evidence_observations o JOIN dev_evidence_sources s "
                             "ON s.id=o.source_id WHERE o.outcome=:e LIMIT :limit"),
                        {"e": quarantine_receipts.EVENT, "new": quarantine_receipts.RECEIPT_EVENT,
                         "old": quarantine_receipts.LEGACY_EVENT, "r": quarantine_receipts.RESOURCE,
                         "limit": quarantine_receipts.MAX_RECEIPTS + 1}).scalars().all()
    if len(tenants) > quarantine_receipts.MAX_RECEIPTS:
        raise HTTPException(409, QUARANTINE_RECEIPT_ERROR)
    for tenant in tenants:
        _check_quarantine_receipts(c, tenant, legacy=not existed)


def _record_quarantine_receipt(c, tenant, source_id):
    try:
        rows = _quarantine_rows(c, tenant, source_id)
        anchors = _quarantine_anchors(c, tenant, source_id)
        if len(rows) != 1 or len(anchors) != 1:
            raise ValueError("Ambiguous changed-metadata observation.")
        row = rows[0]
        payload = quarantine_receipts.payload(row, anchors[0], "confirmed_observation", _quarantine_approval_pin(c, row))
        _insert_quarantine_receipt(c, payload)
        _record_quarantine_marker(c, payload)
    except (ValueError, TypeError, KeyError, RecursionError):
        raise HTTPException(409, QUARANTINE_RECEIPT_ERROR) from None


def _check_approved_lineage(c, tenant, source, snapshot):
    """A stored approved flag alone is not evidence eligibility."""
    _check_one_source_intake(c, source)
    _check_review_receipt(c, source)
    try:
        if (source["tenant"] != tenant or source["status"] != "approved"
                or not source["reviewed_by"] or not source["reviewed_at"]
                or source["last_observation_outcome"] == "metadata_changed_quarantined"):
            raise ValueError("Inconsistent approval lineage.")
        reviewer = c.execute(text("SELECT 1 FROM dev_users WHERE id=:i AND tenant=:t"),
                             {"i": source["reviewed_by"], "t": tenant}).scalar()
        duplicate = c.execute(text(
            "SELECT 1 FROM dev_evidence_sources WHERE tenant=:t AND url=:u "
            "AND status='approved' AND id!=:i LIMIT 1"),
            {"t": tenant, "u": source["url"], "i": source["id"]}).scalar()
        if not reviewer or duplicate:
            raise ValueError("Inconsistent review identity or active version.")
        clinvar = _clinvar_version_requirement(c, source, snapshot)
        trial = _trial_quarantine_requirement(c, source, snapshot)
        if (_pubmed_concerns(c, tenant, source["url"])
                or (clinvar and clinvar["approval_blocked"])
                or (trial and trial["approval_blocked"])):
            raise ValueError("Approved source has recorded hold.")
        _check_exact_url_quarantine(c, source, snapshot)
    except (ValueError, TypeError, KeyError, RecursionError):
        raise HTTPException(409, "Stored source approval lineage requires integrity review.") from None


def _check_index_membership(c, tenant, expected):
    from pubmed.inventory_integrity import INDEX_MEMBERSHIP_SQL, reconcile_index
    try:
        indexed = c.execute(text(INDEX_MEMBERSHIP_SQL),
                            {"t": tenant, "limit": MAX_INVENTORY_CHUNKS + 1}).mappings()
        reconcile_index(expected, indexed)
    except (ValueError, TypeError, KeyError):
        raise HTTPException(409, "Stored evidence index membership requires integrity review.") from None


def _check_retrieval_index(c, tenant):
    """Reconcile all stored approved chunk IDs before FTS ranking.

    Unlike inventory, unrelated nonmatching source content and unindexed
    historical/pending content need not pass full lineage verification here.
    This preserves explicit lexical search while detecting missing index rows,
    duplicate matches and ineligible index entries even when MATCH misses them.
    """
    from pubmed.inventory_integrity import APPROVED_CHUNK_MEMBERSHIP_SQL, approved_membership
    _inventory_budget(c, tenant)
    _check_review_membership(c, tenant)
    try:
        expected = approved_membership(c.execute(text(APPROVED_CHUNK_MEMBERSHIP_SQL),
                                                  {"t": tenant}).mappings())
    except (ValueError, TypeError, KeyError):
        raise HTTPException(409, "Stored approved chunk membership requires integrity review.") from None
    _check_index_membership(c, tenant, expected)


def discovery_inventory(c, tenant):
    """Verify the tenant's stored versions and index membership in one snapshot.

    Call inside a transaction. Original query scope is not specialty relevance,
    clinical competence, clinical currency, source truth or permission verification.
    """
    _inventory_budget(c, tenant)
    _checked_source_intake_history(c, tenant)
    _check_review_membership(c, tenant)
    providers = inventory_template()
    index = {(provider["id"], topic["id"]): topic
             for provider in providers for topic in provider["topics"]}
    manual, totals = empty_counts(), empty_counts()
    expected_index = {}
    linked = 0
    rows = c.execute(text(
        "SELECT s.*,u.username AS reviewed_by_username,"
        "d.snapshot_json,d.snapshot_sha256" + _OBSERVATION_COLUMNS +
        " FROM dev_evidence_sources s LEFT JOIN dev_users u ON u.id=s.reviewed_by "
        "LEFT JOIN dev_evidence_discovery d ON d.source_id=s.id" + _OBSERVATION_JOIN +
        " WHERE s.tenant=:t ORDER BY s.id"), {"t": tenant}).mappings()
    try:
        for source in rows:
            identifiers, snapshot, scope = _check_source_lineage(c, source)
            status = source["status"]
            if snapshot is None:
                manual[status] += 1
            else:
                linked += 1
                if linked > MAX_LINKED_VERSIONS:
                    raise HTTPException(409, INVENTORY_LIMIT)
                topic = index[scope]
                topic["source_versions_by_status"][status] += 1
                if (status == "approved" and snapshot["provider"] == "clinvar"
                        and snapshot["record"].get("vcv_accession_version_reported")):
                    topic["approved_efetch_version_sources"] += 1
            totals[status] += 1
            if status != "approved":
                continue
            _check_approved_lineage(c, tenant, source, snapshot)
            expected_index.update((identifier, source["id"]) for identifier in identifiers)
        _check_index_membership(c, tenant, expected_index)
    except (ValueError, TypeError, KeyError, RecursionError):
        raise HTTPException(409, INVENTORY_INTEGRITY) from None
    return {"providers": providers, "manual_source_versions_by_status": manual,
            "source_versions_by_status": totals, "approved_chunks": len(expected_index),
            "integrity_status": "consistent", "clinical_coverage": False, "external_connectors": "not invoked",
            "notice": "Inventory of locally checked source versions and approved index membership by original discovery query, not topic relevance, clinical competence, currency or completeness."}


def inventory_status(inventory):
    """Preserve the existing sparse status aggregate contract."""
    return {"source_versions_by_status": {k: v for k, v in inventory["source_versions_by_status"].items() if v},
            "approved_chunks": inventory["approved_chunks"], "integrity_status": inventory["integrity_status"]}


def _check_exact_url_quarantine(c, current, provenance):
    # Ordinary (nonpositive) metadata-change quarantine rules remain
    # exact-URL scoped and preserve existing replacement behavior.
    quarantined = c.execute(text("SELECT o.* FROM dev_evidence_observations o "
                                 "JOIN dev_evidence_sources s ON s.id=o.source_id "
                                 "WHERE s.tenant=:t AND s.url=:u AND o.outcome='metadata_changed_quarantined' "
                                 "ORDER BY o.observed_at DESC,o.id DESC LIMIT 1"),
                            {"t": current["tenant"], "u": current["url"]}).mappings().first()
    if quarantined:
        latest = _observation_json(quarantined)["snapshot"]
        if latest["provider"] == "clinvar" and latest["record"].get("vcv_accession_version_reported"):
            if not provenance or not provenance["record"].get("vcv_accession_version_reported"):
                raise HTTPException(409, "Quarantined ClinVar version metadata requires EFetch version provenance.")
        if provenance is None:
            raise HTTPException(409, "A recorded metadata change requires a new discovery-linked source version.")
        try:
            identity, digest, observed = validated_metadata(provenance)
            last_identity, last_digest, last_observed = validated_metadata(latest)
            if identity != last_identity or observed < last_observed or (observed == last_observed and digest != last_digest):
                raise ValueError("Older or conflicting registry metadata.")
        except (ValueError, TypeError):
            raise HTTPException(409, "Use matching metadata at or after the last quarantine observation.") from None


def _withdraw_source(c, source_id, *, actor_id=None):
    _close_review_receipt(c, source_id, "revoked", actor_id=actor_id)
    c.execute(text("DELETE FROM dev_evidence_fts WHERE chunk_id IN (SELECT chunk_id FROM dev_evidence_chunks WHERE source_id=:id)"),
              {"id": source_id})
    c.execute(text("UPDATE dev_evidence_sources SET status='revoked' WHERE id=:id"), {"id": source_id})


def _observation_json(row):
    try:
        snapshot = _provenance(row)
        if snapshot is None:
            raise ValueError("Missing observation snapshot.")
        _, _, observed_at = validated_metadata(snapshot)
        if observed_at.isoformat() != row["observed_at"]:
            raise ValueError("Inconsistent observation timestamp.")
    except (ValueError, TypeError):
        raise HTTPException(409, "Stored observation integrity check failed.") from None
    result = {key: value for key, value in row.items() if key != "snapshot_json"}
    result["snapshot"] = snapshot
    return result


def _pubmed_concerns(c, tenant, url):
    """Find positive quarantines by recognized PMID, preserving exact lineage."""
    url = pubmed_record_identity(url)
    if url is None:
        return []
    rows = c.execute(text(
        "SELECT o.*,r.username AS recorded_by_username,r.tenant AS recorder_tenant,s.version AS source_version,"
        "s.version_sha256 AS current_version_sha256,s.created_by AS source_created_by,"
        "s.reviewed_by AS source_reviewed_by,s.status AS source_status,"
        "d.snapshot_json AS original_snapshot_json,d.snapshot_sha256 AS original_snapshot_sha256 "
        "FROM dev_evidence_observations o JOIN dev_evidence_sources s ON s.id=o.source_id "
        "LEFT JOIN dev_users r ON r.id=o.recorded_by "
        "LEFT JOIN dev_evidence_discovery d ON d.source_id=s.id "
        "WHERE s.tenant=:t AND s.url=:u AND o.outcome='metadata_changed_quarantined' ORDER BY o.id DESC"),
        {"t": tenant, "u": url}).mappings()
    concerns = []
    for row in rows:
        # Keep raw original snapshot separate from the public observation.
        item = _observation_json({k: v for k, v in row.items() if not k.startswith("original_")})
        try:
            original = _provenance({"snapshot_json": row["original_snapshot_json"],
                                    "snapshot_sha256": row["original_snapshot_sha256"]})
            if (row["source_status"] != "revoked" or original is None or row["recorder_tenant"] != tenant):
                raise ValueError("Inconsistent quarantined source status.")
            if positive_quarantine(original, item, row["current_version_sha256"], url):
                # Approval can be repeated for the same source version. Exclude
                # previous approvers as well as the latest stored approver.
                item["prior_approvers"] = c.execute(text(
                    "SELECT DISTINCT actor_id FROM dev_audit WHERE tenant=:t AND resource_type='evidence_source' "
                    "AND resource_id=:s AND event='approve_evidence_source'"),
                    {"t": tenant, "s": row["source_id"]}).scalars().all()
                concerns.append(item)
        except (KeyError, TypeError, ValueError):
            raise HTTPException(409, "Stored concern lineage requires integrity review.") from None
    return concerns


def _withdraw_pubmed_aliases(c, tenant, canonical_url, *, actor_id=None, reconciled=False):
    """Withdraw already approved versions of the exact recognized citation.

    The triggering source has already been revoked. Do not change URLs, hashes,
    observations, historical review dates or any pending/superseded versions.
    """
    if canonical_url is None or pubmed_record_identity(canonical_url) != canonical_url:
        raise ValueError("Canonical PubMed identity required.")
    rows = c.execute(text(
        "SELECT id,url FROM dev_evidence_sources WHERE tenant=:t AND status='approved'"),
        {"t": tenant}).mappings().all()
    count = 0
    for row in rows:
        if pubmed_record_identity(row["url"]) != canonical_url:
            continue
        _withdraw_source(c, row["id"], actor_id=actor_id)
        c.execute(text("INSERT INTO dev_audit(tenant,actor_id,event,resource_type,resource_id,created_at) "
                       "VALUES(:t,:a,:e,'evidence_source',:id,:at)"),
                  {"t": tenant, "a": actor_id, "e": "pubmed_identity_hold_reconciled" if reconciled
                   else "pubmed_identity_hold_withdrawal", "id": row["id"], "at": _now()})
        count += 1
    return count


def _reconcile_pubmed_alias_holds(c):
    """Apply already recorded positive holds to pre-existing approved aliases.

    Called only by the synthetic schema initializer in one immediate
    transaction. A corrupt relevant quarantine aborts reconciliation instead
    of treating the alias as safe. No new observation or human review is made.
    """
    approved_keys = {(row["tenant"], pubmed_record_identity(row["url"]))
                     for row in c.execute(text("SELECT tenant,url FROM dev_evidence_sources "
                                               "WHERE status='approved'")).mappings()}
    if not any(identity is not None for _, identity in approved_keys):
        return
    quarantined = c.execute(text(
        "SELECT DISTINCT s.tenant,s.url FROM dev_evidence_sources s "
        "JOIN dev_evidence_observations o ON o.source_id=s.id "
        "WHERE o.outcome='metadata_changed_quarantined'")).mappings().all()
    # All linked PubMed observations derive the canonical URL from server
    # provenance; unsupported URLs never create a cross-source identity.
    for row in quarantined:
        identity = pubmed_record_identity(row["url"])
        if identity is None or (row["tenant"], identity) not in approved_keys:
            continue
        if _pubmed_concerns(c, row["tenant"], identity):
            _withdraw_pubmed_aliases(c, row["tenant"], identity, reconciled=True)
            approved_keys.discard((row["tenant"], identity))


def _clinvar_version_floor(c, tenant, url):
    """Return (canonical URL, newest reviewed/confirmed enriched timestamp, hashes).

    Only canonical receipt-bound history establishes a requirement. Pending
    discovery, manual assertions and unconfirmed comparisons do not. Preserve
    exact record, snapshot and observation lineage; don't compare VCV numbers
    as if they established clinical correctness.
    """
    canonical = clinvar_record_identity(url)
    if canonical is None:
        return None, None, set()
    floor = None
    fingerprints = set()

    def include(snapshot):
        nonlocal floor, fingerprints
        identity, digest, at = validated_metadata(snapshot)
        if identity[0] != "clinvar" or identity[2] != canonical:
            raise ValueError("Unexpected ClinVar snapshot identity.")
        if not snapshot["record"].get("vcv_accession_version_reported"):
            return
        if floor is None or at > floor:
            floor, fingerprints = at, {digest}
        elif at == floor:
            fingerprints.add(digest)

    try:
        # Locate the identity from independently recorded receipt payloads,
        # not only the mutable source URL or an inner-joined discovery row.
        # Permit explicitly reviewable pre-receipt active versions here (not
        # at any retrieval boundary); never ignore a missing recorded anchor.
        recorded = _review_membership(c, tenant, require_current=False)
        expected = {identifier for identifier, (_, payload) in recorded.items()
                    if payload["url"] == canonical}
        params = {"t": tenant, "u": canonical, "limit": MAX_INVENTORY_VERSIONS + 1}
        join = (" FROM dev_evidence_sources s LEFT JOIN dev_evidence_discovery d ON d.source_id=s.id "
                "LEFT JOIN dev_users v ON v.id=s.reviewed_by "
                "WHERE s.tenant=:t AND s.url=:u")
        count, size = c.execute(text("SELECT count(*),coalesce(sum("
            "length(CAST(s.body AS BLOB))+coalesce(length(CAST(d.snapshot_json AS BLOB)),0)),0)" + join),
            params).one()
        if count > MAX_INVENTORY_VERSIONS or size > MAX_INVENTORY_BYTES:
            raise ValueError("ClinVar history exceeds bounded inventory.")
        rows = c.execute(text("SELECT s.id,s.tenant,s.url,s.version,s.version_sha256,s.content_sha256,"
            "s.created_by,s.created_at,s.reviewed_by,s.reviewed_at,s.status,d.snapshot_json,d.snapshot_sha256,"
            "v.tenant AS reviewer_tenant" + join + " LIMIT :limit"), params).mappings().all()
        for row in rows:
            identifier = row["id"]
            pinned = recorded.get(identifier)
            if pinned is not None:
                review_receipts.verify_historical_source(pinned, row)
                if row["reviewer_tenant"] != tenant:
                    raise ValueError("Historical ClinVar review identity differs.")
                expected.remove(identifier)
            elif row["reviewed_at"] is None and row["reviewed_by"] is None:
                continue  # Pending or never-reviewed manual withdrawal.
            else:
                # Legacy approved history cannot be independently pinned
                # retroactively. Require its original recorded approval and
                # the immutable intake hash before deriving even a floor.
                anchor = c.execute(text("SELECT 1 FROM dev_audit WHERE tenant=:t AND actor_id=:a "
                    "AND event='approve_evidence_source' AND resource_type='evidence_source' AND resource_id=:i LIMIT 1"),
                    {"t": tenant, "a": row["reviewed_by"], "i": identifier}).scalar()
                if row["reviewer_tenant"] != tenant or not anchor or row["reviewed_at"] is None:
                    raise ValueError("Legacy ClinVar history has no matching approval.")
                _checked_chunks(_source(c, identifier, tenant))
            original = _provenance(row)
            if original is None:
                continue  # An exact reviewed manual version establishes no metadata floor.
            include(original)
            observations = c.execute(text(
                "SELECT * FROM dev_evidence_observations WHERE source_id=:s "
                "AND outcome='metadata_changed_quarantined'"),
                {"s": row["id"]}).mappings()
            for observation in observations:
                candidate = _observation_json(observation)["snapshot"]
                if (row["status"] != "revoked" or observation["version_sha256"] != row["version_sha256"]
                        or compare_observation(original, candidate) !=
                        ("metadata_changed_quarantined", observation["observed_at"])):
                    raise ValueError("Invalid ClinVar quarantine lineage.")
                include(candidate)
        if expected:
            raise ValueError("Recorded ClinVar source identity is missing or moved.")
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
        raise HTTPException(409, "Stored ClinVar version lineage requires integrity review.") from None
    return canonical, floor, fingerprints


def _clinvar_version_requirement(c, current, provenance):
    canonical, floor, hashes = _clinvar_version_floor(c, current["tenant"], current["url"])
    if canonical is None:
        return None
    blocked = False
    if floor is not None:
        if (current["url"] != canonical or not provenance
                or not provenance["record"].get("vcv_accession_version_reported")):
            blocked = True
        else:
            try:
                identity, digest, at = validated_metadata(provenance)
                blocked = (identity[2] != canonical or at < floor or
                           (at == floor and hashes != {digest}))
            except (ValueError, TypeError, KeyError):
                blocked = True
    return {"canonical_clinvar_url": canonical, "requires_version_provenance": floor is not None,
            "minimum_metadata_observed_at": floor.isoformat() if floor is not None else None,
            "approval_blocked": blocked}


def _withdraw_clinvar_aliases(c, tenant, canonical, *, actor_id=None, reconciled=False):
    """Withdraw approved noncanonical aliases; exact canonical approval is unchanged."""
    if canonical is None or clinvar_record_identity(canonical) != canonical:
        raise ValueError("Canonical ClinVar identity required.")
    rows = c.execute(text(
        "SELECT id,url FROM dev_evidence_sources WHERE tenant=:t AND status='approved' AND url!=:u"),
        {"t": tenant, "u": canonical}).mappings().all()
    count = 0
    for row in rows:
        if clinvar_record_identity(row["url"]) != canonical:
            continue
        _withdraw_source(c, row["id"], actor_id=actor_id)
        c.execute(text("INSERT INTO dev_audit(tenant,actor_id,event,resource_type,resource_id,created_at) "
                       "VALUES(:t,:a,:e,'evidence_source',:id,:at)"),
                  {"t": tenant, "a": actor_id, "e": "clinvar_identity_version_reconciled" if reconciled
                   else "clinvar_identity_version_withdrawal", "id": row["id"], "at": _now()})
        count += 1
    return count


def _reconcile_clinvar_alias_requirements(c):
    """Apply pre-upgrade reviewed/confirmed enriched history without new reviews."""
    keys = set()
    for row in c.execute(text("SELECT tenant,url FROM dev_evidence_sources WHERE status='approved'")).mappings():
        canonical = clinvar_record_identity(row["url"])
        if canonical is not None and canonical != row["url"]:
            keys.add((row["tenant"], canonical))
    for tenant, canonical in keys:
        _, floor, _ = _clinvar_version_floor(c, tenant, canonical)
        if floor is not None:
            _withdraw_clinvar_aliases(c, tenant, canonical, reconciled=True)


def _trial_quarantine_floor(c, tenant, url):
    """Newest explicitly recorded changed metadata for this exact NCT.

    A lookup, pending receipt or routine unchanged comparison is not a hold.
    Only immutable, validated quarantine lineage at the canonical URL counts.
    Do not use reported registry status to infer medical harm or efficacy.
    """
    canonical = clinicaltrial_record_identity(url)
    if canonical is None:
        return None, None, set()
    floor = None
    hashes = set()
    rows = c.execute(text(
        "SELECT o.*,s.status AS source_status,s.version_sha256 AS source_version_sha256,"
        "s.reviewed_at AS source_reviewed_at,d.snapshot_json AS original_snapshot_json,"
        "d.snapshot_sha256 AS original_snapshot_sha256,u.tenant AS recorder_tenant "
        "FROM dev_evidence_observations o JOIN dev_evidence_sources s ON s.id=o.source_id "
        "LEFT JOIN dev_evidence_discovery d ON d.source_id=s.id "
        "LEFT JOIN dev_users u ON u.id=o.recorded_by "
        "WHERE s.tenant=:t AND s.url=:u AND o.outcome='metadata_changed_quarantined'"),
        {"t": tenant, "u": canonical}).mappings()
    try:
        for row in rows:
            candidate = _observation_json(row)["snapshot"]
            original = _provenance({"snapshot_json": row["original_snapshot_json"],
                                    "snapshot_sha256": row["original_snapshot_sha256"]})
            if (row["source_status"] != "revoked" or not row["source_reviewed_at"]
                    or row["recorder_tenant"] != tenant or original is None
                    or row["version_sha256"] != row["source_version_sha256"]):
                raise ValueError("Invalid trial quarantine lineage.")
            at, digest = confirmed_trial_change(original, candidate, canonical, row["observed_at"])
            if floor is None or at > floor:
                floor, hashes = at, {digest}
            elif at == floor:
                hashes.add(digest)
    except (ValueError, TypeError, KeyError):
        raise HTTPException(409, "Stored trial quarantine lineage requires integrity review.") from None
    return canonical, floor, hashes


def _trial_quarantine_requirement(c, current, provenance):
    canonical, floor, hashes = _trial_quarantine_floor(c, current["tenant"], current["url"])
    if canonical is None:
        return None
    blocked = floor is not None and not trial_replacement_matches(
        current["url"], provenance, canonical, floor, hashes)
    return {"canonical_trial_url": canonical, "requires_current_discovery_provenance": floor is not None,
            "minimum_metadata_observed_at": floor.isoformat() if floor is not None else None,
            "approval_blocked": blocked}


def _withdraw_trial_aliases(c, tenant, canonical, *, actor_id=None, reconciled=False):
    """Revoke only active noncanonical URLs of this tenant's exact NCT."""
    if canonical is None or clinicaltrial_record_identity(canonical) != canonical:
        raise ValueError("Canonical trial identity required.")
    rows = c.execute(text(
        "SELECT id,url FROM dev_evidence_sources WHERE tenant=:t AND status='approved' AND url!=:u"),
        {"t": tenant, "u": canonical}).mappings().all()
    count = 0
    for row in rows:
        if clinicaltrial_record_identity(row["url"]) != canonical:
            continue
        _withdraw_source(c, row["id"], actor_id=actor_id)
        c.execute(text("INSERT INTO dev_audit(tenant,actor_id,event,resource_type,resource_id,created_at) "
                       "VALUES(:t,:a,:e,'evidence_source',:id,:at)"),
                  {"t": tenant, "a": actor_id, "e": "trial_identity_quarantine_reconciled" if reconciled
                   else "trial_identity_quarantine_withdrawal", "id": row["id"], "at": _now()})
        count += 1
    return count


def _reconcile_trial_alias_quarantines(c):
    """Apply previously confirmed quarantines to still-active aliases on startup."""
    keys = set()
    for row in c.execute(text("SELECT tenant,url FROM dev_evidence_sources WHERE status='approved'")).mappings():
        canonical = clinicaltrial_record_identity(row["url"])
        if canonical is not None and canonical != row["url"]:
            keys.add((row["tenant"], canonical))
    for tenant, canonical in keys:
        _, floor, _ = _trial_quarantine_floor(c, tenant, canonical)
        if floor is not None:
            _withdraw_trial_aliases(c, tenant, canonical, reconciled=True)


def _concern_reviews(c, concern, tenant):
    rows = c.execute(text(
        "SELECT v.*,u.username AS reviewed_by_username,u.tenant AS reviewer_tenant FROM dev_evidence_concern_reviews v "
        "LEFT JOIN dev_users u ON u.id=v.reviewed_by WHERE v.observation_id=:o "
        "ORDER BY v.id"), {"o": concern["id"]}).mappings().all()
    result = []
    for row in rows:
        if (row["reviewer_tenant"] != tenant
                or not exact_review_binding(concern, row["version_sha256"], row["snapshot_sha256"])
                or row["disposition"] not in DISPOSITIONS
                or not independent_account(row["reviewed_by"], concern["recorded_by"],
                                           concern["source_created_by"], concern["source_reviewed_by"], concern["prior_approvers"])):
            raise HTTPException(409, "Stored concern review integrity check failed.")
        result.append({key: value for key, value in row.items() if key != "reviewer_tenant"})
    return result


def _safety_hold(c, source, user):
    concerns = _pubmed_concerns(c, user["tenant"], source["url"])
    items = []
    for concern in concerns:
        reviews = _concern_reviews(c, concern, user["tenant"])
        prior = any(review["reviewed_by"] == user["id"] for review in reviews)
        eligible = independent_account(user["id"], concern["recorded_by"],
                                       concern["source_created_by"], concern["source_reviewed_by"], concern["prior_approvers"])
        items.append({
            "observation_id": concern["id"], "source_id": concern["source_id"],
            "source_version": concern["source_version"], "version_sha256": concern["version_sha256"],
            "snapshot_sha256": concern["snapshot_sha256"], "observed_at": concern["observed_at"],
            "recorded_by_username": concern["recorded_by_username"], "record": concern["snapshot"]["record"],
            "reviews": reviews, "can_review": eligible and not prior and len(reviews) < MAX_REVIEWS_PER_CONCERN,
            "reviewed_by_current_account": prior,
        })
    return {"hold_active": bool(items), "concerns": items,
            "canonical_pubmed_url": pubmed_record_identity(source["url"]),
            "clearance_available": False,
            "notice": ("Recorded concern reviews document local follow-up only. Approvals remain blocked; no clearance, external referral or clinical determination."
                       if items else "No matching recorded PubMed safety hold. This does not establish clearance, source currency or clinical validity.")}


def install_knowledge(app, ctx):
    router = APIRouter(prefix="/api/dev/knowledge", tags=["reviewed development evidence"],
                       dependencies=[Depends(ctx.same_origin_json)])
    engine = ctx.engine

    # One in-flight lookup per process, two-second minimum separation. This is
    # intentionally a bounded development connector, not a distributed scheduler.
    discovery_lock = threading.Lock()
    next_discovery = 0.0
    receipts = DiscoveryReceipts()

    def receipt_scope(request, user):
        return (user["tenant"], user["id"], sha256(request.cookies.get(COOKIE_NAME, "")))

    def discovery_enabled():
        return (os.getenv("RAPHAEL_DEV_SYNTHETIC_ONLY") == "1"
                and os.getenv("RAPHAEL_ENABLE_PUBLIC_DISCOVERY") == "1")

    @router.get("/discovery/catalog")
    def discovery_catalog(user=Depends(ctx.clinician)):
        from pubmed.discovery import catalog, GENOMICS_RESOURCES
        from pubmed.research_registries import CLINVAR_TOPICS, TRIAL_TOPICS, topics
        specialties = catalog()
        return {"specialties": specialties, "resources": GENOMICS_RESOURCES,
                "providers": [
                    {"id": "pubmed", "label": "PubMed", "topics": specialties},
                    {"id": "clinvar", "label": "ClinVar", "topics": topics(CLINVAR_TOPICS)},
                    {"id": "clinicaltrials", "label": "ClinicalTrials.gov", "topics": topics(TRIAL_TOPICS)},
                ],
                "enabled": discovery_enabled(), "clinical_coverage": False}

    @router.get("/discovery/inventory")
    def reviewed_discovery_inventory(request: Request, user=Depends(ctx.clinician)):
        # No live discovery and no dependence on the external opt-in flag.
        from dev_account import session_active
        with engine.begin() as c:
            c.exec_driver_sql("BEGIN IMMEDIATE")
            if not session_active(c, request, user):
                raise HTTPException(401, "Session revoked.")
            result = discovery_inventory(c, user["tenant"])
            if not session_active(c, request, user):
                raise HTTPException(401, "Session revoked.")
            ctx.audit(c, user, "read_discovery_inventory", "evidence_source")
            return result

    @router.post("/discovery/{provider}")
    async def discover_public(provider: Literal["pubmed", "clinvar", "clinicaltrials"],
                              body: DiscoveryIn, request: Request, user=Depends(ctx.clinician)):
        nonlocal next_discovery
        from pubmed.discovery import discover
        from pubmed.query_identity import pubmed_query
        from pubmed.specialty_catalog import SPECIALTIES
        from pubmed.research_registries import CLINVAR_TOPICS, TRIAL_TOPICS, discover_clinvar, discover_trials
        from dev_account import session_active
        providers = {"pubmed": (SPECIALTIES, discover),
                     "clinvar": (CLINVAR_TOPICS, discover_clinvar),
                     "clinicaltrials": (TRIAL_TOPICS, discover_trials)}
        catalog, lookup = providers[provider]
        if body.specialty not in catalog:
            raise HTTPException(422, "Select a catalog topic for this source; free-text queries are not accepted.")
        if not discovery_enabled():
            raise HTTPException(503, "Public metadata discovery is disabled in this development environment.")
        if not discovery_lock.acquire(blocking=False):
            raise HTTPException(429, "Public discovery is busy; try again later.")
        try:
            if time.monotonic() < next_discovery:
                raise HTTPException(429, "Public discovery cooldown; try again later.")
            with engine.begin() as c:
                if not session_active(c, request, user):
                    raise HTTPException(401, "Session revoked.")
            try:
                async with asyncio.timeout(35):
                    result = await lookup(body.specialty, body.limit)
            except Exception:
                raise HTTPException(503, "Public metadata discovery unavailable; no evidence was indexed.") from None
            finally:
                next_discovery = time.monotonic() + 2
            with engine.begin() as c:
                if not session_active(c, request, user):
                    raise HTTPException(401, "Session revoked.")
                if not discovery_enabled():
                    raise HTTPException(503, "Public metadata discovery was disabled.")
                ctx.audit(c, user, provider + "_bibliographic_discovery", "evidence_source")
            try:
                return receipts.issue(result, provider, body.specialty, receipt_scope(request, user), body.limit,
                                      expected_query=(pubmed_query(catalog[body.specialty][1]) if provider == "pubmed"
                                                      else catalog[body.specialty][1]))
            except (ValueError, TypeError, OverflowError, RecursionError):
                raise HTTPException(503, "Public metadata provenance unavailable; no evidence was indexed.") from None
        finally:
            discovery_lock.release()

    @router.post("/discovery/clinvar/version-candidate")
    async def clinvar_version_candidate(body: ClinVarVersionCandidateIn, request: Request, user=Depends(ctx.clinician)):
        nonlocal next_discovery
        from dev_account import session_active
        from pubmed.research_registries import recheck_clinvar_version
        from pubmed.query_identity import exact_query
        if not discovery_enabled():
            raise HTTPException(503, "Public metadata discovery is disabled.")
        scope = receipt_scope(request, user)
        def candidate():
            try:
                return receipts.resolve_candidate(body.discovery_receipt, scope, "clinvar")
            except (ValueError, TypeError):
                raise HTTPException(409, "Select a current ClinVar discovery candidate.") from None
        if not discovery_lock.acquire(blocking=False):
            raise HTTPException(429, "Public discovery is busy; try again later.")
        try:
            if time.monotonic() < next_discovery:
                raise HTTPException(429, "Public discovery cooldown; try again later.")
            with engine.begin() as c:
                if not session_active(c, request, user):
                    raise HTTPException(401, "Session revoked.")
            original = candidate()
            identifier, topic, url = original["record"]["id"], original["topic"], original["record"]["url"]
            try:
                async with asyncio.timeout(35):
                    result = await recheck_clinvar_version(identifier, topic)
                records = result.get("records")
                if (not isinstance(records, list) or len(records) != 1
                        or records[0].get("id") != identifier or records[0].get("url") != url
                        or not records[0].get("vcv_accession_version_reported")):
                    raise ValueError("Exact ClinVar version identity unavailable.")
            except Exception:
                raise HTTPException(503, "ClinVar version unavailable; no evidence was indexed.") from None
            finally:
                next_discovery = time.monotonic() + 2
            with engine.begin() as c:
                if not session_active(c, request, user):
                    raise HTTPException(401, "Session revoked.")
                if not discovery_enabled():
                    raise HTTPException(503, "Public metadata discovery was disabled.")
                if candidate() != original:
                    raise HTTPException(409, "Discovery candidate changed; repeat discovery.")
                ctx.audit(c, user, "clinvar_version_candidate", "evidence_source")
            try:
                return receipts.issue(result, "clinvar", topic, scope, 1,
                                      expected_query=exact_query("clinvar", identifier, version=True),
                                      origin_snapshot=original)
            except (ValueError, TypeError, OverflowError, RecursionError):
                raise HTTPException(503, "Version provenance unavailable; no evidence was indexed.") from None
        finally:
            discovery_lock.release()

    def exact_source_identity(c, source_id, version_sha256, user, allowed):
        current = _source(c, source_id, user["tenant"])
        _check_quarantine_receipts(c, user["tenant"])
        if current["status"] != "approved" or current["version_sha256"] != version_sha256:
            raise HTTPException(409, "Select the exact approved source version.")
        provenance = _provenance(current)
        _check_review_receipt(c, current)
        if not provenance or provenance.get("provider") not in allowed:
            raise HTTPException(409, "Exact checks require an approved source linked to the selected registry.")
        _checked_monitor_state(c, current, provenance)
        try:
            identity, _, _ = validated_metadata(provenance)
            if identity[2] != current["url"]:
                raise ValueError("Source identity mismatch.")
            return identity[0], identity[1], provenance["topic"], identity[2]
        except (ValueError, TypeError, KeyError):
            raise HTTPException(409, "Stored source identity requires integrity review.") from None

    @router.post("/sources/{source_id}/pubmed-check")
    async def pubmed_check(source_id: int, body: SourceVersionCheckIn, request: Request, user=Depends(ctx.clinician)):
        return await exact_source_check(source_id, body, request, user, {"pubmed"})

    @router.post("/sources/{source_id}/registry-check")
    async def registry_check(source_id: int, body: SourceVersionCheckIn, request: Request, user=Depends(ctx.clinician)):
        return await exact_source_check(source_id, body, request, user, {"clinvar", "clinicaltrials"})

    @router.post("/sources/{source_id}/pubmed-notices-check")
    async def pubmed_notices_check(source_id: int, body: SourceVersionCheckIn, request: Request, user=Depends(ctx.clinician)):
        from pubmed.discovery import recheck_pubmed_notices
        return await exact_source_check(source_id, body, request, user, {"pubmed"},
                                        lookup_override=recheck_pubmed_notices)

    async def exact_source_check(source_id, body, request, user, allowed, *, lookup_override=None):
        nonlocal next_discovery
        from dev_account import session_active
        from pubmed.discovery import recheck_pubmed
        from pubmed.query_identity import exact_query
        from pubmed.research_registries import recheck_clinvar, recheck_clinvar_version, recheck_trials
        lookups = {"pubmed": recheck_pubmed, "clinvar": recheck_clinvar, "clinicaltrials": recheck_trials}
        if not discovery_enabled():
            raise HTTPException(503, "Public metadata discovery is disabled in this development environment.")
        if not discovery_lock.acquire(blocking=False):
            raise HTTPException(429, "Public discovery is busy; try again later.")
        try:
            if time.monotonic() < next_discovery:
                raise HTTPException(429, "Public discovery cooldown; try again later.")
            # Source selection is internal and bound to the current tenant.
            # Only the public identifier derived from its reviewed provenance leaves
            # this workspace. No excerpt, chart or caller-provided query is sent.
            with engine.begin() as c:
                if not session_active(c, request, user):
                    raise HTTPException(401, "Session revoked.")
                provider, identifier, topic, url = exact_source_identity(c, source_id, body.version_sha256, user, allowed)
                reviewed = _provenance(_source(c, source_id, user["tenant"]))
                versioned = provider == "clinvar" and bool(reviewed["record"].get("vcv_accession_version_reported"))
            try:
                async with asyncio.timeout(35):
                    result = await (lookup_override or (recheck_clinvar_version if versioned else lookups[provider]))(identifier, topic)
                records = result.get("records")
                if (not isinstance(records, list) or len(records) != 1 or not isinstance(records[0], dict)
                        or records[0].get("id") != identifier or records[0].get("url") != url
                        or (versioned and not records[0].get("vcv_accession_version_reported"))):
                    raise ValueError("Exact result identity mismatch.")
            except Exception:
                raise HTTPException(503, "Exact source metadata unavailable; no source state changed.") from None
            finally:
                next_discovery = time.monotonic() + 2
            with engine.begin() as c:
                if not session_active(c, request, user):
                    raise HTTPException(401, "Session revoked.")
                if not discovery_enabled():
                    raise HTTPException(503, "Public metadata discovery was disabled.")
                if exact_source_identity(c, source_id, body.version_sha256, user, allowed) != (provider, identifier, topic, url):
                    raise HTTPException(409, "Source identity changed; repeat the check.")
                ctx.audit(c, user, "pubmed_exact_notice_check" if lookup_override else "clinvar_exact_version_check" if versioned else provider + "_exact_metadata_check", "evidence_source", source_id)
            try:
                return receipts.issue(result, provider, topic, receipt_scope(request, user), 1,
                                      observation_binding=(source_id, body.version_sha256),
                                      expected_query=exact_query(provider, identifier, version=versioned,
                                                                 notices=lookup_override is not None))
            except (ValueError, TypeError, OverflowError, RecursionError):
                raise HTTPException(503, "Exact metadata provenance unavailable; no source state changed.") from None
        finally:
            discovery_lock.release()

    @router.get("/sources")
    def sources(request: Request, user=Depends(ctx.clinician)):
        from dev_account import exact_session_transaction
        with exact_session_transaction(engine, request, user) as c:
            states, consistent = _source_intake_history(c, user["tenant"])
            rows = c.execute(text("SELECT s.*,u.username AS reviewed_by_username,d.snapshot_json,d.snapshot_sha256" + _OBSERVATION_COLUMNS +
                                  " FROM dev_evidence_sources s LEFT JOIN dev_users u ON u.id=s.reviewed_by "
                                  "LEFT JOIN dev_evidence_discovery d ON d.source_id=s.id" + _OBSERVATION_JOIN +
                                  " WHERE s.tenant=:t ORDER BY s.id DESC"),
                             {"t": user["tenant"]}).mappings().all()
            ctx.audit(c, user, "list_evidence_sources", "evidence_source")
            return [_intake_status(_source_json(c, dict(row), include_body=False), states, consistent) for row in rows]

    def stage_source(c, body, request, user, *, include_body, intake_membership):
        """Existing immutable version contract, shared by single and packet intake."""
        values = body.model_dump(mode="json", exclude={"discovery_receipt"})
        digest = hashlib.sha256(body.content.encode()).hexdigest()
        snapshot = None
        if body.discovery_receipt is not None:
            try:
                snapshot = receipts.resolve(body.discovery_receipt, receipt_scope(request, user), body.url)
            except ValueError:
                raise HTTPException(409, "Discovery receipt expired, unavailable or mismatched; repeat discovery.") from None
        # Preserve legacy manual-source hashes. A linked version binds the
        # exact server-observed snapshot plus supplied excerpt and rights.
        version_hash = version_digest(values, sha256(snapshot) if snapshot is not None else None)
        existing = c.execute(text("SELECT id FROM dev_evidence_sources WHERE tenant=:t AND url=:u AND version_sha256=:h"),
                             {"t": user["tenant"], "u": body.url, "h": version_hash}).scalar()
        if existing is not None:
            current = _source(c, existing, user["tenant"])
            _check_all_chunks(c, current)
            result = _source_json(c, current, include_body=include_body)
            result["deduplicated"] = True
            return _intake_status(result, intake_membership, True)
        if len(intake_membership) >= source_intake_audit.MAX_HISTORY:
            raise HTTPException(409, "Local source intake history limit reached.")
        version = c.execute(text("SELECT COALESCE(MAX(version),0)+1 FROM dev_evidence_sources WHERE tenant=:t AND url=:u"),
                            {"t": user["tenant"], "u": body.url}).scalar()
        row = c.execute(text("INSERT INTO dev_evidence_sources(tenant,url,version,title,body,content_sha256,version_sha256,"
                             "license_declaration,permission_attested,tier,source_type,org,jurisdiction,source_date,"
                             "evidence_strength,status,created_by,created_at) VALUES "
                             "(:t,:url,:v,:title,:content,:h,:vh,:license_declaration,1,:tier,:source_type,:org,:jurisdiction,"
                             ":source_date,:evidence_strength,'pending',:uid,:at)"),
                        dict(values, t=user["tenant"], v=version, h=digest, vh=version_hash, uid=user["id"], at=_now()))
        source_id = row.lastrowid
        if snapshot is not None:
            c.execute(text("INSERT INTO dev_evidence_discovery(source_id,snapshot_json,snapshot_sha256) VALUES (:s,:j,:h)"),
                      {"s": source_id, "j": snapshot, "h": sha256(snapshot)})
        for ordinal, chunk in enumerate(_chunks(body.content)):
            chunk_id = excerpt_chunk_id(user["tenant"], body.url, version_hash, ordinal, chunk)
            c.execute(text("INSERT INTO dev_evidence_chunks(chunk_id,source_id,ordinal,body) VALUES (:id,:s,:o,:b)"),
                      {"id": chunk_id, "s": source_id, "o": ordinal, "b": chunk})
        current = _source(c, source_id, user["tenant"])
        ctx.audit(c, user, source_intake_audit.EVENT, source_intake_audit.audit_resource(current), source_id)
        intake_membership[source_id] = source_intake_audit.PINNED
        result = _source_json(c, current, include_body=include_body)
        result["deduplicated"] = False
        return _intake_status(result, intake_membership, True)

    @router.post("/sources")
    def intake(body: SourceIn, request: Request, user=Depends(ctx.clinician)):
        from dev_account import exact_session_transaction
        with exact_session_transaction(engine, request, user) as c:
            membership = _checked_source_intake_history(c, user["tenant"])
            return stage_source(c, body, request, user, include_body=True, intake_membership=membership)

    async def read_packet(request: Request):
        # Bound the wire payload before parsing, including chunked requests.
        declared = request.headers.get("content-length")
        if declared is not None:
            try:
                length = int(declared)
                if length < 0:
                    raise ValueError
            except ValueError:
                raise HTTPException(422, "Invalid packet length.") from None
            if length > MAX_PACKET_WIRE_BYTES:
                raise HTTPException(413, "Source packet exceeds the request size limit.")
        raw = bytearray()
        async for part in request.stream():
            if len(raw) + len(part) > MAX_PACKET_WIRE_BYTES:
                raise HTTPException(413, "Source packet exceeds the request size limit.")
            raw.extend(part)
        try:
            return SourcePacketIn.model_validate_json(raw)
        except (ValueError, TypeError):
            # Never reflect malformed submitted excerpts, URLs or receipt values.
            raise HTTPException(422, "Invalid source packet; check required fields and individual permission attestations.") from None

    def checked_packet_history(c, tenant):
        # Inspect lightweight tenant membership across pages, including erased
        # packet rows and duplicate/missing audit events. Only the requested page
        # and detail read the serialized manifests; no automatic repair.
        params = {"t": tenant, "limit": MAX_PACKET_HISTORY + 1, "event": INTAKE_EVENT}
        headers = c.execute(text("SELECT id,actor_id,CASE WHEN length(CAST(manifest_sha256 AS BLOB))=64 "
                                 "THEN manifest_sha256 ELSE NULL END AS manifest_sha256 "
                                 "FROM dev_evidence_source_packets WHERE tenant=:t LIMIT :limit"), params).mappings().all()
        anchors = c.execute(text("SELECT resource_id,actor_id,CASE WHEN length(CAST(resource_type AS BLOB))<=100 "
                                 "THEN resource_type ELSE NULL END AS resource_type FROM dev_audit "
                                 "WHERE tenant=:t AND event=:event LIMIT :limit"), params).mappings().all()
        try:
            return reconcile_packet_history(headers, anchors)
        except (ValueError, TypeError, KeyError):
            raise HTTPException(409, "Stored packet intake audit integrity requires review.") from None

    @router.post("/source-packets")
    def intake_packet(request: Request, user=Depends(ctx.clinician), body: SourcePacketIn=Depends(read_packet)):
        from dev_account import session_active
        if body.confirm_pending_only is not True:
            raise HTTPException(422, "Explicitly confirm pending-only source intake.")
        try:
            validate_packet([item.model_dump(mode="json") for item in body.sources])
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        with engine.begin() as c:
            c.exec_driver_sql("BEGIN IMMEDIATE")
            if not session_active(c, request, user):
                raise HTTPException(401, "Session revoked.")
            membership = checked_packet_history(c, user["tenant"])
            source_membership = _checked_source_intake_history(c, user["tenant"])
            if len(membership) >= MAX_PACKET_HISTORY:
                raise HTTPException(409, "Local packet history limit reached; no packet changes committed.")
            results = []
            manifest_items = []
            for index, item in enumerate(body.sources):
                try:
                    staged = stage_source(c, item, request, user, include_body=False, intake_membership=source_membership)
                except HTTPException as exc:
                    if exc.status_code == 409:
                        # No earlier staged item or audit survives a later failure.
                        raise HTTPException(409, f"Source packet item {index + 1} requires integrity or discovery review; no packet changes committed.") from None
                    raise
                results.append({key: staged[key] for key in (
                    "id", "url", "title", "status", "version", "version_sha256", "deduplicated"
                )} | {"item": index + 1, "discovery_linked": staged["discovery_provenance"] is not None})
                provenance = staged["discovery_provenance"]
                manifest_items.append({"source_id": staged["id"], "version": staged["version"],
                    "version_sha256": staged["version_sha256"],
                    "snapshot_sha256": provenance["snapshot_sha256"] if provenance is not None else None,
                    "status_at_intake": staged["status"], "deduplicated": staged["deduplicated"]})
            # Insert and finalize the manifest in the same write transaction.
            # No incomplete record is visible or committed.
            created_at = _now()
            packet_id = c.execute(text("INSERT INTO dev_evidence_source_packets "
                "(tenant,actor_id,created_at,manifest_json,manifest_sha256) VALUES (:t,:a,:at,'','')"),
                {"t": user["tenant"], "a": user["id"], "at": created_at}).lastrowid
            manifest, digest = encode_manifest(packet_id, user["tenant"], user["id"], created_at, manifest_items)
            c.execute(text("UPDATE dev_evidence_source_packets SET manifest_json=:m,manifest_sha256=:h WHERE id=:id"),
                      {"m": manifest, "h": digest, "id": packet_id})
            # Catch session expiry across the entire bounded write, not just entry.
            if not session_active(c, request, user):
                raise HTTPException(401, "Session revoked.")
            ctx.audit(c, user, INTAKE_EVENT, packet_audit_resource(digest), packet_id)
            count = sum(not item["deduplicated"] for item in results)
            return {"packet_id": packet_id, "manifest_sha256": digest, "created_at": created_at,
                    "intake_audit_status": PACKET_PINNED, "results": results, "created_pending": count, "deduplicated": len(results) - count,
                    "auto_approved": False, "indexed": False,
                    "notice": "New versions are pending; existing identical versions retain their prior status. Each version requires individual review."}

    def checked_manifest(row):
        try:
            return verify_manifest(row)
        except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
            raise HTTPException(409, "Stored packet manifest integrity requires review.") from None

    @router.get("/source-packets")
    def packet_history(request: Request, before: int | None = Query(default=None, ge=1, le=9223372036854775807),
                       user=Depends(ctx.clinician)):
        from dev_account import session_active
        with engine.begin() as c:
            c.exec_driver_sql("BEGIN IMMEDIATE")
            if not session_active(c, request, user):
                raise HTTPException(401, "Session revoked.")
            membership = checked_packet_history(c, user["tenant"])
            rows = c.execute(text("SELECT * FROM dev_evidence_source_packets WHERE tenant=:t "
                + ("AND id<:before " if before is not None else "") + "ORDER BY id DESC LIMIT :limit"),
                {"t": user["tenant"], "before": before, "limit": MAX_HISTORY_PAGE + 1}).mappings().all()
            page = rows[:MAX_HISTORY_PAGE]
            results = [packet_summary(row, checked_manifest(row)) |
                       {"intake_audit_status": membership[row["id"]]} for row in page]
            if not session_active(c, request, user):
                raise HTTPException(401, "Session revoked.")
            ctx.audit(c, user, "list_evidence_source_packets", "evidence_source_packet")
            return {"packets": results, "next_before": page[-1]["id"] if len(rows) > MAX_HISTORY_PAGE else None,
                    "notice": "Historical intake only; individual source review and current eligibility are separate."}

    @router.get("/source-packets/{packet_id}")
    def packet_detail(request: Request, packet_id: int = Path(ge=1, le=9223372036854775807),
                      user=Depends(ctx.clinician)):
        from dev_account import session_active
        with engine.begin() as c:
            c.exec_driver_sql("BEGIN IMMEDIATE")
            if not session_active(c, request, user):
                raise HTTPException(401, "Session revoked.")
            membership = checked_packet_history(c, user["tenant"])
            row = c.execute(text("SELECT * FROM dev_evidence_source_packets WHERE id=:id AND tenant=:t"),
                            {"id": packet_id, "t": user["tenant"]}).mappings().first()
            if row is None:
                raise HTTPException(404, "Source packet not found.")
            items = checked_manifest(row)
            results = []
            for index, item in enumerate(items):
                try:
                    current = _source(c, item["source_id"], user["tenant"])
                    _check_all_chunks(c, current)
                    provenance = _provenance(current)
                    _checked_monitor_state(c, current, provenance)
                    if (current["version"] != item["version"] or
                            current["version_sha256"] != item["version_sha256"] or
                            current["snapshot_sha256"] != item["snapshot_sha256"] or
                            current["status"] not in PACKET_STATUS):
                        raise HTTPException(409, "Source binding mismatch.")
                except HTTPException:
                    raise HTTPException(409, f"Stored packet item {index + 1} requires integrity review.") from None
                results.append({**item, "item": index + 1, "title": current["title"],
                                "current_status": current["status"]})
            if not session_active(c, request, user):
                raise HTTPException(401, "Session revoked.")
            ctx.audit(c, user, "read_evidence_source_packet", "evidence_source_packet", packet_id)
            return {**packet_summary(row, items), "intake_audit_status": membership[packet_id], "items": results,
                    "notice": "Recorded and current source status only; not a clinical or retrieval eligibility determination."}

    @router.get("/sources/{source_id}")
    def source(source_id: int, request: Request, user=Depends(ctx.clinician)):
        from dev_account import exact_session_transaction
        with exact_session_transaction(engine, request, user) as c:
            current = _source(c, source_id, user["tenant"])
            _check_quarantine_receipts(c, user["tenant"])
            result = _source_json(c, current)
            states, consistent = _source_intake_history(c, user["tenant"])
            result = _intake_status(result, states, consistent)
            result["review_receipt"] = _review_receipt_status(c, current)
            result["safety_hold"] = _safety_hold(c, current, user)
            result["clinvar_version_requirement"] = _clinvar_version_requirement(c, current, _provenance(current))
            result["trial_quarantine_requirement"] = _trial_quarantine_requirement(c, current, _provenance(current))
            ctx.audit(c, user, "read_evidence_source", "evidence_source", source_id)
            return result

    @router.post("/sources/{source_id}/approve")
    def approve(source_id: int, request: Request, body: SourceReviewIn | None = None, user=Depends(ctx.clinician)):
        from dev_account import exact_session_transaction
        with exact_session_transaction(engine, request, user) as c:
            current = _source(c, source_id, user["tenant"])
            _check_quarantine_receipts(c, user["tenant"])
            if current["status"] in {"revoked", "superseded"}:
                raise HTTPException(409, "Revoked or superseded versions cannot be reapproved; submit a new version.")
            membership = _checked_source_intake_history(c, user["tenant"])
            if (current["status"] == "pending" and membership[source_id] == source_intake_audit.LEGACY
                    and (body is None or body.version_sha256 != current["version_sha256"]
                         or body.provenance_reviewed is not True)):
                raise HTTPException(409, "Legacy intake needs explicit exact-version and permission review.")
            provenance = _provenance(current)
            if body is not None and body.version_sha256 is not None and body.version_sha256 != current["version_sha256"]:
                raise HTTPException(409, "Review the exact source version first.")
            if provenance is not None:
                _checked_monitor_state(c, current, provenance)
                if (body is None or body.version_sha256 != current["version_sha256"]
                        or body.provenance_reviewed is not True):
                    raise HTTPException(409, "Review the exact excerpt, permission and discovery snapshot first.")
            newer = c.execute(text("SELECT 1 FROM dev_evidence_sources WHERE tenant=:t AND url=:u AND version>:v AND status IN ('approved','superseded','revoked') LIMIT 1"),
                              {"t": user["tenant"], "u": current["url"], "v": current["version"]}).scalar()
            if newer:
                raise HTTPException(409, "A newer version has been reviewed or revoked; submit a new version.")
            requirement = _clinvar_version_requirement(c, current, provenance)
            if requirement and requirement["approval_blocked"]:
                raise HTTPException(409, "Reviewed or quarantined ClinVar metadata requires current EFetch version provenance at the exact canonical URL.")
            trial_requirement = _trial_quarantine_requirement(c, current, provenance)
            if trial_requirement and trial_requirement["approval_blocked"]:
                raise HTTPException(409, "Recorded trial metadata change requires current discovery provenance at the exact canonical NCT URL.")
            # A positive concern follows the recognized PubMed record identity,
            # independently of the exact URL's immutable version history.
            if _pubmed_concerns(c, user["tenant"], current["url"]):
                raise HTTPException(409, "Recorded PubMed safety concern requires independent resolution; ordinary reapproval is blocked.")
            _check_exact_url_quarantine(c, current, provenance)
            _check_all_chunks(c, current)
            receipt = _receipt_row(c, source_id)
            if receipt is not None:
                _check_review_receipt(c, current)
            else:
                if (_receipt_anchors(c, user["tenant"], source_id)
                        or _receipt_closures(c, user["tenant"], source_id)):
                    raise HTTPException(409, REVIEW_RECEIPT_ERROR)
                if current["status"] == "approved" and (body is None or
                        body.version_sha256 != current["version_sha256"] or not body.provenance_reviewed):
                    raise HTTPException(409, "Existing approval needs explicit exact-version and permission review to create a receipt.")
            c.execute(text("DELETE FROM dev_evidence_fts WHERE chunk_id IN (SELECT ch.chunk_id FROM dev_evidence_chunks ch "
                           "JOIN dev_evidence_sources s ON s.id=ch.source_id WHERE s.tenant=:t AND s.url=:u)"),
                      {"t": user["tenant"], "u": current["url"]})
            prior_ids = c.execute(text("SELECT id FROM dev_evidence_sources WHERE tenant=:t AND url=:u "
                                       "AND status='approved' AND id!=:id"),
                                  {"t": user["tenant"], "u": current["url"], "id": source_id}).scalars().all()
            for prior_id in prior_ids:
                _close_review_receipt(c, prior_id, "superseded", actor_id=user["id"])
            c.execute(text("UPDATE dev_evidence_sources SET status='superseded' WHERE tenant=:t AND url=:u "
                           "AND status='approved' AND id!=:id"),
                      {"t": user["tenant"], "u": current["url"], "id": source_id})
            if receipt is None:
                c.execute(text("UPDATE dev_evidence_sources SET status='approved',reviewed_by=:uid,reviewed_at=:at WHERE id=:id"),
                          {"id": source_id, "uid": user["id"], "at": _now()})
                _record_review_receipt(c, _source(c, source_id, user["tenant"]), user, ctx)
            c.execute(text("INSERT INTO dev_evidence_fts(chunk_id,title,body) SELECT chunk_id,:title,body "
                           "FROM dev_evidence_chunks WHERE source_id=:id"), {"title": current["title"], "id": source_id})
            ctx.audit(c, user, "approve_evidence_source", "evidence_source", source_id)
            alias_withdrawals = 0
            if provenance and provenance["provider"] == "clinvar" and provenance["record"].get("vcv_accession_version_reported"):
                alias_withdrawals = _withdraw_clinvar_aliases(c, user["tenant"], current["url"], actor_id=user["id"])
            approved = _source(c, source_id, user["tenant"])
            result = _intake_status(_source_json(c, approved), membership, True)
            result["review_receipt"] = _review_receipt_status(c, approved)
            result["identity_alias_withdrawals"] = alias_withdrawals
            return result

    @router.post("/sources/{source_id}/concerns/{observation_id}/reviews")
    def review_concern(source_id: int, observation_id: int, body: ConcernReviewIn,
                       request: Request, user=Depends(ctx.clinician)):
        from dev_account import exact_session_transaction
        if body.confirm_review_without_clearance is not True:
            raise HTTPException(422, "Explicitly acknowledge that this review does not clear the hold.")
        with exact_session_transaction(engine, request, user) as c:
            source = _source(c, source_id, user["tenant"])
            _check_quarantine_receipts(c, user["tenant"])
            concern = next((item for item in _pubmed_concerns(c, user["tenant"], source["url"])
                            if item["source_id"] == source_id and item["id"] == observation_id), None)
            if concern is None:
                raise HTTPException(404, "Recorded concern not found for this source version.")
            if not exact_review_binding(concern, body.version_sha256, body.snapshot_sha256):
                raise HTTPException(409, "Review the exact quarantined version and recorded observation.")
            if not independent_account(user["id"], concern["recorded_by"],
                                       concern["source_created_by"], concern["source_reviewed_by"], concern["prior_approvers"]):
                raise HTTPException(403, "A separate clinician account from the source author, approver and observation recorder is required.")
            reviews = _concern_reviews(c, concern, user["tenant"])
            prior = next((item for item in reviews if item["reviewed_by"] == user["id"]), None)
            if prior is not None:
                if prior["disposition"] != body.disposition:
                    raise HTTPException(409, "Recorded concern reviews are immutable.")
                return {"review": prior, "hold_active": True, "clearance_available": False, "deduplicated": True}
            if len(reviews) >= MAX_REVIEWS_PER_CONCERN:
                raise HTTPException(409, "Local concern review history limit reached; the hold remains active.")
            row = c.execute(text(
                "INSERT INTO dev_evidence_concern_reviews(observation_id,version_sha256,snapshot_sha256,"
                "disposition,reviewed_by,reviewed_at) VALUES(:o,:v,:s,:d,:u,:at)"),
                {"o": observation_id, "v": body.version_sha256, "s": body.snapshot_sha256,
                 "d": body.disposition, "u": user["id"], "at": _now()})
            review_id = row.lastrowid
            ctx.audit(c, user, "record_evidence_concern_review", "evidence_concern_review", review_id)
            review = next(item for item in _concern_reviews(c, concern, user["tenant"]) if item["id"] == review_id)
            return {"review": review, "hold_active": True, "clearance_available": False, "deduplicated": False}

    @router.post("/sources/{source_id}/revoke")
    def revoke(source_id: int, request: Request, user=Depends(ctx.clinician)):
        from dev_account import exact_session_transaction
        with exact_session_transaction(engine, request, user) as c:
            current = _source(c, source_id, user["tenant"])
            _withdraw_source(c, source_id, actor_id=user["id"])
            _record_explicit_withdrawal(c, current, user, ctx)
            try:
                return _source_json(c, _source(c, source_id, user["tenant"]))
            except HTTPException as exc:
                if exc.status_code != 409:
                    raise
                # An integrity failure must not make a source impossible to withdraw.
                return {"id": source_id, "status": "revoked", "version_sha256": current["version_sha256"],
                        "verification_notice": "Source revoked; stored provenance requires integrity review."}

    @router.get("/sources/{source_id}/observations")
    def observations(source_id: int, request: Request, user=Depends(ctx.clinician)):
        from dev_account import exact_session_transaction
        with exact_session_transaction(engine, request, user) as c:
            current = _source(c, source_id, user["tenant"])
            _check_quarantine_receipts(c, user["tenant"])
            rows = c.execute(text("SELECT o.*,u.username AS recorded_by_username FROM dev_evidence_observations o "
                                  "JOIN dev_users u ON u.id=o.recorded_by WHERE o.source_id=:s ORDER BY o.id DESC LIMIT 20"),
                             {"s": source_id}).mappings().all()
            count = c.execute(text("SELECT count(*) FROM dev_evidence_observations WHERE source_id=:s"),
                              {"s": source_id}).scalar()
            original = _provenance(current)
            _checked_monitor_state(c, current, original)
            items = []
            for row in rows:
                item = _observation_json(row)
                try:
                    expected, observed_at = compare_observation(original, item["snapshot"])
                    if (row["version_sha256"] != current["version_sha256"] or expected != row["outcome"]
                            or observed_at != row["observed_at"]):
                        raise ValueError("Inconsistent observation history.")
                except (ValueError, TypeError):
                    raise HTTPException(409, "Stored observation integrity check failed.") from None
                items.append(item)
            ctx.audit(c, user, "read_evidence_observations", "evidence_source", source_id)
            return {"source_id": source_id, "version_sha256": current["version_sha256"],
                    "count": count, "observations": items,
                    "notice": "Metadata observations only; no clinical currency or retraction finding."}

    @router.post("/sources/{source_id}/observations")
    def observe(source_id: int, body: ObservationIn, request: Request, user=Depends(ctx.clinician)):
        from dev_account import exact_session_transaction
        if body.confirm_quarantine_if_changed is not True:
            raise HTTPException(422, "Explicitly confirm quarantine if metadata has changed.")
        with exact_session_transaction(engine, request, user) as c:
            current = _source(c, source_id, user["tenant"])
            _check_quarantine_receipts(c, user["tenant"])
            if current["version_sha256"] != body.version_sha256 or current["snapshot_json"] is None:
                raise HTTPException(409, "Select the exact discovery-linked source version.")
            original = _provenance(current)
            _checked_monitor_state(c, current, original)
            try:
                snapshot = receipts.resolve(body.discovery_receipt, receipt_scope(request, user), current["url"],
                                            observation_binding=(source_id, current["version_sha256"]))
                candidate = json.loads(snapshot)
            except (ValueError, TypeError):
                raise HTTPException(409, "Discovery receipt expired, unavailable or mismatched; repeat discovery.") from None
            digest = sha256(snapshot)
            existing = c.execute(text("SELECT o.*,u.username AS recorded_by_username FROM dev_evidence_observations o "
                                      "JOIN dev_users u ON u.id=o.recorded_by WHERE o.source_id=:s AND o.snapshot_sha256=:h"),
                                 {"s": source_id, "h": digest}).mappings().first()
            if existing:
                return {"source_id": source_id, "status": current["status"],
                        "observation": _observation_json(existing), "deduplicated": True,
                        "identity_alias_withdrawals": 0}
            if current["status"] != "approved":
                raise HTTPException(409, "Only an approved source version can receive a new observation.")
            _check_review_receipt(c, current)
            try:
                outcome, observed_at = compare_observation(original, candidate, current["last_observed_at"])
            except (ValueError, TypeError):
                raise HTTPException(409, "Use a newer matching metadata observation; no source was changed.") from None
            count = c.execute(text("SELECT count(*) FROM dev_evidence_observations WHERE source_id=:s"),
                              {"s": source_id}).scalar()
            if count >= MAX_UNCHANGED_OBSERVATIONS and outcome == "metadata_unchanged":
                raise HTTPException(409, "Routine observation history is full; review a new source version.")
            row = c.execute(text("INSERT INTO dev_evidence_observations(source_id,version_sha256,snapshot_json,snapshot_sha256,"
                                 "observed_at,outcome,recorded_by,recorded_at) VALUES(:s,:v,:j,:h,:o,:r,:u,:at)"),
                            {"s": source_id, "v": current["version_sha256"], "j": snapshot, "h": digest,
                             "o": observed_at, "r": outcome, "u": user["id"], "at": _now()})
            observation_id = row.lastrowid
            alias_withdrawals = 0
            if outcome == "metadata_changed_quarantined":
                _withdraw_source(c, source_id, actor_id=user["id"])
                if candidate["provider"] == "pubmed" and publication_safety_concern(candidate["record"]):
                    alias_withdrawals = _withdraw_pubmed_aliases(
                        c, user["tenant"], current["url"], actor_id=user["id"])
                elif candidate["provider"] == "clinvar" and candidate["record"].get("vcv_accession_version_reported"):
                    alias_withdrawals = _withdraw_clinvar_aliases(
                        c, user["tenant"], current["url"], actor_id=user["id"])
                elif candidate["provider"] == "clinicaltrials":
                    alias_withdrawals = _withdraw_trial_aliases(
                        c, user["tenant"], current["url"], actor_id=user["id"])
            ctx.audit(c, user, outcome, "evidence_source", source_id)
            if outcome == quarantine_receipts.EVENT:
                _record_quarantine_receipt(c, user["tenant"], source_id)
            else:
                _record_monitor_receipt(c, user["tenant"], source_id)
            recorded = c.execute(text("SELECT o.*,u.username AS recorded_by_username FROM dev_evidence_observations o "
                                      "JOIN dev_users u ON u.id=o.recorded_by WHERE o.id=:id"),
                                 {"id": observation_id}).mappings().one()
            return {"source_id": source_id, "status": "revoked" if outcome == "metadata_changed_quarantined" else current["status"],
                    "observation": _observation_json(recorded), "deduplicated": False,
                    "identity_alias_withdrawals": alias_withdrawals}

    @router.post("/search")
    def search(body: SearchIn, request: Request, user=Depends(ctx.clinician)):
        from medical_terms import expand_query
        from dev_account import session_active
        scope = None
        if body.discovery_scope is not None:
            try:
                scope = require_scope(body.discovery_scope.provider, body.discovery_scope.topic)
            except ValueError:
                raise HTTPException(422, "Select a fixed discovery provider and topic.") from None
            if body.use_terms:
                raise HTTPException(422, "Discovery-scoped search cannot expand unscoped terminology.")
        with engine.begin() as c:
            # Alias selection and resulting retrieval share a durable SQLite
            # snapshot. A concurrent revocation cannot interleave the two.
            c.exec_driver_sql("BEGIN IMMEDIATE")
            if not session_active(c, request, user):
                raise HTTPException(401, "Session revoked.")
            normalization = expand_query(engine,user["tenant"],body.query,connection=c) if body.use_terms else {"query":body.query,"status":"disabled","mappings":[]}
            if normalization["status"] == "integrity_review_required":
                raise HTTPException(409, "Stored terminology integrity requires review; no alias search was performed.")
            results = search_evidence(engine, user["tenant"], normalization["query"], body.top_k,
                                      include_discovery_provenance=True, discovery_scope=scope, connection=c)
            if not session_active(c, request, user):
                raise HTTPException(401, "Session revoked.")
            ctx.audit(c, user, "search_evidence", "evidence_source")
        return {"results": results, "normalization": normalization, "retrieval_method": "sqlite_fts5_lexical",
                "discovery_scope": {"provider": scope[0], "topic": scope[1]} if scope else None,
                "notice": "Only clinician-reviewed supplied excerpts are searched; source truth and permission are not independently verified."
                          + (" Scope is the original discovery query, not verified specialty relevance." if scope else "")}

    @router.get("/citations/{chunk_id}")
    def citation(chunk_id: str, request: Request, user=Depends(ctx.clinician)):
        from dev_account import session_active
        with engine.begin() as c:
            c.exec_driver_sql("BEGIN IMMEDIATE")
            if not session_active(c, request, user):
                raise HTTPException(401, "Session revoked.")
            row = c.execute(text("SELECT ch.*,s.url,s.title,s.version,s.content_sha256,s.version_sha256,s.reviewed_at,"
                                 "s.license_declaration,u.username AS reviewed_by,d.snapshot_json,d.snapshot_sha256" +
                                 _OBSERVATION_COLUMNS + " FROM dev_evidence_chunks ch "
                                 "JOIN dev_evidence_sources s ON s.id=ch.source_id LEFT JOIN dev_users u ON u.id=s.reviewed_by "
                                 "LEFT JOIN dev_evidence_discovery d ON d.source_id=s.id" + _OBSERVATION_JOIN +
                                 " WHERE ch.chunk_id=:id AND s.tenant=:t AND s.status='approved'"),
                            {"id": chunk_id, "t": user["tenant"]}).mappings().first()
            if not row:
                raise HTTPException(404, "Approved citation not found.")
            _inventory_budget(c, user["tenant"])
            _check_review_membership(c, user["tenant"])
            stored_source = _source(c, row["source_id"], user["tenant"])
            _, provenance, _ = _check_source_lineage(c, stored_source)
            _check_approved_lineage(c, user["tenant"], stored_source, provenance)
            if not session_active(c, request, user):
                raise HTTPException(401, "Session revoked.")
            ctx.audit(c, user, "resolve_evidence_citation", "evidence_source", row["source_id"])
            result = {key: value for key, value in row.items() if key not in {
                "snapshot_json", "snapshot_sha256", "last_observed_at", "last_observation_outcome",
                "last_snapshot_json", "last_snapshot_sha256", "last_version_sha256"}}
            return dict(result, discovery_provenance=provenance, metadata_monitor=_monitor_state(row, provenance),
                        review_status="clinician_reviewed_not_independently_verified")

    @router.get("/status")
    def status(request: Request, user=Depends(ctx.clinician)):
        from dev_account import session_active
        with engine.begin() as c:
            c.exec_driver_sql("BEGIN IMMEDIATE")
            if not session_active(c, request, user):
                raise HTTPException(401, "Session revoked.")
            result = inventory_status(discovery_inventory(c, user["tenant"]))
            if not session_active(c, request, user):
                raise HTTPException(401, "Session revoked.")
        return {"retrieval_method": "sqlite_fts5_lexical", **result,
                "coverage": "Only locally checked, clinician-approved supplied excerpts; no comprehensive coverage claim.",
                "source_verification": "clinician_attestation_only", "external_connectors": "not invoked"}

    app.include_router(router)
    from medical_terms import install_terms
    install_terms(app,ctx)
