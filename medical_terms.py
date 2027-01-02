"""Source-version-bound local vocabulary;not a licensed ontology or clinical validation.

Only explicit clinician-reviewed aliases are used,with opt-in retrieval. No
provider requests,patient context,automatic terminology import or code claims.
"""
import json
import re
from typing import Literal
from contextlib import nullcontext
from fastapi import APIRouter,Depends,HTTPException,Request
from pydantic import BaseModel,ConfigDict,Field,StrictBool,field_validator
from sqlalchemy import text
from database import execute_sqlite_script
from pubmed.term_integrity import normalized, term_digest, verified_mapping, canonical_in_source

SCHEMA='''
CREATE TABLE IF NOT EXISTS dev_medical_terms (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 tenant TEXT NOT NULL,
 source_id INTEGER NOT NULL REFERENCES dev_evidence_sources(id),
 source_version_sha256 TEXT NOT NULL,
 canonical TEXT NOT NULL,
 aliases TEXT NOT NULL,
 specialty TEXT NOT NULL,
 kind TEXT NOT NULL CHECK(kind IN ('condition','symptom','procedure','test','medication','other')),
 content_sha256 TEXT NOT NULL,
 status TEXT NOT NULL CHECK(status IN ('pending','reviewed','revoked')),
 created_by INTEGER NOT NULL REFERENCES dev_users(id),
 created_at TEXT NOT NULL,
 reviewed_by INTEGER REFERENCES dev_users(id),
 reviewed_at TEXT,
 UNIQUE(tenant,content_sha256)
);
CREATE INDEX IF NOT EXISTS dev_medical_terms_tenant ON dev_medical_terms(tenant,status,source_id);
CREATE INDEX IF NOT EXISTS dev_term_review_audit ON dev_audit(tenant,event,resource_id)
 WHERE event IN ('review_medical_term','revoke_medical_term');
'''
NOTICE='Local clinician-attested terminology only;not a licensed standard ontology,independent clinical validation or specialty competence. Source supersession/revocation disables associated aliases.'

def init_terms(connection):execute_sqlite_script(connection,SCHEMA)

class TermIn(BaseModel):
    model_config=ConfigDict(extra='forbid',str_strip_whitespace=True)
    source_id:int=Field(gt=0)
    source_version_sha256:str=Field(pattern=r'^[0-9a-f]{64}$')
    canonical:str=Field(min_length=2,max_length=120)
    aliases:list[str]=Field(min_length=1,max_length=12)
    specialty:str=Field(min_length=2,max_length=80)
    kind:Literal['condition','symptom','procedure','test','medication','other']='other'
    @field_validator('canonical','specialty')
    @classmethod
    def phrase(cls,value):
        if not normalized(value) or any(ord(ch)<32 for ch in value):raise ValueError('Use a bounded readable term.')
        return value
    @field_validator('aliases')
    @classmethod
    def phrases(cls,values):
        if any(not isinstance(v,str) or not 2<=len(v.strip())<=120 or not normalized(v) or any(ord(ch)<32 for ch in v) for v in values):raise ValueError('Aliases require readable phrases of2to120characters.')
        return sorted(set(normalized(v) for v in values))

class ReviewIn(BaseModel):
    model_config=ConfigDict(extra='forbid')
    content_sha256:str=Field(pattern=r'^[0-9a-f]{64}$')
    source_version_sha256:str=Field(pattern=r'^[0-9a-f]{64}$')
    content_reviewed:StrictBool


MAX_ACTIVE_TERMS = 2000
MAX_BOUND_SOURCE_CHARS = 20_000_000
MAX_TERM_HISTORY = 4000
MAX_TERM_HISTORY_EVENTS = 12000
REVIEW_PREFIX = "medical_term_review:v1:"


def review_resource(row):
    # Separate audit digest pins the exact reviewed mapping and reviewer, not
    # simply the current (potentially coherently rewritten) mapping checksum.
    payload = {key: row[key] for key in (
        "id", "tenant", "source_id", "source_version_sha256", "content_sha256",
        "created_by", "created_at", "reviewed_by", "reviewed_at")}
    return REVIEW_PREFIX + term_digest(payload)


def exact_review_matches(row, event):
    try:
        return event["actor_id"] == row["reviewed_by"] and event["resource_type"] == review_resource(row)
    except (TypeError, ValueError, KeyError, OverflowError, RecursionError):
        return False


def valid_withdrawal(events):
    return len(events) == 1 and events[0]["resource_type"] == "medical_term" and type(events[0]["actor_id"]) is int and events[0]["actor_id"] > 0


def review_history(c, tenant):
    """Reconcile bounded tenant mapping and review/withdrawal audit membership.

    Legacy reviews are never silently pinned. A revoked row is terminal; safe
    explicit withdrawal remains possible even if its prior review is damaged.
    The local audit and mapping share one database (not an external signature).
    """
    rows = c.execute(text("SELECT id,tenant,source_id,source_version_sha256,content_sha256,created_by,created_at,reviewed_by,reviewed_at,status FROM dev_medical_terms WHERE tenant=:t ORDER BY id LIMIT :limit"),
                     {"t": tenant, "limit": MAX_TERM_HISTORY + 1}).mappings().all()
    events = c.execute(text("SELECT id,actor_id,event,resource_type,resource_id FROM dev_audit "
                            "WHERE tenant=:t AND event IN ('review_medical_term','revoke_medical_term') "
                            "ORDER BY id LIMIT :limit"),
                       {"t": tenant, "limit": MAX_TERM_HISTORY_EVENTS + 1}).mappings().all()
    if len(rows) > MAX_TERM_HISTORY or len(events) > MAX_TERM_HISTORY_EVENTS:
        return {}, "coverage_budget_exceeded", None
    by_id = {row["id"]: [] for row in rows}
    orphan = False
    for event in events:
        identifier = event["resource_id"]
        if identifier not in by_id:
            orphan = True
        else:
            by_id[identifier].append(event)
    states, affected = {}, None
    for row in rows:
        identifier = row["id"]
        history = by_id[identifier]
        reviews = [e for e in history if e["event"] == "review_medical_term"]
        withdrawals = [e for e in history if e["event"] == "revoke_medical_term"]
        legacy = [e for e in reviews if e["resource_type"] == "medical_term"]
        exact = [e for e in reviews if isinstance(e["resource_type"], str)
                 and e["resource_type"].startswith(REVIEW_PREFIX)]
        state = "integrity_review_required"
        if row["status"] == "revoked":
            # A damaged prior review can be withdrawn, but never reused.
            if valid_withdrawal(withdrawals):
                state = "withdrawn"
        elif not withdrawals:
            if row["status"] == "pending" and not reviews:
                state = "pending"
            elif row["status"] == "reviewed" and type(row["reviewed_by"]) is int and row["reviewed_by"] > 0 and isinstance(row["reviewed_at"],str) and row["reviewed_at"]:
                if (len(exact) == 1 and len(legacy) <= 1 and len(reviews) == len(exact) + len(legacy)
                        and (not legacy or legacy[0]["id"] < exact[0]["id"])
                        and exact_review_matches(row,exact[0])):
                    state = "exact_review_audit"
                elif (len(reviews) == 1 and len(legacy) == 1
                      and legacy[0]["actor_id"] == row["reviewed_by"]):
                    state = "legacy_unpinned"
        states[identifier] = state
        if state == "integrity_review_required" and affected is None:
            affected = identifier
    if orphan or affected is not None:
        return states, "integrity_review_required", affected
    return states, "verified", None


def active_rows(connection,tenant):
    return connection.execute(text("SELECT t.* FROM dev_medical_terms t JOIN dev_evidence_sources s ON s.id=t.source_id WHERE t.tenant=:tenant AND s.tenant=:tenant AND t.status='reviewed' AND s.status='approved' AND t.source_version_sha256=s.version_sha256 ORDER BY t.id LIMIT 2001"),{'tenant':tenant}).mappings().all()


def checked_mapping(row):
    try:
        return verified_mapping(row)
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        raise HTTPException(409, "Stored terminology integrity requires review.") from None


def checked_source(c, tenant, source_id, version):
    from dev_knowledge import _source, _checked_chunks, _provenance, _checked_monitor_state, _check_approved_lineage, _check_quarantine_receipts
    source = _source(c, source_id, tenant)
    if source["status"] != "approved" or source["version_sha256"] != version:
        raise HTTPException(409, "Current approved source version required.")
    _checked_chunks(source)
    provenance = _provenance(source)
    _checked_monitor_state(c,source,provenance)
    _check_quarantine_receipts(c, tenant)
    _check_approved_lineage(c, tenant, source, provenance)
    return " " + normalized(source["title"] + " " + source["body"]) + " ", len(source["title"]) + len(source["body"])


def verified_active_rows(c, tenant, history=None):
    """One bounded, all-or-nothing eligibility snapshot; no partial expansion."""
    states, integrity, affected = review_history(c, tenant) if history is None else history
    if integrity != "verified":
        return [], integrity, affected
    rows = active_rows(c, tenant)
    if len(rows) > MAX_ACTIVE_TERMS:
        return [], "coverage_budget_exceeded", None
    sources, total = {}, 0
    try:
        for row in rows:
            if states.get(row["id"]) != "exact_review_audit":
                raise HTTPException(409, "Exact terminology review required.")
            checked_mapping(row)
            key = (row["source_id"], row["source_version_sha256"])
            if key not in sources:
                source_text, size = checked_source(c, tenant, *key)
                total += size
                if total > MAX_BOUND_SOURCE_CHARS:
                    return [], "coverage_budget_exceeded", None
                sources[key] = source_text
            if not canonical_in_source(row["canonical"], sources[key]):
                raise HTTPException(409, "Stored terminology source phrase requires review.")
    except HTTPException as exc:
        if exc.status_code not in (404, 409):
            raise
        return [], "integrity_review_required", row["id"]
    return rows, "verified", None


def expand_query(engine,tenant,query,*,connection=None):
    """All-or-nothing bounded expansion;ambiguous aliases never choose a meaning."""
    with (nullcontext(connection) if connection is not None else engine.begin()) as conn:
        if connection is None:
            conn.exec_driver_sql("BEGIN")
        rows, integrity, _ = verified_active_rows(conn, tenant)
    if integrity != "verified":
        return {'query':query,'status':integrity,'mappings':[]}
    lookup={};matching=[];phrase=' '+normalized(query)+' '
    for row in rows:
        for alias in checked_mapping(row):
            if ' '+alias+' ' in phrase:
                lookup.setdefault(alias,set()).add(normalized(row['canonical']))
                matching.append(row)
    if any(len(values)>1 for values in lookup.values()):return {'query':query,'status':'ambiguous_no_expansion','mappings':[]}
    selected={row['id']:row for row in matching}
    terms=sorted({row['canonical'] for row in selected.values()})
    candidate=query+(' '+' '.join(terms) if terms else '')
    # Existing lexical contract supports at most20tokens. Never truncate an
    # expanded meaning or turn a long query into a misleading partial mapping.
    if len(set(re.findall(r'\b\w{2,64}\b',candidate.lower())))>20 or len(candidate)>1000:return {'query':query,'status':'query_budget_exceeded','mappings':[]}
    return {'query':candidate,'status':'expanded' if terms else 'no_reviewed_alias_match','mappings':[{'term_id':row['id'],'canonical':row['canonical'],'source_id':row['source_id'],'source_version_sha256':row['source_version_sha256']} for row in selected.values()]}


def install_terms(app,ctx):
    from dev_knowledge import _now
    router=APIRouter(prefix='/api/dev/knowledge/terms',tags=['reviewed local terminology'],dependencies=[Depends(ctx.same_origin_json)])
    def get_term(c,identifier,user):
        row=c.execute(text('SELECT * FROM dev_medical_terms WHERE id=:id AND tenant=:tenant'),{'id':identifier,'tenant':user['tenant']}).mappings().first()
        if not row:raise HTTPException(404,'Term not found.')
        return row
    def output(row, lineage=None):
        try:
            if lineage == "integrity_review_required":
                raise HTTPException(409, "Stored terminology review integrity requires review.")
            aliases = checked_mapping(row)
        except HTTPException:
            # Preserve identifiers needed to withdraw the record, but do not
            # present corrupted phrases as reviewed vocabulary.
            return {**{key: row[key] for key in ("id", "source_id", "source_version_sha256", "content_sha256", "status")},
                    "canonical":"Mapping requires integrity review", "aliases":[], "specialty":"Unavailable", "kind":"other",
                    "integrity_status":"integrity_review_required", "review_lineage_status":lineage, "independently_clinically_validated":False}
        return dict(row,aliases=aliases,integrity_status="verified_payload_only",review_lineage_status=lineage,independently_clinically_validated=False)
    @router.get('')
    def listing(request: Request,user=Depends(ctx.clinician)):
        from dev_account import exact_session_transaction
        with exact_session_transaction(ctx.engine, request, user) as c:
            rows=c.execute(text('SELECT * FROM dev_medical_terms WHERE tenant=:tenant ORDER BY id DESC LIMIT 200'),{'tenant':user['tenant']}).mappings().all()
            history=review_history(c,user['tenant'])
            states=history[0]
            eligible,integrity,affected=verified_active_rows(c,user['tenant'],history)
            active={r['id'] for r in eligible}
            ctx.audit(c,user,'list_medical_terms','medical_term')
            return {'terms':[dict(output(r,states.get(r['id'])),active_for_search=r['id'] in active, bound_source_review_required=r['id']==affected and states.get(r['id'])!='legacy_unpinned') for r in rows],'list_limit':200,'history_integrity_status':history[1],'integrity_status':integrity,'first_blocking_mapping_id':affected,'notice':NOTICE}
    @router.get('/coverage')
    def coverage(request: Request,user=Depends(ctx.clinician)):
        from dev_account import exact_session_transaction
        with exact_session_transaction(ctx.engine, request, user) as c:
            rows,integrity,affected=verified_active_rows(c,user['tenant']);groups={}
            for row in rows[:2000]:groups.setdefault(row['specialty'],[]).append(row)
            ctx.audit(c,user,'review_terminology_coverage','medical_term')
            return {'facets':[{'specialty':name,'active_terms':len(items),'source_versions':len({r['source_version_sha256'] for r in items}),'clinical_validation':False} for name,items in sorted(groups.items())],'truncated':integrity=='coverage_budget_exceeded','integrity_status':integrity,'first_blocking_mapping_id':affected,'comprehensive_specialty_coverage':False,'notice':NOTICE}
    @router.post('')
    def create(body:TermIn,request: Request,user=Depends(ctx.clinician)):
        values=body.model_dump();digest=term_digest(values)
        from dev_account import exact_session_transaction
        with exact_session_transaction(ctx.engine, request, user) as c:
            source_text,_=checked_source(c,user['tenant'],body.source_id,body.source_version_sha256)
            if not canonical_in_source(body.canonical,source_text):raise HTTPException(422,'Canonical phrase must occur in the approved source text.')
            existing=c.execute(text('SELECT * FROM dev_medical_terms WHERE tenant=:tenant AND content_sha256=:digest'),{'tenant':user['tenant'],'digest':digest}).mappings().first()
            if existing:
                checked_mapping(existing)
                states, integrity, _ = review_history(c,user['tenant'])
                if integrity != "verified":
                    raise HTTPException(409,"Stored terminology review integrity requires review.")
                return dict(output(existing,states.get(existing["id"])),deduplicated=True)
            if c.execute(text("SELECT count(*) FROM dev_medical_terms WHERE tenant=:t"),{"t":user["tenant"]}).scalar() >= MAX_TERM_HISTORY:
                raise HTTPException(409,"Terminology history budget exceeded.")
            values.update(tenant=user['tenant'],aliases=json.dumps(body.aliases),digest=digest,uid=user['id'],at=_now())
            identifier=c.execute(text("INSERT INTO dev_medical_terms(tenant,source_id,source_version_sha256,canonical,aliases,specialty,kind,content_sha256,status,created_by,created_at) VALUES (:tenant,:source_id,:source_version_sha256,:canonical,:aliases,:specialty,:kind,:digest,'pending',:uid,:at)"),values).lastrowid
            ctx.audit(c,user,'create_medical_term','medical_term',identifier)
            return dict(output(get_term(c,identifier,user),"pending"),deduplicated=False)
    def transition(identifier,body,request,user,target):
        from dev_account import exact_session_transaction
        with exact_session_transaction(ctx.engine, request, user) as c:
            row=get_term(c,identifier,user)
            if not body.content_reviewed or row['content_sha256']!=body.content_sha256 or row['source_version_sha256']!=body.source_version_sha256:raise HTTPException(409,'Explicit review of this exact term and source version required.')
            if target=='reviewed':
                states, integrity, _ = review_history(c,user['tenant'])
                if integrity != "verified":
                    raise HTTPException(409,"Stored terminology review integrity requires review.")
                if states.get(identifier) not in {"pending","legacy_unpinned"}:
                    raise HTTPException(409,'Only pending or legacy unpinned terms on current approved sources can be reviewed;create a new immutable mapping for corrections.')
                checked_mapping(row)
                source_text,_=checked_source(c,user['tenant'],row['source_id'],body.source_version_sha256)
                if not canonical_in_source(row['canonical'],source_text):raise HTTPException(409,'Stored terminology source phrase requires review.')
            elif row['status']=='revoked':
                # Exact idempotent safe withdrawal remains available even
                # when unrelated tenant history or the inventory budget fails.
                withdrawals = c.execute(text("SELECT actor_id,resource_type FROM dev_audit WHERE tenant=:t "
                                             "AND event='revoke_medical_term' AND resource_id=:i LIMIT 2"),
                                        {"t":user["tenant"],"i":identifier}).mappings().all()
                if not valid_withdrawal(withdrawals):
                    raise HTTPException(409,"Stored terminology withdrawal integrity requires review.")
                return output(row,"withdrawn")
            if target == "reviewed":
                c.execute(text("UPDATE dev_medical_terms SET status='reviewed',reviewed_by=:uid,reviewed_at=:at WHERE id=:id"),
                          {'uid':user['id'],'at':_now(),'id':identifier})
                updated = get_term(c,identifier,user)
                ctx.audit(c,user,'review_medical_term',review_resource(updated),identifier)
                return output(updated,"exact_review_audit")
            # Preserve original review identity and payload even on a
            # damaged mapping that must be safely withdrawn.
            c.execute(text("UPDATE dev_medical_terms SET status='revoked' WHERE id=:id"),{'id':identifier})
            ctx.audit(c,user,'revoke_medical_term','medical_term',identifier)
            return output(get_term(c,identifier,user),"withdrawn")
    @router.post('/{identifier}/review')
    def review(identifier:int,body:ReviewIn,request: Request,user=Depends(ctx.clinician)):return transition(identifier,body,request,user,'reviewed')
    @router.post('/{identifier}/revoke')
    def revoke(identifier:int,body:ReviewIn,request: Request,user=Depends(ctx.clinician)):return transition(identifier,body,request,user,'revoked')
    app.include_router(router)
