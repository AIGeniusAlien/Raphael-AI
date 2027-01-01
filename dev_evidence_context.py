"""Tenant-local reviewed evidence eligibility at conversational boundaries.

This is a software integrity guard, not verification of clinical claims.
Historical records are retained unchanged; only their reuse is gated.
"""
import json
import re

from sqlalchemy import text

LOCAL = 'sqlite_fts5_lexical'
CURATED = 'qdrant_semantic_bm25_rrf'


class EvidenceContextUnavailable(ValueError):
    """No source payload or internal diagnostics in the public exception."""


def load_history(c, identifier, patient=False):
    if patient:
        query = """SELECT id,role,content,evidence FROM dev_patient_ai_messages
                   WHERE thread_id=:id AND status='complete' ORDER BY id DESC LIMIT 10"""
    else:
        query = """SELECT m.id,m.role,m.content,e.evidence FROM dev_ai_messages m
                   LEFT JOIN dev_ai_generation_evidence e ON e.generation_id=m.generation_id
                   WHERE m.thread_id=:id AND m.status='complete' ORDER BY m.id DESC LIMIT 20"""
    return [dict(row) for row in c.execute(text(query), {'id': identifier}).mappings()][::-1]


def provider_history(rows):
    return [{key: row[key] for key in ('role', 'content')} for row in rows]


def verify_local_evidence(c, tenant, items, patient=False):
    from dev_knowledge import (_check_approved_lineage, _check_retrieval_index,
                               _check_source_lineage, _source)
    if not items:
        return
    _check_retrieval_index(c, tenant)
    checked = {}
    for item in items:
        chunk = c.execute(text(
            "SELECT ch.* FROM dev_evidence_chunks ch JOIN dev_evidence_sources s "
            "ON s.id=ch.source_id WHERE ch.chunk_id=:id AND s.tenant=:t AND s.status='approved'"),
            {'id': item['chunk_id'], 't': tenant}).mappings().first()
        if not chunk:
            raise EvidenceContextUnavailable()
        if chunk['source_id'] not in checked:
            source = _source(c, chunk['source_id'], tenant)
            identifiers, provenance, _ = _check_source_lineage(c, source)
            _check_approved_lineage(c, tenant, source, provenance)
            checked[chunk['source_id']] = source, identifiers
        source, identifiers = checked[chunk['source_id']]
        expected = {key: source[key] for key in ('title', 'url', 'source_date', 'source_type', 'content_sha256')}
        expected.update(text=chunk['body'], retrieval_method=LOCAL)
        if not patient:
            expected.update({key: source[key] for key in ('tier','org','jurisdiction','evidence_strength','version_sha256','reviewed_at')})
            expected.update(source_id=source['id'], source_version=source['version'],
                            reviewed_by=source['reviewed_by_username'], doc_id=f"local-source:{source['id']}",
                            section=f"Supplied excerpt chunk {chunk['ordinal']+1}",
                            review_status='clinician_reviewed_not_independently_verified',
                            citation_path=f"/api/dev/knowledge/citations/{chunk['chunk_id']}")
        # Freshness and lexical scores are retrieval-time annotations, not review status.
        if chunk['chunk_id'] not in identifiers or any(key not in item or item[key] != value for key,value in expected.items()):
            raise EvidenceContextUnavailable()


def verify_curated_context(current, history, *, patient=False, backend=None):
    """Fresh read-only remote eligibility check before entering a SQLite transaction.

    Never hold a local database lock during remote evidence I/O. The subsequent
    local transaction still independently checks consent, membership and backend.
    """
    if backend!='qdrant':return
    try:
        items=list(current)
        for row in history:
            if row['role']=='assistant':
                historical=json.loads(row['evidence'])
                if not isinstance(historical,list) or not historical:raise EvidenceContextUnavailable()
                items.extend(historical)
        if items:
            from curated_evidence import verify_current_evidence
            verify_current_evidence(items,patient=patient)
    except Exception:
        raise EvidenceContextUnavailable() from None


def _curated_markers(c, items):
    if any(item.get('retrieval_method')!=CURATED or 'source_id' in item or
           str(item.get('doc_id','')).startswith('local-source:') or
           c.execute(text("SELECT 1 FROM dev_evidence_chunks WHERE chunk_id=:id"),
                     {'id':item['chunk_id']}).scalar() for item in items):
        raise EvidenceContextUnavailable()


def verify_context(c, tenant, current, history, *, patient=False, backend=None):
    """Call in an explicit SQLite read transaction immediately before a boundary.

    Current local evidence must match its approved source. Past assistant turns
    must have identifiable evidence snapshots; curated evidence also requires
    a separate fresh remote check outside this transaction. Reject backend switches rather than treating
    stale local history as curated evidence. No stored message is edited.
    """
    try:
        local = []
        if current:
            if backend == 'sqlite':
                local.extend(current)
            elif backend == 'qdrant':
                _curated_markers(c,current)
            else:
                raise EvidenceContextUnavailable()
        for row in history:
            if row['role'] != 'assistant':
                continue
            items = json.loads(row['evidence'])
            if not isinstance(items,list) or not items:
                raise EvidenceContextUnavailable()
            ids = {item['chunk_id'] for item in items}
            citations = re.findall(r'\[([^\[\]]+)\]', row['content'])
            if not citations or any(identifier not in ids for identifier in citations):
                raise EvidenceContextUnavailable()
            methods = {item['retrieval_method'] for item in items}
            if methods == {LOCAL} and backend != 'qdrant':
                local.extend(items)
            elif methods == {CURATED} and backend != 'sqlite':
                # A local source marker is not made curated by changing a method label.
                _curated_markers(c,items)
            else:
                raise EvidenceContextUnavailable()
        verify_local_evidence(c, tenant, local, patient)
    except Exception:
        raise EvidenceContextUnavailable() from None
