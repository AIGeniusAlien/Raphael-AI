"""Bounded CDC public-text corpus and real hosted-embedding Qdrant retrieval.

Explicit CLI ingestion only; no background ingestion or runtime fixture provider.
Original versions are retained. Never mixes model spaces in an existing collection.
"""
import argparse
import hashlib
import html
from html.parser import HTMLParser
import json
import math
import os
import re
import uuid
from datetime import date,datetime,timezone
from urllib.parse import urlsplit
from collections import Counter

import httpx
import curated_manifest as manifest
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from qdrant_config import connection_options
from rag.hosted_embeddings import encode,MODEL,DIMENSIONS

CORPUS='cdc-antibiotic-demo-v1'
POLICY='https://www.cdc.gov/other/agencymaterials.html'
CATALOG={
 'https://www.cdc.gov/antibiotic-use/about/index.html':('general','primary_care','General patient education;individual recommendations may still be age-specific.'),
 'https://www.cdc.gov/antibiotic-use/hcp/clinical-care/adult-outpatient.html':('adult','primary_care','Source explicitly addresses adult outpatient care.'),
 'https://www.cdc.gov/antibiotic-use/hcp/clinical-care/pediatric-outpatient.html':('pediatric','pediatrics','Source explicitly addresses pediatric outpatient care.'),
 'https://www.cdc.gov/stroke/signs-symptoms/index.html':('adult','neurology_emergency','Reviewed source describes stroke signs in men and women;no pediatric applicability review is claimed.'),
 'https://www.cdc.gov/diabetes/signs-symptoms/index.html':('general','endocrinology','Source explicitly discusses diabetes across ages and pregnancy;subsection applicability requires clinician review.'),
 'https://www.cdc.gov/asthma/about/index.html':('general','pulmonology','Source explicitly discusses asthma in children and adults;subsection applicability requires clinician review.'),
 'https://www.cdc.gov/heart-disease/about/heart-attack.html':('adult','cardiology_emergency','Source describes heart attack signs in men and women;no pediatric applicability review is claimed.'),
 'https://www.cdc.gov/sepsis/about/index.html':('general','infectious_disease_emergency','CDC education explicitly discusses adults and children;not a patient-specific sepsis protocol.'),
 'https://www.cdc.gov/flu/signs-symptoms/index.html':('general','infectious_disease','Source explicitly separates child and adult warning signs;subsection applicability must be preserved.'),
}
URLS=tuple(CATALOG)
POPULATIONS={'adult','pediatric','general','unknown'}
POPULATION_TAG_VERSION='cdc-reviewed-scope-v1'
MAX_INVENTORY_POINTS=10000
RETRIEVAL_METHOD='qdrant_semantic_bm25_rrf'
PUBLIC_PAYLOAD_FIELDS=('chunk_id','title','url','text','source_date','source_type','evidence_quality','license','license_url','attribution_notice','content_sha256')
RETRIEVAL_ANNOTATIONS={'patient_population','population_applicability','score','score_kind','retrieval_method','retrieval_ranks','retrieval_candidate_limit','freshness_status','citation_path'}
ACTIVE_PAYLOAD_FIELDS=set(PUBLIC_PAYLOAD_FIELDS)|{'population','specialty','population_scope_note','population_tag_version','source_html_sha256','retrieved_at','license_policy_sha256','org','jurisdiction','evidence_strength','tier','doc_id','source_version','ordinal','corpus','is_current','ingestion_state','embedding_model','embedding_dimensions'}


def source_population(url):
    """Reviewed fixed-catalog classification,never arbitrary URL substring inference."""
    return CATALOG.get(url,('unknown',None,None))[0]


def source_scope(url):
    if url not in CATALOG:raise ValueError('Source is outside the reviewed catalog.')
    population,specialty,note=CATALOG[url]
    return {'population':population,'specialty':specialty,'population_scope_note':note,'population_tag_version':POPULATION_TAG_VERSION}

NOTICE='Source: CDC. Original material is available free on the linked CDC website. Raphael is not endorsed by CDC, HHS or the U.S. Government. Text excerpts retain original wording; consult the current source.'


def now():return datetime.now(timezone.utc).isoformat()
def digest(text):return hashlib.sha256(text.encode()).hexdigest()
def collection():return os.getenv('QDRANT_COLLECTION','raphael_evidence_v1')
def client():
    url=os.environ['QDRANT_URL'];parsed=urlsplit(url)
    if parsed.scheme!='https' or parsed.username or parsed.password or parsed.query or parsed.fragment:raise ValueError('HTTPS Qdrant destination required.')
    return QdrantClient(url=url,api_key=os.environ['QDRANT_API_KEY'],timeout=25,**connection_options(url))


class BodyText(HTMLParser):
    def __init__(self):super().__init__(convert_charrefs=True);self.depth=0;self.skip=0;self.parts=[]
    def handle_starttag(self,tag,attrs):
        if tag=='div':
            if self.depth:self.depth+=1
            elif 'cdc-dfe-body' in dict(attrs).get('class','').split():self.depth=1
        if self.depth:
            if tag in ('script','style'):self.skip+=1
            if tag in ('p','li','tr','h2','h3','h4','td','th'):self.parts.append(' ')
    def handle_endtag(self,tag):
        if tag in ('script','style') and self.skip:self.skip-=1
        if tag=='div' and self.depth:self.depth-=1
        if self.depth and tag in ('p','li','tr','h2','h3','h4','td','th'):self.parts.append(' ')
    def handle_data(self,text):
        if self.depth and not self.skip:self.parts.append(text)


def parse_source(url,markup,policy_hash):
    parser=BodyText();parser.feed(markup);body=' '.join(''.join(parser.parts).split())
    title=re.search(r'<h1[^>]*>(.*?)</h1>',markup,re.S|re.I)
    dated=re.search(r'<time[^>]*datetime="(\d{4}-\d{2}-\d{2})',markup,re.I)
    if not title or not dated or len(body)<100 or any(x in body.lower() for x in ('copyright ©','all rights reserved')):
        raise ValueError('Source body/date/title or reuse review is incomplete.')
    published=dated.group(1)
    if date.fromisoformat(published)>datetime.now(timezone.utc).date():raise ValueError('Future source date.')
    return {**source_scope(url),'url':url,'title':html.unescape(re.sub('<[^>]+>','',title.group(1))).strip(),'source_date':published,
            'text':body,'content_sha256':digest(body),'source_html_sha256':digest(markup),'retrieved_at':now(),
            'license':'CDC public-domain government text;exceptions reviewed;no images/logos/third-party works',
            'license_url':POLICY,'license_policy_sha256':policy_hash,'attribution_notice':NOTICE,
            'org':'CDC','jurisdiction':'United States','source_type':'official_clinical_guidance_summary' if '/hcp/' in url else 'official_patient_education',
            'evidence_quality':'Official CDC guidance/education;not independently GRADE-rated or a systematic review','evidence_strength':None,'tier':'B' if '/hcp/' in url else 'D'}


def fetch_sources():
    with httpx.Client(timeout=25,follow_redirects=False,headers={'User-Agent':'Raphael-development-evidence/1.0'}) as web:
        def fetch(url):
            with web.stream('GET',url) as response:
                response.raise_for_status()
                if response.status_code!=200 or 'text/html' not in response.headers.get('content-type',''):raise ValueError('Expected direct CDC HTML response.')
                data=bytearray()
                for chunk in response.iter_bytes():
                    data.extend(chunk)
                    if len(data)>2_000_000:raise ValueError('Evidence page exceeds limit.')
                return data.decode('utf-8')
        policy=fetch(POLICY)
        if 'public domain' not in policy.lower() or 'endorsement' not in policy.lower():raise ValueError('CDC reuse policy must be reviewed.')
        return [parse_source(url,fetch(url),digest(policy)) for url in URLS]


def chunks(body,size=1100,overlap=150):
    start=0
    while start<len(body):
        end=min(start+size,len(body));yield body[start:end]
        if end==len(body):break
        start=end-overlap


def inventory(c):
    total=c.count(collection(),exact=True).count
    if not 0<=total<=MAX_INVENTORY_POINTS:raise ValueError('Collection exceeds bounded development inventory;manual review required.')
    points=[];offset=None;seen_offsets=set();seen_ids=set()
    while True:
        batch,offset=c.scroll(collection_name=collection(),limit=100,offset=offset,with_payload=True,with_vectors=False)
        for point in batch:
            identifier=str(point.id)
            if identifier in seen_ids or len(points)>=total:raise ValueError('Collection inventory changed or repeated a point.')
            seen_ids.add(identifier);points.append(point)
        if offset is None:break
        if not batch or str(offset) in seen_offsets:raise ValueError('Collection inventory pagination is inconsistent.')
        seen_offsets.add(str(offset))
    if len(points)!=total or c.count(collection(),exact=True).count!=total:
        raise ValueError('Collection inventory changed during review.')
    for point in points:
        p=point.payload or {}
        if p.get('embedding_model')!=MODEL or p.get('embedding_dimensions')!=DIMENSIONS:
            raise ValueError('Existing collection contains another or untagged embedding space;preserve it and select a separate collection.')
    return points


def _read_collection(c):
    """Read-only schema and bounded payload inventory; no embedding request."""
    vectors=c.get_collection(collection()).config.params.vectors
    if not hasattr(vectors,'size') or vectors.size!=DIMENSIONS or str(vectors.distance).lower()!='cosine':
        raise ValueError('Existing collection schema is incompatible;no recreation performed.')
    return inventory(c)


def _hex_digest(value):
    return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None


def eligible_payloads(points):
    """Verify complete active document versions from the published payload inventory.

    Reconstruct the overlapping chunks and compare the stored whole-document
    digest, version, deterministic chunk/point identities and fixed catalog
    scope. This is integrity against indexed provenance, not independent
    source authentication or current clinical validity.
    """
    groups={};withdrawn=set();active={}
    for point in points:
        p=point.payload or {}
        if p.get('corpus')!=CORPUS:
            if p.get('url') in CATALOG:raise ValueError('Catalog source has ambiguous corpus identity.')
            continue
        url=p.get('url')
        if url not in CATALOG or p.get('doc_id')!=digest(url):
            raise ValueError('Catalog source identity requires review.')
        if p.get('withdrawal') or p.get('retracted') or p.get('ingestion_state')=='withdrawn':withdrawn.add(url)
        state=p.get('ingestion_state')
        if type(p.get('is_current')) is not bool or state not in ('staged','archived','published','withdrawn') or p['is_current']!=(state=='published'):
            raise ValueError('Catalog publication state is inconsistent.')
        if p['is_current']:groups.setdefault(url,[]).append(point)
    for url,records in groups.items():
        if url in withdrawn:raise ValueError('Withdrawn catalog source cannot be current.')
        if any(type(point.payload.get('ordinal')) is not int for point in records):
            raise ValueError('Catalog chunk ordinal is invalid.')
        records.sort(key=lambda point:point.payload['ordinal'])
        baseline=records[0].payload
        scope=source_scope(url)
        if any(baseline.get(key)!=value for key,value in scope.items()):
            raise ValueError('Catalog source scope requires review.')
        expected_metadata={'corpus':CORPUS,'org':'CDC','jurisdiction':'United States',
                           'source_type':'official_clinical_guidance_summary' if '/hcp/' in url else 'official_patient_education',
                           'tier':'B' if '/hcp/' in url else 'D','license_url':POLICY,'attribution_notice':NOTICE,
                           'license':'CDC public-domain government text;exceptions reviewed;no images/logos/third-party works',
                           'evidence_quality':'Official CDC guidance/education;not independently GRADE-rated or a systematic review',
                           'evidence_strength':None,'embedding_model':MODEL,'embedding_dimensions':DIMENSIONS}
        if any(key not in baseline or baseline[key]!=value for key,value in expected_metadata.items()):
            raise ValueError('Catalog rights, source or embedding metadata requires review.')
        if not isinstance(baseline.get('title'),str) or not baseline['title'].strip() or len(baseline['title'])>2000:
            raise ValueError('Catalog source title requires review.')
        published=baseline.get('source_date')
        if not isinstance(published,str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}',published) or date.fromisoformat(published)>datetime.now(timezone.utc).date():
            raise ValueError('Catalog source date requires review.')
        if not _hex_digest(baseline.get('content_sha256')) or not _hex_digest(baseline.get('license_policy_sha256')):
            raise ValueError('Catalog source or rights digest requires review.')
        version=digest(baseline['content_sha256']+'|'+published)
        if baseline.get('source_version')!=version:raise ValueError('Catalog source version requires review.')
        shared={key:value for key,value in baseline.items() if key not in ('text','chunk_id','ordinal','retrieved_at','source_html_sha256')}
        bodies=[]
        for ordinal,point in enumerate(records):
            p=point.payload
            if set(p)!=ACTIVE_PAYLOAD_FIELDS or p['ordinal']!=ordinal or {key:value for key,value in p.items() if key not in ('text','chunk_id','ordinal','retrieved_at','source_html_sha256')}!=shared:
                raise ValueError('Catalog version or ordinal lineage is inconsistent.')
            body=p.get('text')
            if not isinstance(body,str) or not 1<=len(body)<=1100 or not _hex_digest(p.get('source_html_sha256')):
                raise ValueError('Catalog excerpt or acquisition digest requires review.')
            if not isinstance(p.get('retrieved_at'),str) or len(p['retrieved_at'])>80:raise ValueError('Catalog acquisition timestamp requires review.')
            acquired=datetime.fromisoformat(p['retrieved_at'])
            if acquired.tzinfo is None or acquired>datetime.now(timezone.utc):raise ValueError('Catalog acquisition timestamp requires review.')
            identifier=digest(p['doc_id']+'|'+version+'|'+str(ordinal)+'|'+body)
            if p.get('chunk_id')!=identifier or str(point.id)!=str(uuid.uuid5(uuid.NAMESPACE_URL,identifier)) or identifier in active:
                raise ValueError('Catalog chunk identity requires review.')
            active[identifier]=p;bodies.append(body)
        reconstructed=bodies[0]+''.join(body[150:] for body in bodies[1:])
        if len(reconstructed)<100 or digest(reconstructed)!=baseline['content_sha256'] or list(chunks(reconstructed))!=bodies:
            raise ValueError('Catalog document is incomplete or its excerpt digest differs.')
    return active


def _manifest_snapshot(active):
    return manifest.snapshot(active,collection=collection(),corpus=CORPUS,
                             embedding_model=MODEL,dimensions=DIMENSIONS)


def _approved_payloads(c,receipt):
    active=eligible_payloads(_read_collection(c))
    manifest.require_snapshot(_manifest_snapshot(active),receipt)
    return active


def manifest_candidate():
    """Read-only proposal from an exact current inventory and configured predecessor."""
    previous=manifest.configured_receipt(required=False)
    c=client()
    try:return manifest.proposal(_manifest_snapshot(eligible_payloads(_read_collection(c))),previous)
    finally:c.close()


def approve_manifest(candidate, expected_sha256, *, reviewer, attested, output):
    """Explicit separate approval of an unchanged proposal; never modifies Qdrant."""
    manifest.validate_approval_request(candidate,expected_sha256,reviewer=reviewer,attested=attested)
    previous=manifest.configured_receipt(required=False)
    c=client()
    try:actual=_manifest_snapshot(eligible_payloads(_read_collection(c)))
    finally:c.close()
    receipt=manifest.approve(candidate,expected_sha256,actual,previous,reviewer=reviewer,attested=attested)
    manifest.write_new(output,receipt)
    return manifest.digest(receipt)


def verify_current_evidence(items, *, patient=False):
    """Revalidate exact selected/historical public evidence without embeddings or writes."""
    if not isinstance(items,list) or len(items)>252:raise ValueError('Curated context exceeds review bounds.')
    if not items:return
    receipt=manifest.configured_receipt()
    c=client()
    try:
        active=_approved_payloads(c,receipt)
        for item in items:
            if not isinstance(item,dict) or item.get('retrieval_method')!=RETRIEVAL_METHOD or 'source_id' in item or str(item.get('doc_id','')).startswith('local-source:'):
                raise ValueError('Curated evidence identity requires review.')
            payload=active.get(item.get('chunk_id'))
            if payload is None:raise ValueError('Curated excerpt is no longer current.')
            keys=set(PUBLIC_PAYLOAD_FIELDS) if patient else set(payload)
            allowed=keys|({'score','score_kind','retrieval_method','freshness_status'} if patient else RETRIEVAL_ANNOTATIONS)
            if set(item)-allowed or any(key not in item or item[key]!=payload[key] for key in keys):
                raise ValueError('Curated excerpt or provenance changed.')
    finally:c.close()


def ensure_compatible(c,probe,allow_create=False):
    if probe.shape!=(1,DIMENSIONS) or not np.isfinite(probe).all() or np.linalg.norm(probe)==0:raise ValueError('Actual dimension probe failed.')
    names={item.name for item in c.get_collections().collections}
    if collection() not in names:
        if not allow_create:raise ValueError('Evidence collection is absent.')
        c.create_collection(collection_name=collection(),vectors_config=qm.VectorParams(size=DIMENSIONS,distance=qm.Distance.COSINE))
    vectors=c.get_collection(collection()).config.params.vectors
    if not hasattr(vectors,'size') or vectors.size!=DIMENSIONS or str(vectors.distance).lower()!='cosine':raise ValueError('Existing collection schema is incompatible;no recreation performed.')
    points=inventory(c)
    if allow_create:
        # Managed Qdrant can require indexes for all filtered payload fields.
        indexed=c.get_collection(collection()).payload_schema
        for field in ('corpus','doc_id','source_version','embedding_model','chunk_id','population'):
            if field not in indexed:c.create_payload_index(collection_name=collection(),field_name=field,field_schema=qm.PayloadSchemaType.KEYWORD,wait=True)
        if 'is_current' not in indexed:c.create_payload_index(collection_name=collection(),field_name='is_current',field_schema=qm.PayloadSchemaType.BOOL,wait=True)
    return points


def migrate_population_metadata():
    """Explicit append-only metadata migration;no vectors,IDs,text or counts changed.

    Validate all selected points before the first write. Conflicting tags or
    unreviewed corpus URLs require manual review;never overwrite such tags.
    """
    c=client()
    try:
        names={item.name for item in c.get_collections().collections}
        if collection() not in names:raise ValueError('Evidence collection is absent;no population migration performed.')
        points=inventory(c);updates=[];matched=0
        for point in points:
            payload=point.payload or {}
            if payload.get('corpus')!=CORPUS:continue
            matched+=1;expected=source_scope(payload.get('url'))
            if payload.get('doc_id')!=digest(payload['url']):raise ValueError('Source identity requires manual review.')
            for key,value in expected.items():
                if key in payload and payload[key]!=value:raise ValueError('Conflicting source scope metadata;no overwrite allowed.')
            missing={key:value for key,value in expected.items() if key not in payload}
            if missing:updates.append((point.id,missing))
        if matched:
            indexed=c.get_collection(collection()).payload_schema
            if 'population' not in indexed:c.create_payload_index(collection_name=collection(),field_name='population',field_schema=qm.PayloadSchemaType.KEYWORD,wait=True)
        grouped={}
        for identifier,missing in updates:grouped.setdefault(json.dumps(missing,sort_keys=True),[]).append(identifier)
        for encoded,identifiers in grouped.items():
            for start in range(0,len(identifiers),100):c.set_payload(collection_name=collection(),payload=json.loads(encoded),points=identifiers[start:start+100],wait=True)
        after=c.count(collection(),exact=True).count
        if after!=len(points):raise ValueError('Collection count changed during metadata migration;manual review required.')
        return {'collection':collection(),'points_before':len(points),'points_after':after,'corpus_points_reviewed':matched,'points_metadata_updated':len(updates),'vectors_reembedded':0,'payload_tag_version':POPULATION_TAG_VERSION}
    finally:c.close()


def ingest(sources):
    probe=encode(['Raphael nonclinical dimension compatibility probe'])
    c=client()
    try:
        before=ensure_compatible(c,probe,allow_create=True)
        if any(point.payload.get('corpus')==CORPUS and any(key not in point.payload for key in source_scope(point.payload.get('url'))) for point in before):raise ValueError('Run explicit population metadata migration before reingesting the existing corpus.')
        known={str(point.id):point.payload for point in before};written=0;skipped=0
        for source in sources:
            doc_id=digest(source['url']);version=digest(source['content_sha256']+'|'+source['source_date'])
            existing=[payload for payload in known.values() if payload.get('corpus')==CORPUS and payload.get('doc_id')==doc_id]
            if any(payload.get('withdrawal') for payload in existing):raise ValueError('Withdrawn source requires explicit rights/safety review before readmission.')
            if existing and source['source_date']<max(payload['source_date'] for payload in existing):raise ValueError('Refusing to reactivate an older source date.')
            records=[];expected=[]
            for ordinal,body in enumerate(chunks(source['text'])):
                chunk_id=digest(doc_id+'|'+version+'|'+str(ordinal)+'|'+body);point_id=str(uuid.uuid5(uuid.NAMESPACE_URL,chunk_id))
                payload={**source,'text':body,'doc_id':doc_id,'source_version':version,'chunk_id':chunk_id,'ordinal':ordinal,'corpus':CORPUS,'is_current':False,'ingestion_state':'staged','embedding_model':MODEL,'embedding_dimensions':DIMENSIONS}
                expected.append(point_id)
                if point_id in known:
                    if known[point_id]!=payload:
                        # Retrieval time can differ on an otherwise identical verified version.
                        if any(known[point_id].get(k)!=v for k,v in payload.items() if k not in ('retrieved_at','source_html_sha256','is_current','ingestion_state')):raise ValueError('Existing point payload differs;manual version review required.')
                    skipped+=1;continue
                records.append((point_id,payload))
            for start in range(0,len(records),32):
                batch=records[start:start+32];vectors=encode([p['text'] for _,p in batch])
                c.upsert(collection_name=collection(),points=[qm.PointStruct(id=identifier,vector=vector.tolist(),payload=payload) for (identifier,payload),vector in zip(batch,vectors)],wait=True);written+=len(batch)
            # Publish only after every chunk is durably present. A failed batch
            # leaves the prior version searchable and the new version staged.
            complete=c.retrieve(collection_name=collection(),ids=expected,with_payload=True,with_vectors=False)
            if {str(point.id) for point in complete}!=set(expected):raise ValueError('Incomplete staged document; prior version remains active.')
            if not all((point.payload or {}).get('is_current') for point in complete):
                doc_filter=qm.Filter(must=[qm.FieldCondition(key='corpus',match=qm.MatchValue(value=CORPUS)),qm.FieldCondition(key='doc_id',match=qm.MatchValue(value=doc_id))])
                # Fail closed during cutover: temporarily missing evidence is
                # preferable to exposing a partially uploaded new document.
                c.set_payload(collection_name=collection(),payload={'is_current':False,'ingestion_state':'archived'},points=doc_filter,wait=True)
                c.set_payload(collection_name=collection(),payload={'is_current':True,'ingestion_state':'published'},points=expected,wait=True)
        after=inventory(c);active=[p.payload for p in after if p.payload.get('corpus')==CORPUS and p.payload.get('is_current')]
        return {'collection':collection(),'actual_dimensions':probe.shape[1],'embedding_model':MODEL,'vectors_before':len(before),'vectors_after':len(after),'active_vectors':len(active),'active_documents':len({p['doc_id'] for p in active}),'vectors_written':written,'vectors_deduplicated':skipped}
    finally:c.close()


def withdraw_source(url,reason):
    """Explicit operator withdrawal, preserving all vectors and historical provenance."""
    if url not in CATALOG or not isinstance(reason,str) or not 8<=len(reason)<=1000:raise ValueError('Reviewed source and bounded withdrawal reason required.')
    c=client()
    try:
        points=ensure_compatible(c,encode(['Raphael nonclinical withdrawal compatibility probe']))
        selected=[point for point in points if (point.payload or {}).get('corpus')==CORPUS and (point.payload or {}).get('url')==url]
        if not selected:raise ValueError('Source not indexed; no mutation performed.')
        if all((point.payload or {}).get('withdrawal') for point in selected):return {'withdrawn':True,'vectors_preserved':len(selected),'writes':0}
        c.set_payload(collection_name=collection(),payload={'is_current':False,'ingestion_state':'withdrawn','withdrawal':{'reason':reason,'at':now(),'origin':'explicit_operator_review_not_automated_retraction_detection'}},points=[point.id for point in selected],wait=True)
        return {'withdrawn':True,'vectors_preserved':len(selected),'writes':1}
    finally:c.close()


def refresh_status(sources):
    """Read-only refresh plan; changed content is not automatically labeled retracted."""
    c=client()
    try:
        points=ensure_compatible(c,encode(['Raphael nonclinical refresh compatibility probe']))
        report=[]
        for source in sources:
            records=[point.payload for point in points if (point.payload or {}).get('corpus')==CORPUS and (point.payload or {}).get('url')==source['url']]
            current=[record for record in records if record.get('is_current')]
            withdrawn=any(record.get('withdrawal') for record in records)
            same=any(record.get('content_sha256')==source['content_sha256'] and record.get('source_date')==source['source_date'] for record in current)
            report.append({'url':source['url'],'source_date':source['source_date'],'content_sha256':source['content_sha256'],'status':'withdrawn_requires_review' if withdrawn else 'unchanged' if same else 'update_available' if records else 'not_indexed'})
        return {'read_only':True,'sources':report,'retraction_detection':'Not established; publication changes and explicit operator withdrawals only.'}
    finally:c.close()


def current_filter(population='unknown'):
    if population not in POPULATIONS:raise ValueError('Invalid patient population.')
    result=qm.Filter(must=[qm.FieldCondition(key='corpus',match=qm.MatchValue(value=CORPUS)),qm.FieldCondition(key='is_current',match=qm.MatchValue(value=True)),qm.FieldCondition(key='embedding_model',match=qm.MatchValue(value=MODEL))])
    if population!='unknown':
        allowed=['general'] if population=='general' else [population,'general']
        result.must.append(qm.FieldCondition(key='population',match=qm.MatchAny(any=allowed)))
    return result


def coverage_status():
    """Read-only indexed coverage,not a claim of clinical-domain competence."""
    receipt=manifest.configured_receipt()
    c=client()
    try:
        if c.count(collection(),exact=True).count>1000:raise ValueError('Coverage inventory exceeds this bounded development view.')
        active=list(_approved_payloads(c,receipt).values())
        sources=[]
        for url,(population,specialty,note) in CATALOG.items():
            rows=[p for p in active if p.get('url')==url]
            sources.append({'url':url,'population':population,'domain':specialty,'scope_note':note,'indexed_documents':len({p['doc_id'] for p in rows}),'indexed_vectors':len(rows),'source_dates':sorted({p.get('source_date','unknown') for p in rows}),'titles':sorted({p.get('title','Untitled') for p in rows})})
        return {'read_only':True,'index_checked':True,'reviewed_manifest_sha256':manifest.digest(receipt),'collection':collection(),'embedding_model':MODEL,'dimensions':DIMENSIONS,'active_documents':len({p['doc_id'] for p in active}),'active_vectors':len(active),'sources':sources,'unrecognized_active_vectors':sum(p.get('url') not in CATALOG for p in active),'supported_use':'Inspect retrieved public-source excerpts for general education or provisional clinician review only. Counts do not establish sufficient evidence for any clinical question.','not_validated':['Individual diagnosis or treatment decisions','Comprehensive prescribing or drug interactions','Comprehensive specialty,pediatric or pregnancy guidance'],'freshness':'Indexed publication dates only;this inventory does not refetch pages or establish automated retraction surveillance.','clinical_validation':False}
    finally:c.close()


def hybrid_rerank(query,hits,top_k):
    """BM25/RRF over a bounded, already population/semantic-filtered pool.

    Scores describe retrieval ordering, never clinical confidence. This does not
    query external providers or rescue candidates below the semantic threshold.
    """
    stop={'the','and','for','with','what','this','that','from','have','does','should','patient','synthetic','explain','please','about','only','could','would','there','their','information','provide','source','evidence','uncertainty','clinical','review','sources','according','cite','exact','label','date','state','general','education','requiring','clinician','individual','treatment','decision','answer','short','paragraph','supplied'}
    terms=set(re.findall(r'\b[a-z]{3,}\b',query.lower()))-stop
    if not terms:return []
    documents=[Counter(re.findall(r'\b[a-z]{3,}\b',(hit.payload or {}).get('text','').lower())) for hit in hits]
    average=sum(sum(doc.values()) for doc in documents)/max(1,len(documents)) or 1
    frequency={term:sum(term in doc for doc in documents) for term in terms}
    candidates=[]
    for rank,(hit,doc) in enumerate(zip(hits,documents),1):
        matched=terms.intersection(doc)
        if not matched:continue
        length=sum(doc.values())
        score=sum(math.log(1+(len(documents)-frequency[term]+.5)/(frequency[term]+.5))*doc[term]*2.2/(doc[term]+1.2*(.25+.75*length/average)) for term in matched)
        candidates.append({'hit':hit,'semantic_rank':rank,'lexical_score':score,'matched_query_terms':sorted(matched)})
    lexical=sorted(candidates,key=lambda item:(-item['lexical_score'],(item['hit'].payload or {})['chunk_id']))
    for rank,item in enumerate(lexical,1):
        item['lexical_rank']=rank
        item['fusion_score']=1/(60+rank)+1/(60+item['semantic_rank'])
    return sorted(candidates,key=lambda item:(-item['fusion_score'],-item['lexical_score'],(item['hit'].payload or {})['chunk_id']))[:top_k]


def search(query,top_k=6,population='unknown'):
    if not isinstance(query,str) or not 1<=len(query)<=1000 or not 1<=top_k<=12:raise ValueError('Bounded evidence query required.')
    if population not in POPULATIONS:raise ValueError('Invalid patient population.')
    receipt=manifest.configured_receipt()
    c=client()
    try:
        eligible=_approved_payloads(c,receipt)
        if not eligible:return []
        vector=encode([query])
        if vector.shape!=(1,DIMENSIONS) or not np.isfinite(vector).all() or np.linalg.norm(vector)==0:raise ValueError('Actual dimension probe failed.')
        hits=c.search(collection_name=collection(),query_vector=vector[0].tolist(),query_filter=current_filter(population),limit=48,score_threshold=.35,with_payload=True)
        if len(hits)>48:raise ValueError('Curated result exceeds candidate bounds.')
        seen=set()
        for hit in hits:
            payload=hit.payload or {};identifier=payload.get('chunk_id')
            if identifier in seen or identifier not in eligible or payload!=eligible[identifier] or str(hit.id)!=str(uuid.uuid5(uuid.NAMESPACE_URL,identifier)) or not math.isfinite(hit.score):
                raise ValueError('Curated search result differs from verified inventory.')
            seen.add(identifier)
        out=[]
        for ranked in hybrid_rerank(query,hits,top_k):
            hit=ranked['hit']
            payload=hit.payload or {}
            actual_population=source_population(payload.get('url',''))
            if population!='unknown' and actual_population not in ({'general'} if population=='general' else {population,'general'}):continue
            if payload.get('population',actual_population)!=actual_population:raise ValueError('Source population tag conflicts with reviewed scope.')
            age=(datetime.now(timezone.utc).date()-date.fromisoformat(payload['source_date'])).days
            out.append({**payload,'population':actual_population,'patient_population':population,'population_applicability':'patient_population_unknown_requires_review' if population=='unknown' and actual_population in ('adult','pediatric') else 'scope_matched_not_clinically_validated','score':float(hit.score),'score_kind':'cosine_similarity_not_clinical_confidence','retrieval_method':'qdrant_semantic_bm25_rrf','retrieval_ranks':{key:ranked[key] for key in ('semantic_rank','lexical_rank','lexical_score','fusion_score','matched_query_terms')},'retrieval_candidate_limit':48,'freshness_status':'older_than_two_years' if age>730 else 'dated_within_two_years','citation_path':'/api/dev/intelligence/evidence/'+payload['chunk_id']})
        return out
    finally:c.close()


def citation(chunk_id):
    if not re.fullmatch('[0-9a-f]{64}',chunk_id):return None
    receipt=manifest.configured_receipt()
    c=client()
    try:
        return _approved_payloads(c,receipt).get(chunk_id)
    finally:c.close()


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--ingest',action='store_true')
    mode.add_argument('--migrate-populations',action='store_true')
    mode.add_argument('--check-refresh',action='store_true')
    mode.add_argument('--withdraw',metavar='REVIEWED_URL')
    mode.add_argument('--prepare-manifest',metavar='NEW_PROPOSAL_FILE')
    mode.add_argument('--approve-manifest',metavar='REVIEWED_PROPOSAL_FILE')
    mode.add_argument('--check-manifest',action='store_true')
    parser.add_argument('--reason')
    parser.add_argument('--proposal-sha256')
    parser.add_argument('--reviewer')
    parser.add_argument('--attest-manifest-review',action='store_true')
    parser.add_argument('--receipt-out')
    args=parser.parse_args()
    try:
        if args.prepare_manifest:
            candidate=manifest_candidate()
            manifest.write_new(args.prepare_manifest,candidate)
            print(json.dumps({'status':'pending_review','proposal_sha256':manifest.digest(candidate),
                              'changes':candidate['changes'],'clinical_validation':False},indent=2))
            return 0
        if args.approve_manifest:
            if not args.receipt_out or not args.proposal_sha256 or not args.reviewer or not args.attest_manifest_review:
                raise ValueError('Explicit proposal digest, reviewer, attestation and new receipt file required.')
            candidate=manifest.read_file(args.approve_manifest)
            pin=approve_manifest(candidate,args.proposal_sha256,reviewer=args.reviewer,
                                 attested=args.attest_manifest_review,output=args.receipt_out)
            print(json.dumps({'status':'review_receipt_created_not_activated','receipt_sha256':pin,
                              'clinical_validation':False},indent=2))
            return 0
        if args.check_manifest:
            report=coverage_status()
            print(json.dumps({'status':'matched','receipt_sha256':report['reviewed_manifest_sha256'],
                              'active_documents':report['active_documents'],'active_vectors':report['active_vectors'],
                              'clinical_validation':False},indent=2))
            return 0
        if args.migrate_populations:
            print(json.dumps(migrate_population_metadata(),indent=2));return 0
        if args.withdraw:
            print(json.dumps(withdraw_source(args.withdraw,args.reason),indent=2));return 0
        sources=fetch_sources()
        if args.check_refresh:
            print(json.dumps(refresh_status(sources),indent=2));return 0
        first=ingest(sources);second=ingest(sources)
        print(json.dumps({'first':first,'repeat':second,'sources':[{k:s[k] for k in ('url','title','source_date','content_sha256','license','license_url','license_policy_sha256','retrieved_at','population','specialty','population_scope_note')} for s in sources]},indent=2))
    except Exception as error:
        print(json.dumps({'status':'failed','error_type':type(error).__name__,'http_status':getattr(error,'status_code',None)}));return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
