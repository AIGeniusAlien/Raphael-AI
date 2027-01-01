"""Independent pinned review receipts for curated index inventory.

Files are operator-controlled, not Qdrant payloads. A digest pin authenticates
the configured receipt bytes against the operator's expected canonical content;
it is not a digital signature, proof of source rights or clinical validation.
"""
import hashlib
import json
import os
import re
import stat
from datetime import datetime, timezone

PATH_ENV = 'RAPHAEL_CURATED_MANIFEST_PATH'
PIN_ENV = 'RAPHAEL_CURATED_MANIFEST_SHA256'
FORMAT = 'raphael-curated-manifest-v1'
PROPOSAL = 'raphael-curated-proposal-v1'
ATTESTATION = 'operator_reviewed_exact_index_inventory_and_source_rights_not_clinical_validation'
MAX_BYTES = 8_000_000
MAX_SOURCES = 64
MAX_CHUNKS = 10_000
SOURCE_FIELDS = ('url','doc_id','title','source_date','source_version','content_sha256',
                 'license','license_url','license_policy_sha256','population','specialty',
                 'population_scope_note','population_tag_version','source_type','org',
                 'jurisdiction','tier','evidence_quality','attribution_notice')


def canonical(value):
    try:
        raw = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                         separators=(',', ':')).encode('ascii')
    except (TypeError, ValueError, RecursionError):
        raise ValueError('Manifest data is not canonical JSON.') from None
    if len(raw) > MAX_BYTES:
        raise ValueError('Manifest exceeds its bounded byte budget.')
    return raw


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _hex(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _label(value, limit=4000):
    return isinstance(value,str) and 0<len(value)<=limit and bool(value.strip()) and all(ord(c)>=32 for c in value)


def snapshot(active, *, collection, corpus, embedding_model, dimensions):
    """Only call with fully lineage-checked current payloads."""
    if not isinstance(active,dict) or len(active)>MAX_CHUNKS:
        raise ValueError('Manifest inventory exceeds its chunk budget.')
    groups = {}
    for identifier,payload in active.items():
        source={key:payload[key] for key in SOURCE_FIELDS}
        source['chunks']=[]
        group=groups.setdefault(source['url'],source)
        if any(group[key]!=source[key] for key in SOURCE_FIELDS) or identifier!=payload['chunk_id']:
            raise ValueError('Manifest source grouping is inconsistent.')
        group['chunks'].append({'ordinal':payload['ordinal'],'chunk_id':identifier,
                                'payload_sha256':digest(payload),
                                'source_html_sha256':payload['source_html_sha256'],
                                'retrieved_at':payload['retrieved_at']})
    sources=[groups[url] for url in sorted(groups)]
    for source in sources:source['chunks'].sort(key=lambda item:item['ordinal'])
    result={'collection':collection,'corpus':corpus,'embedding_model':embedding_model,
            'embedding_dimensions':dimensions,'sources':sources}
    validate_snapshot(result)
    return result


def validate_snapshot(value):
    if not isinstance(value,dict) or set(value)!={'collection','corpus','embedding_model','embedding_dimensions','sources'}:
        raise ValueError('Manifest snapshot schema is invalid.')
    if any(not _label(value[key],300) for key in ('collection','corpus','embedding_model')) or type(value['embedding_dimensions']) is not int or not 1<=value['embedding_dimensions']<=10000:
        raise ValueError('Manifest collection identity is invalid.')
    sources=value['sources']
    if not isinstance(sources,list) or len(sources)>MAX_SOURCES:
        raise ValueError('Manifest source inventory is invalid.')
    urls=[];identifiers=set()
    for source in sources:
        if not isinstance(source,dict) or set(source)!=set(SOURCE_FIELDS)|{'chunks'}:
            raise ValueError('Manifest source schema is invalid.')
        if any(not _label(source[key]) for key in SOURCE_FIELDS) or any(not _hex(source[key]) for key in ('doc_id','source_version','content_sha256','license_policy_sha256')):
            raise ValueError('Manifest source provenance is invalid.')
        urls.append(source['url'])
        chunks=source['chunks']
        if not isinstance(chunks,list) or not chunks or len(chunks)>MAX_CHUNKS:
            raise ValueError('Manifest source chunk inventory is invalid.')
        for ordinal,chunk in enumerate(chunks):
            if not isinstance(chunk,dict) or set(chunk)!={'ordinal','chunk_id','payload_sha256','source_html_sha256','retrieved_at'}:
                raise ValueError('Manifest chunk schema is invalid.')
            if type(chunk['ordinal']) is not int or chunk['ordinal']!=ordinal or any(not _hex(chunk[k]) for k in ('chunk_id','payload_sha256','source_html_sha256')) or not _label(chunk['retrieved_at'],80):
                raise ValueError('Manifest chunk provenance is invalid.')
            if chunk['chunk_id'] in identifiers or len(identifiers)>=MAX_CHUNKS:
                raise ValueError('Manifest contains duplicate or excessive chunks.')
            identifiers.add(chunk['chunk_id'])
    if urls!=sorted(set(urls)):
        raise ValueError('Manifest source identities are not unique and ordered.')
    canonical(value)


def _identity(value):
    return {k:value[k] for k in ('collection','corpus','embedding_model','embedding_dimensions')}


def proposal(current, previous=None):
    validate_snapshot(current)
    old={}
    if previous is not None:
        validate_receipt(previous)
        prior=previous['proposal']['snapshot']
        if _identity(current)!=_identity(prior):raise ValueError('Manifest predecessor belongs to another collection identity.')
        old={source['url']:source for source in prior['sources']}
    new={source['url']:source for source in current['sources']}
    changes={'added': sorted(new.keys()-old.keys()),'removed':sorted(old.keys()-new.keys()),
             'changed':sorted(url for url in new.keys()&old.keys() if new[url]!=old[url]),
             'unchanged':sorted(url for url in new.keys()&old.keys() if new[url]==old[url])}
    value={'format':PROPOSAL,'previous_receipt_sha256':digest(previous) if previous is not None else None,
           'snapshot':current,'changes':changes}
    canonical(value)
    return value


def validate_proposal(value):
    if not isinstance(value,dict) or set(value)!={'format','previous_receipt_sha256','snapshot','changes'} or value['format']!=PROPOSAL:
        raise ValueError('Manifest proposal schema is invalid.')
    previous=value['previous_receipt_sha256']
    if previous is not None and not _hex(previous):raise ValueError('Manifest predecessor digest is invalid.')
    validate_snapshot(value['snapshot'])
    change=value['changes']
    if not isinstance(change,dict) or set(change)!={'added','removed','changed','unchanged'}:
        raise ValueError('Manifest change inventory is invalid.')
    all_urls=[]
    for urls in change.values():
        if not isinstance(urls,list) or len(urls)>MAX_SOURCES or any(not _label(url) for url in urls) or urls!=sorted(set(urls)):
            raise ValueError('Manifest change identities are invalid.')
        all_urls.extend(urls)
    if len(all_urls)!=len(set(all_urls)) or sorted(change['added']+change['changed']+change['unchanged'])!=[source['url'] for source in value['snapshot']['sources']]:
        raise ValueError('Manifest change inventory is inconsistent.')
    if previous is None and (change['removed'] or change['changed'] or change['unchanged']):
        raise ValueError('Initial manifest changes must enumerate additions only.')
    canonical(value)


def validate_receipt(value):
    if not isinstance(value,dict) or set(value)!={'format','proposal','proposal_sha256','reviewer','reviewed_at','attestation'} or value['format']!=FORMAT:
        raise ValueError('Reviewed manifest receipt schema is invalid.')
    validate_proposal(value['proposal'])
    if value['proposal_sha256']!=digest(value['proposal']) or not _label(value['reviewer'],128) or value['attestation']!=ATTESTATION or not _label(value['reviewed_at'],80):
        raise ValueError('Reviewed manifest receipt is not bound to its proposal.')
    try:reviewed=datetime.fromisoformat(value['reviewed_at'])
    except ValueError:raise ValueError('Manifest review timestamp is invalid.') from None
    if reviewed.tzinfo is None or reviewed>datetime.now(timezone.utc):
        raise ValueError('Manifest review timestamp is invalid.')
    canonical(value)


def validate_approval_request(candidate, expected_sha256, *, reviewer, attested):
    validate_proposal(candidate)
    if not _hex(expected_sha256) or digest(candidate)!=expected_sha256:
        raise ValueError('Exact reviewed proposal digest is required.')
    if attested is not True or not _label(reviewer,128):
        raise ValueError('Explicit operator review attestation and reviewer label are required.')


def approve(candidate, expected_sha256, current, previous, *, reviewer, attested):
    """Explicit operator action; compare with a newly verified actual inventory."""
    validate_approval_request(candidate,expected_sha256,reviewer=reviewer,attested=attested)
    if candidate!=proposal(current,previous):
        raise ValueError('Manifest proposal no longer matches the reviewed inventory or predecessor.')
    receipt={'format':FORMAT,'proposal':candidate,'proposal_sha256':expected_sha256,
             'reviewer':reviewer,'reviewed_at':datetime.now(timezone.utc).isoformat(),'attestation':ATTESTATION}
    validate_receipt(receipt)
    return receipt


def _unique_object(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError('Manifest JSON contains duplicate keys.')
        result[key]=value
    return result


def read_file(path):
    """Bound and parse a regular local file; do not follow a final symlink."""
    try:
        fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_NONBLOCK',0))
        with os.fdopen(fd,'rb') as file:
            if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):raise ValueError('Manifest must be a regular file.')
            raw=file.read(MAX_BYTES+1)
        if len(raw)>MAX_BYTES:raise ValueError('Manifest exceeds its bounded byte budget.')
        def reject_constant(_):raise ValueError('Manifest contains non-JSON numeric values.')
        value=json.loads(raw.decode('utf-8'),object_pairs_hook=_unique_object,parse_constant=reject_constant)
        canonical(value)
        return value
    except (OSError, UnicodeError, RecursionError, TypeError, ValueError):
        raise ValueError('Manifest file is absent or invalid.') from None


def write_new(path,value):
    """Create a new receipt/proposal only, preserving every prior file."""
    raw=canonical(value)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'wb') as file:
        file.write(raw);file.flush();os.fsync(file.fileno())


def configured_receipt(*, required=True):
    path=os.getenv(PATH_ENV,'');pin=os.getenv(PIN_ENV,'')
    if not path and not pin and not required:return None
    if not path or not _hex(pin):raise ValueError('Reviewed curated manifest path and exact receipt digest are required.')
    receipt=read_file(path)
    validate_receipt(receipt)
    if digest(receipt)!=pin:raise ValueError('Reviewed manifest does not match the configured digest.')
    return receipt


def require_snapshot(current, receipt):
    validate_receipt(receipt)
    if current!=receipt['proposal']['snapshot']:
        raise ValueError('Current curated inventory differs from the separately reviewed manifest.')
