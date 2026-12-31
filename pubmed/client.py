import os
import json
import httpx

NCBI_API_KEY = os.getenv("NCBI_API_KEY", "").strip()
NCBI_EMAIL = os.getenv("NCBI_EMAIL", "").strip()
NCBI_TOOL = os.getenv("NCBI_TOOL", "RaphaelAI").strip()

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


async def _get_bytes(path,params,*,transport=None):
    # Fixed authorized origin,no redirects,retries or unlimited response buffering.
    async with httpx.AsyncClient(timeout=30,follow_redirects=False,**({"transport":transport} if transport is not None else {})) as client:
        async with client.stream('GET',EUTILS+'/'+path,params=params) as response:
            response.raise_for_status()
            body=bytearray()
            async for part in response.aiter_bytes():
                body.extend(part)
                if len(body)>2_000_000:raise ValueError('NCBI response exceeds bounded metadata limit.')
    return bytes(body)


async def _get_json(path,params):
    result=json.loads(await _get_bytes(path,params))
    if not isinstance(result,dict):raise ValueError('NCBI metadata object required.')
    return result

def _params(extra: dict) -> dict:
    p = dict(extra)
    if NCBI_API_KEY:
        p["api_key"] = NCBI_API_KEY
    if NCBI_TOOL:
        p["tool"] = NCBI_TOOL
    if NCBI_EMAIL:
        p["email"] = NCBI_EMAIL
    return p

async def _esearch(db: str, term: str, retmax: int = 20) -> list[str]:
    if not isinstance(term,str) or not 1<=len(term)<=2000 or type(retmax) is not int or not 1<=retmax<=20:
        raise ValueError('Bounded PubMed query and1–20records required.')
    params = _params({
        "db": db,
        "term": term,
        "retmode": "json",
        "retmax": str(retmax),
    })
    if db == 'pubmed':
        params['sort'] = 'relevance'
    data=await _get_json('esearch.fcgi',params)
    search = data.get('esearchresult')
    if not isinstance(search, dict) or search.get('ERROR') or data.get('error'):
        raise ValueError('Invalid NCBI search response.')
    identifiers=search.get('idlist')
    if not isinstance(identifiers,list) or len(identifiers)>retmax or any(not isinstance(item,str) or not item.isascii() or not item.isdigit() or not item or item.startswith('0') or len(item)>12 for item in identifiers) or len(set(identifiers))!=len(identifiers):
        raise ValueError('Invalid bounded NCBI identifier response.')
    return identifiers

async def esearch_pubmed(term: str, retmax: int = 20) -> list[str]:
    return await _esearch("pubmed", term, retmax)


async def esearch_clinvar(term: str, retmax: int = 20) -> list[str]:
    return await _esearch("clinvar", term, retmax)


async def _esummary(db: str, ids: list[str]) -> dict:
    if not isinstance(ids,list) or len(ids)>20 or any(not isinstance(item,str) or not item.isascii() or not item.isdigit() or not item or item.startswith('0') or len(item)>12 for item in ids) or len(set(ids))!=len(ids):
        raise ValueError('Bounded numeric NCBI identifiers required.')
    if not ids:
        return {}
    params = _params({
        "db": db,
        "id": ",".join(ids),
        "retmode": "json",
    })
    return await _get_json('esummary.fcgi',params)


async def esummary_pubmed(ids: list[str]) -> dict:
    return await _esummary("pubmed", ids)


async def esummary_clinvar(ids: list[str]) -> dict:
    return await _esummary("clinvar", ids)


async def efetch_pubmed_xml(identifier: str, *, transport=None) -> bytes:
    """Fetch one fixed public citation; consumers must retain only needed metadata."""
    from pubmed.provenance import candidate_url
    candidate_url("pubmed", identifier)
    return await _get_bytes("efetch.fcgi", _params({
        "db": "pubmed", "id": identifier, "retmode": "xml",
    }), transport=transport)


async def efetch_clinvar_xml(identifier: str, *, transport=None) -> bytes:
    """Fetch one latest VCV by its deterministic accession; never retain XML."""
    from pubmed.clinvar_version import expected_accession
    return await _get_bytes("efetch.fcgi", _params({
        "db": "clinvar", "id": expected_accession(identifier), "rettype": "vcv", "retmode": "xml",
    }), transport=transport)
