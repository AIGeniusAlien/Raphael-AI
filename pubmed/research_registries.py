"""Read-only public registry discovery; never a clinical interpretation or intake."""
import hashlib
import json
import re
from datetime import date as calendar_date, datetime, timezone

import httpx

from pubmed.client import esearch_clinvar, esummary_clinvar, efetch_clinvar_xml
from pubmed.clinvar_version import expected_accession, version_reported
from pubmed.provenance import candidate_url
from pubmed.specialty_catalog import SPECIALTIES
from pubmed.query_identity import exact_query

CLINVAR_TOPICS = {
    "brca1": ("BRCA1 registry research", "BRCA1[gene]"),
    "cftr": ("CFTR registry research", "CFTR[gene]"),
    "hbb": ("HBB registry research", "HBB[gene]"),
    "pah": ("PAH registry research", "PAH[gene]"),
    "brca2": ("BRCA2 registry research", "BRCA2[gene]"),
    "ldlr": ("LDLR registry research", "LDLR[gene]"),
    "myh7": ("MYH7 registry research", "MYH7[gene]"),
    "mlh1": ("MLH1 registry research", "MLH1[gene]"),
    "msh2": ("MSH2 registry research", "MSH2[gene]"),
    "smn1": ("SMN1 registry research", "SMN1[gene]"),
    "gaa": ("GAA registry research", "GAA[gene]"),
    "f8": ("F8 registry research", "F8[gene]"),
}
TRIAL_TOPICS = {
    "gene_therapy": ("Gene therapy research", '"gene therapy"'),
    "gene_editing": ("Gene editing research", '"gene editing"'),
    "base_editing": ("Base editing research", '"base editing"'),
    "genomic_medicine": ("Genomic medicine research", '"genomic medicine"'),
    "prime_editing": ("Prime editing research", '"prime editing"'),
    "cell_therapy": ("Cell therapy research", '"cell therapy"'),
    "pharmacogenomics": ("Pharmacogenomics research", '"pharmacogenomics" OR "pharmacogenetics"'),
    "variant_interpretation": ("Variant interpretation research", '"genetic variant interpretation"'),
}
# The stable founder discipline IDs are shared across search providers, not
# evidence relevance labels. Quote each fixed catalog phrase separately; never
# accept patient identifiers, custom filters, free text or dynamically sourced
# query terms. Existing registry topic IDs/queries above remain unchanged.
_GENOMIC_PUBMED_ONLY = frozenset({"genomic_medicine", "variant_interpretation",
                                "gene_therapy_research", "pharmacogenomics"})
for _topic, (_label, _terms) in SPECIALTIES.items():
    if _topic not in _GENOMIC_PUBMED_ONLY:
        TRIAL_TOPICS[_topic] = (_label + " research", " OR ".join(
            '"' + phrase + '"' for phrase in _terms.split(" OR ")))

CLINVAR_NOTICE = ("ClinVar registry metadata only. Variant identities and classifications require "
                  "review of the original versioned record and submissions; conflicts may exist. "
                  "No patient-specific interpretation, evidence approval or indexing.")
TRIAL_NOTICE = ("ClinicalTrials.gov registration metadata only. Registry status and results availability "
                "are source-reported, not proof of safety, efficacy, approval or patient eligibility. "
                "No trial recommendation, evidence approval or indexing.")
TRIALS_ENDPOINT = "https://clinicaltrials.gov/api/v2/studies"
TRIAL_FIELDS = "NCTId,BriefTitle,OverallStatus,LastUpdatePostDate,HasResults"
MAX_BODY = 2_000_000


def fingerprint(record):
    """Hash the normalized displayed metadata, not the source document or license."""
    return {**record, "metadata_sha256": hashlib.sha256(json.dumps(
        record, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")).hexdigest()}


def envelope(provider, topic, label, query, records, excluded, notice):
    return {"provider": provider, "specialty": topic, "label": label, "query": query,
            "retrieved_at": datetime.now(timezone.utc).isoformat(), "records": records,
            "excluded": excluded, "clinical_evidence": False, "indexed": False,
            "notice": notice}


def topics(catalog):
    return [{"id": key, "label": label, "coverage": "discovery_target_not_clinically_validated"}
            for key, (label, _) in catalog.items()]


def text_field(value, limit, *, required=False):
    if not isinstance(value, str) or len(value) > limit or (required and not value.strip()):
        raise ValueError("Invalid registry text field.")
    return value


def select(catalog, topic, limit):
    if topic not in catalog or type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("Select a fixed research topic and a limit of 1–20.")
    return catalog[topic]


def clinvar_record(identifier, item):
    """Normalize the same bounded source-reported fields for discovery and observation."""
    url = candidate_url("clinvar", identifier)
    if not isinstance(item, dict) or item.get("uid") != identifier or item.get("error"):
        raise ValueError("Missing or mismatched registry identity.")
    title = text_field(item.get("title"), 2000, required=True)
    accession = item.get("accession")
    # A missing accession/version must remain unknown, not synthesized.
    if accession is not None:
        accession = text_field(accession, 40, required=True)
        match = re.fullmatch(r"VCV([0-9]{9})(?:\.[1-9][0-9]*)?", accession)
        if not match or int(match[1]) != int(identifier):
            raise ValueError("Mismatched ClinVar accession.")
    return fingerprint({
        "id": identifier, "title": title, "accession_reported": accession,
        "url": url, "review_status": "not_assessed", "status": "unreviewed_registry_candidate",
    })


async def discover_clinvar(topic, limit=10):
    label, query = select(CLINVAR_TOPICS, topic, limit)
    identifiers = await esearch_clinvar(query, retmax=limit)
    response = await esummary_clinvar(identifiers)
    result = response.get("result", {}) if identifiers else {}
    if response.get("error") or not isinstance(result, dict) or (identifiers and "result" not in response):
        raise ValueError("Malformed ClinVar summary.")
    records, excluded = [], []
    for identifier in identifiers:
        try:
            records.append(clinvar_record(identifier, result.get(identifier)))
        except ValueError:
            excluded.append({"id": identifier, "reason": "incomplete_or_mismatched_summary"})
    return envelope("clinvar", topic, label, query, records, excluded, CLINVAR_NOTICE)


async def recheck_clinvar(identifier, topic):
    candidate_url("clinvar", identifier)
    label, _ = select(CLINVAR_TOPICS, topic, 1)
    response = await esummary_clinvar([identifier])
    result = response.get("result")
    if (response.get("error") or not isinstance(result, dict)
            or set(result) - {identifier, "uids"}
            or ("uids" in result and result["uids"] != [identifier])):
        raise ValueError("Exact ClinVar summary unavailable.")
    record = clinvar_record(identifier, result.get(identifier))
    return envelope("clinvar", topic, label, exact_query("clinvar", identifier),
                    [record], [], CLINVAR_NOTICE + " Observation only; absence is not withdrawal or clearance.")


async def recheck_clinvar_version(identifier, topic):
    """Cross-check latest single-record summary and authoritative VCV version."""
    expected_accession(identifier)
    result = await recheck_clinvar(identifier, topic)
    version = version_reported(await efetch_clinvar_xml(identifier), identifier)
    metadata = dict(result["records"][0])
    reported = metadata.get("accession_reported")
    if reported and "." in reported and reported != version:
        raise ValueError("ClinVar summary and XML versions disagree; retry review.")
    metadata.pop("metadata_sha256")
    metadata["vcv_accession_version_reported"] = version
    result["records"] = [fingerprint(metadata)]
    result["query"] = exact_query("clinvar", identifier, version=True)
    result["retrieved_at"] = datetime.now(timezone.utc).isoformat()
    result["notice"] = CLINVAR_NOTICE + " VCV version reported by EFetch; matching version does not establish currency or clinical validity."
    return result


async def _trial_response(endpoint, params, *, transport=None):
    # Only internal fixed-origin endpoints; no caller-supplied URL or patient text.
    async with httpx.AsyncClient(timeout=15, follow_redirects=False, transport=transport) as client:
        async with client.stream("GET", endpoint, params=params) as response:
            response.raise_for_status()
            data = bytearray()
            async for part in response.aiter_bytes():
                data.extend(part)
                if len(data) > MAX_BODY:
                    raise ValueError("Registry response exceeds metadata limit.")
    payload = json.loads(data)
    if not isinstance(payload, dict):
        raise ValueError("Registry response must be an object.")
    return payload


async def _trial_json(query, limit, *, transport=None):
    return await _trial_response(TRIALS_ENDPOINT, {
        "query.term": query, "pageSize": limit, "format": "json", "fields": TRIAL_FIELDS
    }, transport=transport)


async def _trial_exact_json(identifier, *, transport=None):
    candidate_url("clinicaltrials", identifier)
    return await _trial_response(TRIALS_ENDPOINT + "/" + identifier, {
        "fields": TRIAL_FIELDS
    }, transport=transport)


def trial_record(study, expected_identifier=None):
    protocol = study["protocolSection"]
    identification = protocol["identificationModule"]
    status = protocol["statusModule"]
    identifier = identification["nctId"]
    url = candidate_url("clinicaltrials", identifier)
    if expected_identifier is not None and identifier != expected_identifier:
        raise ValueError("Mismatched NCT identifier.")
    title = text_field(identification["briefTitle"], 2000, required=True)
    overall = text_field(status["overallStatus"], 100, required=True)
    date = text_field(status.get("lastUpdatePostDateStruct", {}).get("date", ""), 30)
    if date:
        if not re.fullmatch(r"[0-9]{4}(?:-[0-9]{2}(?:-[0-9]{2})?)?", date):
            raise ValueError("Malformed registry date.")
        parts = [int(part) for part in date.split("-")]
        calendar_date(*([*parts, 1, 1][:3]))
    has_results = study.get("hasResults")
    if has_results is not None and type(has_results) is not bool:
        raise ValueError("Malformed results flag.")
    return fingerprint({
        "id": identifier, "title": title, "overall_status_reported": overall,
        "last_update_post_date_reported": date or None, "has_results_reported": has_results,
        "url": url, "status": "unreviewed_registry_candidate",
    })


async def discover_trials(topic, limit=10):
    label, query = select(TRIAL_TOPICS, topic, limit)
    payload = await _trial_json(query, limit)
    studies = payload.get("studies")
    if not isinstance(studies, list) or len(studies) > limit:
        raise ValueError("Malformed or oversized ClinicalTrials.gov response.")
    records, excluded = [], []
    seen = set()
    for index, study in enumerate(studies):
        try:
            identifier = study["protocolSection"]["identificationModule"]["nctId"]
            candidate_url("clinicaltrials", identifier)
            if identifier in seen:
                raise ValueError("Duplicate NCT identifier.")
            seen.add(identifier)
            records.append(trial_record(study))
        except (KeyError, TypeError, AttributeError, ValueError):
            excluded.append({"position": index, "reason": "incomplete_duplicate_or_malformed_summary"})
    return envelope("clinicaltrials", topic, label, query, records, excluded, TRIAL_NOTICE)


async def recheck_trials(identifier, topic):
    candidate_url("clinicaltrials", identifier)
    label, _ = select(TRIAL_TOPICS, topic, 1)
    study = await _trial_exact_json(identifier)
    try:
        if not isinstance(study, dict) or "studies" in study or "error" in study:
            raise ValueError("Ambiguous single-study response.")
        record = trial_record(study, expected_identifier=identifier)
    except (KeyError, TypeError, AttributeError, ValueError):
        raise ValueError("Exact ClinicalTrials.gov summary unavailable.") from None
    return envelope("clinicaltrials", topic, label, exact_query("clinicaltrials", identifier),
                    [record], [], TRIAL_NOTICE + " Observation only; an unavailable record does not establish withdrawal.")
