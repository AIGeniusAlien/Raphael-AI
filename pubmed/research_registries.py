"""Read-only public registry discovery; never a clinical interpretation or intake."""
import hashlib
import json
import re
from datetime import date as calendar_date, datetime, timezone

import httpx

from pubmed.client import esearch_clinvar, esummary_clinvar

CLINVAR_TOPICS = {
    "brca1": ("BRCA1 registry research", "BRCA1[gene]"),
    "cftr": ("CFTR registry research", "CFTR[gene]"),
    "hbb": ("HBB registry research", "HBB[gene]"),
    "pah": ("PAH registry research", "PAH[gene]"),
}
TRIAL_TOPICS = {
    "gene_therapy": ("Gene therapy research", '"gene therapy"'),
    "gene_editing": ("Gene editing research", '"gene editing"'),
    "base_editing": ("Base editing research", '"base editing"'),
    "genomic_medicine": ("Genomic medicine research", '"genomic medicine"'),
}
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


async def discover_clinvar(topic, limit=10):
    label, query = select(CLINVAR_TOPICS, topic, limit)
    identifiers = await esearch_clinvar(query, retmax=limit)
    response = await esummary_clinvar(identifiers)
    result = response.get("result", {}) if identifiers else {}
    if not isinstance(result, dict) or (identifiers and "result" not in response):
        raise ValueError("Malformed ClinVar summary.")
    records, excluded = [], []
    for identifier in identifiers:
        item = result.get(identifier)
        try:
            if not isinstance(item, dict) or item.get("uid") != identifier:
                raise ValueError("Missing or mismatched registry identity.")
            title = text_field(item.get("title"), 2000, required=True)
            accession = item.get("accession")
            # Do not fabricate a source version. Accept only a matching VCV
            # accession if the upstream summary actually supplies one.
            if accession is not None:
                accession = text_field(accession, 40, required=True)
                match = re.fullmatch(r"VCV([0-9]{9})(?:\.[1-9][0-9]*)?", accession)
                if not match or int(match[1]) != int(identifier):
                    raise ValueError("Mismatched ClinVar accession.")
        except ValueError:
            excluded.append({"id": identifier, "reason": "incomplete_or_mismatched_summary"})
            continue
        records.append(fingerprint({
            "id": identifier, "title": title, "accession_reported": accession,
            "url": f"https://www.ncbi.nlm.nih.gov/clinvar/variation/{identifier}/",
            "review_status": "not_assessed", "status": "unreviewed_registry_candidate",
        }))
    return envelope("clinvar", topic, label, query, records, excluded, CLINVAR_NOTICE)


async def _trial_json(query, limit, *, transport=None):
    # No caller-supplied origin, headers, credentials, pagination or patient text.
    async with httpx.AsyncClient(timeout=15, follow_redirects=False, transport=transport) as client:
        async with client.stream("GET", TRIALS_ENDPOINT, params={
            "query.term": query, "pageSize": limit, "format": "json", "fields": TRIAL_FIELDS
        }) as response:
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
            protocol = study["protocolSection"]
            identification = protocol["identificationModule"]
            status = protocol["statusModule"]
            identifier = identification["nctId"]
            if not isinstance(identifier, str) or not re.fullmatch(r"NCT[0-9]{8}", identifier) or identifier in seen:
                raise ValueError("Invalid or duplicate NCT identifier.")
            seen.add(identifier)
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
        except (KeyError, TypeError, AttributeError, ValueError):
            excluded.append({"position": index, "reason": "incomplete_duplicate_or_malformed_summary"})
            continue
        records.append(fingerprint({
            "id": identifier, "title": title, "overall_status_reported": overall,
            "last_update_post_date_reported": date or None, "has_results_reported": has_results,
            "url": f"https://clinicaltrials.gov/study/{identifier}", "status": "unreviewed_registry_candidate",
        }))
    return envelope("clinicaltrials", topic, label, query, records, excluded, TRIAL_NOTICE)
