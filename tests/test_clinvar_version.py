"""Synthetic tests for exact, metadata-only version provenance."""
import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from pubmed import research_registries as registries
from pubmed.client import efetch_clinvar_xml
from pubmed.clinvar_version import version_reported
from pubmed.monitoring import compare_observation, validated_metadata
from pubmed.provenance import DiscoveryReceipts, canonical_json, sha256
from pubmed.query_identity import exact_query
from tests.test_discovery_provenance import discovery, fixed_query
from tests.test_registry_exact_check import clinvar_item


def xml(version="2", accession="VCV000000123", identifier="123"):
    return (f'<ClinVarResult-Set><VariationArchive Accession="{accession}" Version="{version}" '
            f'VariationID="{identifier}"><ClassifiedRecord>IGNORED SYNTHETIC CONTENT</ClassifiedRecord>'
            '</VariationArchive></ClinVarResult-Set>').encode()


def lookup(version="2", accession="VCV000000123"):
    with patch.object(registries,"esummary_clinvar",new=AsyncMock(return_value={
            "result":{"uids":["123"],"123":clinvar_item(accession=accession)}})) as summary, patch.object(
            registries,"efetch_clinvar_xml",new=AsyncMock(return_value=xml(version))) as fetch:
        result=asyncio.run(registries.recheck_clinvar_version("123","hbb"))
        summary.assert_awaited_once_with(["123"])
        fetch.assert_awaited_once_with("123")
        return result


class ClinVarVersionTests(unittest.TestCase):
    def test_exact_xml_version_and_only_required_attributes(self):
        self.assertEqual(version_reported(xml(),"123"),"VCV000000123.2")
        self.assertEqual(version_reported(b'<!DOCTYPE ClinVarResult-Set SYSTEM "https://example.invalid/ignore.dtd">'+xml(),"123"),
                         "VCV000000123.2")

    def test_malformed_ambiguous_mismatched_and_entity_xml_rejected(self):
        for payload in (b"",b"<ClinVarResult-Set/>",xml("0"),xml("01"),xml("1e2"),xml("1234567890"),
                        xml(accession="VCV000000124"),xml(identifier="124"),
                        xml().replace(b"</ClinVarResult-Set>",b'<VariationArchive Accession="VCV000000123" Version="2" VariationID="123"/></ClinVarResult-Set>'),
                        xml().replace(b"<ClassifiedRecord>",b"<VariationArchive>").replace(b"</ClassifiedRecord>",b"</VariationArchive>"),
                        xml().replace(b"</ClinVarResult-Set>",b"<ERROR>failed</ERROR></ClinVarResult-Set>"),
                        b'<!DOCTYPE ClinVarResult-Set [<!ENTITY leak SYSTEM "file:///etc/passwd">]>'+xml(),
                        b"<ClinVarResult-Set>"+b"<a>"*65+b"</a>"*65+b"</ClinVarResult-Set>",
                        b"x"*2_000_001,xml()[:-2]):
            with self.subTest(payload=payload[:80]),self.assertRaises(ValueError):
                version_reported(payload,"123")

    def test_fixed_fetch_refuses_redirect_overflow_and_invalid_identifiers(self):
        calls=[]
        def handler(request):
            calls.append(request)
            return httpx.Response(200,content=xml())
        self.assertEqual(asyncio.run(efetch_clinvar_xml("123",transport=httpx.MockTransport(handler))),xml())
        req=calls[0]
        self.assertEqual((req.method,req.url.host,req.url.path),("GET","eutils.ncbi.nlm.nih.gov","/entrez/eutils/efetch.fcgi"))
        self.assertEqual({k:req.url.params[k] for k in ("db","id","rettype","retmode")},
                         {"db":"clinvar","id":"VCV000000123","rettype":"vcv","retmode":"xml"})
        for invalid in ("../123","000123","1234567890"):
            with self.assertRaises(ValueError):asyncio.run(efetch_clinvar_xml(invalid,transport=httpx.MockTransport(handler)))
        self.assertEqual(len(calls),1)
        for response in (httpx.Response(302,headers={"Location":"https://example.invalid/"}),httpx.Response(404),
                         httpx.Response(200,content=b"x"*2_000_001)):
            with self.assertRaises((ValueError,httpx.HTTPStatusError)):
                asyncio.run(efetch_clinvar_xml("123",transport=httpx.MockTransport(lambda _:response)))

    def test_version_confirmation_does_not_invent_summary_or_retain_content(self):
        for accession in (None,"VCV000000123","VCV000000123.2"):
            result=lookup(accession=accession)
            record=result["records"][0]
            self.assertEqual(record["accession_reported"],accession)
            self.assertEqual(record["vcv_accession_version_reported"],"VCV000000123.2")
            self.assertNotIn("IGNORED",json.dumps(result))
            self.assertNotIn("clinical_significance",record)
            self.assertFalse(result["indexed"]);self.assertFalse(result["clinical_evidence"])
        with self.assertRaises(ValueError):lookup(accession="VCV000000123.1")

    def test_candidate_resolution_is_provider_session_and_intake_bound(self):
        cache=DiscoveryReceipts()
        data=lookup()
        scope=("synthetic",1,"session")
        normal=cache.issue(data,"clinvar","hbb",scope,1,expected_query=data["query"])
        receipt=normal["records"][0]["discovery_receipt"]
        self.assertEqual(cache.resolve_candidate(receipt,scope,"clinvar")["record"],data["records"][0])
        for wrong_scope,provider in ((("other",1,"session"),"clinvar"),(scope,"pubmed")):
            with self.assertRaises(ValueError):cache.resolve_candidate(receipt,wrong_scope,provider)
        observation=cache.issue(data,"clinvar","hbb",scope,1,expected_query=data["query"],observation_binding=(1,"a"*64))
        with self.assertRaises(ValueError):cache.resolve_candidate(observation["records"][0]["discovery_receipt"],scope,"clinvar")

    def test_enrichment_binds_initial_fixed_snapshot_without_recursive_history(self):
        cache=DiscoveryReceipts()
        scope=("synthetic",1,"session")
        result=discovery("clinvar","hbb","123",accession_reported="VCV000000123")
        base=cache.issue(result,"clinvar","hbb",scope,1,expected_query=fixed_query("clinvar","hbb"))
        initial=cache.resolve_candidate(base["records"][0]["discovery_receipt"],scope,"clinvar")
        def enrich(previous,version):
            result=lookup(version)
            return cache.issue(result,"clinvar","hbb",scope,1,
                expected_query=exact_query("clinvar","123",version=True),origin_snapshot=previous)
        first=enrich(initial,"2")
        snapshot=cache.resolve_candidate(first["records"][0]["discovery_receipt"],scope,"clinvar")
        origin=snapshot["discovery_origin"]
        self.assertEqual(origin,{"snapshot":initial,"snapshot_sha256":sha256(canonical_json(initial))})
        self.assertNotIn(base["records"][0]["discovery_receipt"],canonical_json(snapshot))
        self.assertEqual(validated_metadata(snapshot)[0],("clinvar","123",result["records"][0]["url"]))
        second=enrich(snapshot,"3")
        newer=cache.resolve_candidate(second["records"][0]["discovery_receipt"],scope,"clinvar")
        self.assertEqual(newer["discovery_origin"],origin)
        self.assertEqual(newer["record"]["vcv_accession_version_reported"],"VCV000000123.3")
        self.assertNotIn("discovery_origin",origin["snapshot"])
        for invalid in ({**initial,"topic":"brca2"},{**initial,"query":"wrong lookup"},
                        {**initial,"retrieved_at":"2099-01-01T00:00:00Z"}):
            with self.assertRaises(ValueError):enrich(invalid,"2")

    def test_origin_tampering_and_rebinding_invalidates_stored_metadata(self):
        base=discovery("clinvar","hbb","123",accession_reported="VCV000000123")
        cache=DiscoveryReceipts()
        scope=("synthetic",1,"session")
        issued=cache.issue(base,"clinvar","hbb",scope,1,expected_query=fixed_query("clinvar","hbb"))
        initial=cache.resolve_candidate(issued["records"][0]["discovery_receipt"],scope,"clinvar")
        enriched=lookup()
        issued=cache.issue(enriched,"clinvar","hbb",scope,1,expected_query=exact_query("clinvar","123",version=True),
                           origin_snapshot=initial)
        snapshot=cache.resolve_candidate(issued["records"][0]["discovery_receipt"],scope,"clinvar")
        # Rehashing a moved snapshot cannot change the exact identity or topic.
        other={**initial,"topic":"brca2"}
        nested={**initial,"discovery_origin":snapshot["discovery_origin"]}
        for changed in ({**snapshot,"discovery_origin":{**snapshot["discovery_origin"],"snapshot_sha256":"0"*64}},
                        {**snapshot,"discovery_origin":{"snapshot":other,"snapshot_sha256":sha256(canonical_json(other))}},
                        {**snapshot,"discovery_origin":{"snapshot":nested,"snapshot_sha256":sha256(canonical_json(nested))}},
                        {**snapshot,"query":"wrong exact operation"}):
            with self.assertRaises(ValueError):validated_metadata(changed)
        # Pre-increment historical provenance remains readable; no origin is invented.
        legacy={k:v for k,v in snapshot.items() if k!="discovery_origin"}
        self.assertEqual(validated_metadata(legacy)[0],validated_metadata(snapshot)[0])

    def test_version_changes_compare_and_downgrade_fails(self):
        cache=DiscoveryReceipts()
        scope=("synthetic",1,"session")
        def snapshot(result,at):
            result["retrieved_at"]=at
            receipt=cache.issue(result,"clinvar","hbb",scope,1,expected_query=result["query"])["records"][0]["discovery_receipt"]
            return cache.resolve_candidate(receipt,scope,"clinvar")
        original=snapshot(lookup(),"2026-01-01T00:00:00Z")
        same=snapshot(lookup(),"2026-02-01T00:00:00Z")
        changed=snapshot(lookup("3"),"2026-03-01T00:00:00Z")
        self.assertEqual(compare_observation(original,same)[0],"metadata_unchanged")
        self.assertEqual(compare_observation(original,changed)[0],"metadata_changed_quarantined")
        summary=registries.envelope("clinvar","hbb","Synthetic","summary",
                    [registries.clinvar_record("123",clinvar_item(accession="VCV000000123"))],[],"Synthetic")
        with self.assertRaises(ValueError):compare_observation(original,snapshot(summary,"2026-04-01T00:00:00Z"))
        for invalid in (None,"VCV000000456.2","VCV000000123.0"):
            record=dict(original["record"]);record.pop("metadata_sha256");record["vcv_accession_version_reported"]=invalid
            with self.assertRaises(ValueError):validated_metadata({**original,"record":registries.fingerprint(record)})
