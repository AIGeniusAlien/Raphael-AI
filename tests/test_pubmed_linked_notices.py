"""Only synthetic NLM citation XML/summary fixtures; no live metadata lookup."""
import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch
import httpx

from pubmed.client import efetch_pubmed_xml
from pubmed.discovery import publication_record, recheck_pubmed_notices, recheck_pubmed
from pubmed.linked_notices import linked_notices, MAX_XML_BYTES, MAX_RELATIONS
from pubmed.provenance import DiscoveryReceipts
from tests.test_pubmed_exact_check import summary


def citation(relations="", identifier="123"):
    return (f'<?xml version="1.0" encoding="UTF-8"?>'
            '<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2025//EN" '
            '"https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_250101.dtd">'
            f'<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID Version="1">{identifier}</PMID>'
            '<Article><Abstract><AbstractText>Unretained synthetic text</AbstractText>'
            '<PMID>999</PMID></Abstract></Article>'
            f'{relations}</MedlineCitation></PubmedArticle></PubmedArticleSet>').encode()


def relation(kind, pmid=None):
    return f'<CommentsCorrections RefType="{kind}"><RefSource>Unretained synthetic reference</RefSource>'+(
        f'<PMID Version="1">{pmid}</PMID>' if pmid is not None else "")+'</CommentsCorrections>'


def group(*rows):
    return '<CommentsCorrectionsList>'+''.join(rows)+'</CommentsCorrectionsList>'


class LinkedNoticeTests(unittest.TestCase):
    def test_source_reported_direction_missing_pmid_dedup_and_no_content(self):
        rows=group(relation("RetractionIn","456"),relation("RetractionIn","456"),
                   relation("ExpressionOfConcernIn"),relation("ErratumFor","789"),
                   relation("CommentIn","888"),relation("UpdateIn","777"))
        links=linked_notices(citation(rows),"123")
        self.assertEqual([x["relation"] for x in links],["ErratumFor","ExpressionOfConcernIn","RetractionIn","UpdateIn"])
        self.assertEqual(links[1],{"relation":"ExpressionOfConcernIn","pmid":None,"url":None})
        self.assertEqual(links[2]["url"],"https://pubmed.ncbi.nlm.nih.gov/456/")
        self.assertNotIn("Unretained",json.dumps(links))
        self.assertNotIn("888",json.dumps(links))
        self.assertNotIn("999",json.dumps(links))

    def test_missing_wrong_multiple_or_malformed_identity_fails(self):
        for payload in (b"",b"<ERROR/>",citation(identifier="456"),citation().replace(b'<PMID Version="1">123</PMID>',b''),
                        citation().replace(b'<PMID Version="1">123</PMID>',b'<PMID>123</PMID><PMID>123</PMID>'),
                        citation().replace(b'</PubmedArticleSet>',b'<PubmedArticle/></PubmedArticleSet>'),
                        citation().replace(b'</PubmedArticleSet>',b'<DeleteCitation/></PubmedArticleSet>'),
                        citation(group(relation("RetractionIn","123"))),
                        citation(group(relation("RetractionIn","NaN"))),
                        citation(group('<CommentsCorrections RefType="RetractionIn"><PMID>456</PMID><PMID>789</PMID></CommentsCorrections>')),
                        citation(group('<wrong/>')),citation()[:-1]):
            with self.subTest(payload=payload[:80]):
                with self.assertRaises(ValueError):linked_notices(payload,"123")

    def test_xml_rejects_internal_entities_expansion_and_bounds(self):
        attacks=[
            b'<!DOCTYPE PubmedArticleSet [<!ENTITY x SYSTEM "file:///etc/passwd">]><PubmedArticleSet>&x;</PubmedArticleSet>',
            b'<!DOCTYPE PubmedArticleSet [<!ENTITY x "123">]><PubmedArticleSet>&x;</PubmedArticleSet>',
            b'x'*(MAX_XML_BYTES+1),
            citation(group(*(relation("ErratumIn",str(456+i)) for i in range(MAX_RELATIONS+1)))),
            citation().replace(b'<Article>',b'<Article>'+b'<a>'*70).replace(b'</Article>',b'</a>'*70+b'</Article>')]
        for payload in attacks:
            with self.assertRaises(ValueError):linked_notices(payload,"123")

    def test_exact_xml_transport_fixed_identifier_and_no_redirect(self):
        calls=[]
        def handler(request):
            calls.append(request)
            return httpx.Response(200,content=citation())
        data=asyncio.run(efetch_pubmed_xml("123",transport=httpx.MockTransport(handler)))
        self.assertEqual(data,citation())
        r=calls[0]
        self.assertEqual((r.method,r.url.scheme,r.url.host,r.url.path),
                         ("GET","https","eutils.ncbi.nlm.nih.gov","/entrez/eutils/efetch.fcgi"))
        self.assertEqual(r.url.params.get("id"),"123")
        self.assertEqual(r.url.params.get("db"),"pubmed")
        self.assertEqual(r.url.params.get("retmode"),"xml")
        self.assertNotIn("term",r.url.params)
        for response in (httpx.Response(302,headers={"Location":"https://example.invalid/"}),httpx.Response(404),
                         httpx.Response(200,content=b"x"*(MAX_XML_BYTES+1))):
            seen=[]
            def bad(request):
                seen.append(request);return response
            with self.assertRaises((httpx.HTTPStatusError,ValueError)):
                asyncio.run(efetch_pubmed_xml("123",transport=httpx.MockTransport(bad)))
            self.assertEqual(len(seen),1)
        with self.assertRaises(ValueError):asyncio.run(efetch_pubmed_xml("../123",transport=httpx.MockTransport(handler)))
        self.assertEqual(len(calls),1)

    def test_exact_relation_lookup_keeps_old_fingerprint_if_no_links_and_positive_changes(self):
        response={"result":{"123":summary()}}
        with patch("pubmed.discovery.esummary_pubmed",new=AsyncMock(return_value=response)) as esummary, patch(
                "pubmed.discovery.efetch_pubmed_xml",new=AsyncMock(return_value=citation())) as efetch:
            old=asyncio.run(recheck_pubmed("123","genomic_medicine"));efetch.assert_not_awaited()
            same=asyncio.run(recheck_pubmed_notices("123","genomic_medicine"))
            self.assertEqual(same["records"],old["records"]);efetch.assert_awaited_once_with("123")
            self.assertIn("does not establish",same["notice"])
            efetch.return_value=citation(group(relation("RetractionIn","456")))
            changed=asyncio.run(recheck_pubmed_notices("123","genomic_medicine"))
            self.assertEqual(esummary.await_count,3)
        self.assertNotEqual(changed["records"][0]["metadata_sha256"],old["records"][0]["metadata_sha256"])
        self.assertEqual(changed["records"][0]["id"],"123")
        self.assertNotIn("Unretained",json.dumps(changed))

    def test_notice_receipt_observation_only_even_without_concern_publication_type(self):
        with patch("pubmed.discovery.esummary_pubmed",new=AsyncMock(return_value={"result":{"123":summary()}})), patch(
                "pubmed.discovery.efetch_pubmed_xml",new=AsyncMock(return_value=citation(group(relation("RetractionIn","456"))))):
            result=asyncio.run(recheck_pubmed_notices("123","genomic_medicine"))
        cache=DiscoveryReceipts();scope=("synthetic",1,"session");binding=(10,"a"*64)
        with self.assertRaises(ValueError):cache.issue(result,"pubmed","genomic_medicine",scope,1,expected_query=result["query"])
        issued=cache.issue(result,"pubmed","genomic_medicine",scope,1,expected_query=result["query"],observation_binding=binding)
        rec=issued["records"][0];token=rec["discovery_receipt"]
        for wrong in (None,(11,"a"*64),(10,"b"*64)):
            with self.assertRaises(ValueError):cache.resolve(token,scope,rec["url"],observation_binding=wrong)
        snapshot=json.loads(cache.resolve(token,scope,rec["url"],observation_binding=binding))
        self.assertEqual(snapshot["record"]["linked_publication_notices_reported"][0]["pmid"],"456")
