"""Pure fixed discovery scope inventory and identity contracts."""
import json
import sqlite3
import unittest

from pubmed.provenance import DiscoveryReceipts
from pubmed.topic_scope import inventory_template, require_scope, snapshot_scope, SQL_SCOPE_FILTER
from tests.test_discovery_provenance import discovery


class DiscoveryTopicScopeTests(unittest.TestCase):
    def test_every_catalog_topic_including_founder_and_genomics_targets_is_present(self):
        providers = inventory_template()
        topics = {provider["id"]: {topic["id"]: topic for topic in provider["topics"]} for provider in providers}
        self.assertEqual({key: len(value) for key, value in topics.items()},
                         {"pubmed": 56, "clinvar": 12, "clinicaltrials": 60})
        for provider, topic in (("pubmed", "genomic_medicine"), ("pubmed", "gene_therapy_research"),
                                ("clinvar", "hbb"), ("clinicaltrials", "base_editing")):
            self.assertEqual(require_scope(provider, topic), (provider, topic))
            self.assertEqual(topics[provider][topic]["source_versions_by_status"],
                             {"approved": 0, "pending": 0, "revoked": 0, "superseded": 0})
        topics["pubmed"]["genomic_medicine"]["source_versions_by_status"]["approved"] = 99
        self.assertEqual(inventory_template()[0]["topics"][0]["source_versions_by_status"]["approved"], 0)
        self.assertEqual(next(t for t in inventory_template()[0]["topics"]
                              if t["id"] == "genomic_medicine")["source_versions_by_status"]["approved"], 0)

    def test_scope_is_provider_specific_and_not_an_arbitrary_query(self):
        for provider, topic in (("clinvar", "gene_therapy"), ("pubmed", "hbb"),
                                ("clinicaltrials", "patient-specific text"), ("any", "genomic_medicine"),
                                (None, "hbb"), ("clinvar", [])):
            with self.subTest(provider=provider, topic=topic):
                with self.assertRaises(ValueError):
                    require_scope(provider, topic)

    def test_snapshot_requires_exact_identity_fingerprint_and_known_original_topic(self):
        cache = DiscoveryReceipts()
        data = discovery("clinvar", "hbb", "123", accession_reported="VCV000000123")
        record = cache.issue(data, "clinvar", "hbb", ("synthetic", 1, "session"), 10, expected_query=data["query"])["records"][0]
        snapshot = json.loads(cache.resolve(record["discovery_receipt"], ("synthetic", 1, "session"), record["url"]))
        self.assertEqual(snapshot_scope(snapshot, record["url"]), ("clinvar", "hbb"))
        with self.assertRaises(ValueError):
            snapshot_scope(snapshot, record["url"].rstrip("/"))
        with self.assertRaises(ValueError):
            snapshot_scope({**snapshot, "topic": "gene_therapy"}, record["url"])
        invalid = {**snapshot, "record": {**snapshot["record"], "title": "Modified synthetic title"}}
        with self.assertRaises(ValueError):
            snapshot_scope(invalid, record["url"])


    def test_sqlite_fts_scope_filters_before_limit_without_matching_malformed_or_manual(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE VIRTUAL TABLE fts USING fts5(body);
            CREATE TABLE discovery(source_id INTEGER PRIMARY KEY,snapshot_json TEXT);
            CREATE TABLE sources(id INTEGER PRIMARY KEY,tenant TEXT,status TEXT);
        """)
        rows = [(1,"alpha","approved",None), (2,"alpha","approved","not valid JSON"),
                (3,"alpha","approved",{"provider":"pubmed","topic":"hbb"}),
                (4,"alpha","pending",{"provider":"clinvar","topic":"hbb"}),
                (5,"beta","approved",{"provider":"clinvar","topic":"hbb"}),
                (6,"alpha","approved",{"provider":"clinvar","topic":"hbb"})]
        for identifier, tenant, status, snapshot in rows:
            db.execute("INSERT INTO fts(rowid,body) VALUES (?,?)", (identifier,"violet calibrator"))
            db.execute("INSERT INTO sources VALUES (?,?,?)", (identifier,tenant,status))
            if snapshot is not None:
                db.execute("INSERT INTO discovery VALUES (?,?)",
                           (identifier,json.dumps(snapshot) if isinstance(snapshot,dict) else snapshot))
        query = ("SELECT s.id FROM fts JOIN sources s ON s.id=fts.rowid LEFT JOIN discovery d ON d.source_id=s.id "
                 "WHERE fts MATCH :q AND s.tenant=:t AND s.status='approved'")
        params = {"q":"violet","t":"alpha","p":"clinvar","topic":"hbb","k":1}
        self.assertEqual(db.execute(query+" ORDER BY s.id LIMIT :k",params).fetchall(), [(1,)])
        self.assertEqual(db.execute(query+SQL_SCOPE_FILTER+" ORDER BY s.id LIMIT :k",params).fetchall(), [(6,)])
        params["topic"] = "hbb' OR 1=1 --"
        self.assertEqual(db.execute(query+SQL_SCOPE_FILTER+" ORDER BY s.id LIMIT :k",params).fetchall(), [])
