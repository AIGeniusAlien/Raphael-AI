"""Exercise the exact inventory membership query on real synthetic SQLite FTS5."""
import sqlite3
import unittest

from pubmed.inventory_integrity import INDEX_MEMBERSHIP_SQL, reconcile_index


class InventoryIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
          CREATE TABLE dev_evidence_sources(id INTEGER PRIMARY KEY,tenant TEXT,title TEXT);
          CREATE TABLE dev_evidence_chunks(chunk_id TEXT PRIMARY KEY,source_id INTEGER,body TEXT);
          CREATE VIRTUAL TABLE dev_evidence_fts USING fts5(chunk_id UNINDEXED,title,body);
          INSERT INTO dev_evidence_sources VALUES(1,'one','Synthetic'),(2,'two','Outside'),(3,'one','Pending');
          INSERT INTO dev_evidence_chunks VALUES('a',1,'violet'),('b',1,'orange'),('c',2,'private'),('p',3,'pending');
          INSERT INTO dev_evidence_fts VALUES('a','Synthetic','violet'),('b','Synthetic','orange'),('c','Outside','private');
        """)
        self.expected = {"a": 1, "b": 1}

    def check(self, expected=None, tenant="one"):
        reconcile_index(self.expected if expected is None else expected,
                        self.db.execute(INDEX_MEMBERSHIP_SQL, {"t": tenant, "limit": 20}))

    def test_exact_membership_and_tenant_isolation(self):
        self.check()
        self.check({"c": 2}, "two")
        self.check({}, "empty")

    def test_missing_membership(self):
        self.db.execute("DELETE FROM dev_evidence_fts WHERE chunk_id='b'")
        with self.assertRaises(ValueError):
            self.check()

    def test_duplicate_membership(self):
        self.db.execute("INSERT INTO dev_evidence_fts VALUES('a','Synthetic','violet')")
        with self.assertRaises(ValueError):
            self.check()

    def test_modified_body_or_title(self):
        for column in ("title", "body"):
            with self.subTest(column=column):
                self.db.execute("SAVEPOINT edit")
                self.db.execute(f"UPDATE dev_evidence_fts SET {column}='altered' WHERE chunk_id='a'")
                with self.assertRaises(ValueError):
                    self.check()
                self.db.execute("ROLLBACK TO edit")
                self.db.execute("RELEASE edit")

    def test_pending_row_cannot_count_as_approved(self):
        self.db.execute("INSERT INTO dev_evidence_fts VALUES('p','Pending','pending')")
        with self.assertRaises(ValueError):
            self.check()
        self.check({"c": 2}, "two")
