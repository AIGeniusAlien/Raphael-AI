"""Pure routine source monitoring history; synthetic registry metadata only."""
import json
import unittest
from pubmed import monitor_receipts as mr
from pubmed.provenance import canonical_json,sha256
from tests.test_discovery_provenance import discovery


class RoutineReceiptTests(unittest.TestCase):
    def setUp(self):
        def raw(at):
            rec=discovery()["records"][0]
            return canonical_json({"schema":"raphael-discovery-provenance-v1",
                "verification":"server_observed_metadata_only","provider":"clinicaltrials",
                "retrieved_at":at,"record":rec})
        first=raw("2026-01-01T00:00:00+00:00")
        self.source={"id":1,"tenant":"alpha","url":json.loads(first)["record"]["url"],
            "status":"approved","reviewed_by":2,"reviewed_at":"2026-01-01T01:00:00+00:00",
            "version_sha256":"a"*64,"snapshot_json":first,"snapshot_sha256":sha256(first),
            "last_observation_outcome":mr.EVENT}
        self.rows=[];self.anchors=[];self.markers=[]
        for i,month in enumerate((2,3),1):
            at=f"2026-0{month}-01T00:00:00+00:00"
            candidate=raw(at)
            self.rows.append({"id":i,"source_id":1,"version_sha256":"a"*64,"outcome":mr.EVENT,
                "recorder_tenant":"alpha","recorded_by":2,"recorded_at":at,"observed_at":at,
                "snapshot_json":candidate,"snapshot_sha256":sha256(candidate)})
            self.anchors.append({"id":i*2,"tenant":"alpha","actor_id":2,"resource_id":1,"created_at":at})
            self.markers.append({"id":i*2+1,"tenant":"alpha","actor_id":2,"resource_id":1,
                                 "created_at":at,"event":mr.NEW})
        self.source.update(last_observed_at=self.rows[-1]["observed_at"],last_snapshot_sha256=self.rows[-1]["snapshot_sha256"])
        self.values=mr.observations(self.source,self.rows,self.anchors)
        self.receipts=[]
        for value,marker in zip(self.values,self.markers):
            payload=mr.completed(value,marker,"confirmed_observation")
            raw,pin=mr.encode(payload)
            self.receipts.append({"observation_id":value["observation_id"],"source_id":1,"tenant":"alpha",
                                  "receipt_json":raw,"receipt_sha256":pin})

    def test_exact_history_including_older_rows_and_membership(self):
        mr.reconcile(self.values,self.receipts,self.markers)
        with self.assertRaises(ValueError):
            mr.observations(self.source,self.rows[1:],self.anchors)
        for values,receipts,markers in ((self.values[1:],self.receipts,self.markers),
                                        (self.values,self.receipts[1:],self.markers),
                                        (self.values,self.receipts,self.markers[1:])):
            with self.assertRaises(ValueError):
                mr.reconcile(values,receipts,markers)

    def test_rehash_of_older_observation_is_not_exact_history(self):
        old=self.rows[0]
        snapshot=json.loads(old["snapshot_json"])
        snapshot["retrieved_at"]="2026-02-02T00:00:00+00:00"
        raw=canonical_json(snapshot)
        old.update(snapshot_json=raw,snapshot_sha256=sha256(raw),observed_at=snapshot["retrieved_at"])
        values=mr.observations(self.source,self.rows,self.anchors)
        with self.assertRaises(ValueError):
            mr.reconcile(values,self.receipts,self.markers)

    def test_chronology_actor_and_legacy_basis(self):
        for update in ({"recorder_tenant":"beta"},{"recorded_by":3},{"version_sha256":"b"*64}):
            with self.assertRaises(ValueError):
                mr.observations(self.source,[dict(self.rows[0],**update),self.rows[1]],self.anchors)
        with self.assertRaises(ValueError):
            mr.completed(self.values[0],self.markers[0],"legacy_audit_reconciled")
        legacy=mr.completed(self.values[0],dict(self.markers[0],event=mr.LEGACY,actor_id=None),"legacy_audit_reconciled")
        self.assertEqual(legacy["basis"],"legacy_audit_reconciled")
