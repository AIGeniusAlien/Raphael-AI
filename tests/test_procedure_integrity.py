"""Pure synthetic immutable template and pathway consistency checks."""
import hashlib
import unittest

from pubmed.procedure_integrity import canonical, verified_template, verified_run, bound_snapshot


def fixture():
    body = {"slug":"synthetic_fixture","title":"Synthetic fixture","specialty":"Synthetic",
            "source_id":3,"source_version_sha256":"a"*64,"sections":{"synthetic":"fixture"},
            "steps":[{"key":"marker","assignee":"clinician","phase":"safety","instruction":"Synthetic marker."}]}
    raw = canonical(body)
    row = {**body,"id":9,"version":1,"content":raw,"content_sha256":hashlib.sha256(raw.encode()).hexdigest(),
           "status":"approved","source_url":"https://example.org/fixture","source_title":"Synthetic",
           "license_declaration":"Test owned fixture","reviewed_by":1,"reviewed_at":"2027-01-01T00:00:00Z"}
    template = dict(row,content=verified_template(row))
    step = {"marker":{"status":"pending","note":"","actor_id":None,"updated_at":None}}
    run = {"template_id":9,"snapshot":canonical(bound_snapshot(template)),"steps":canonical(step)}
    return row,template,run


class ProcedureIntegrityTests(unittest.TestCase):
    def test_template_hash_and_exact_row_binding(self):
        row,template,_=fixture()
        self.assertEqual(verified_template(row),template["content"])
        for changes in ({"title":"Edited"},{"source_id":4},{"content_sha256":"0"*64},
                        {"content":row["content"]+" "},{"content":"[]"}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                verified_template({**row,**changes})
        changed={**template["content"],"title":"Altered"}
        raw=canonical(changed)
        with self.assertRaises(ValueError):
            verified_template({**row,"content":raw,"content_sha256":hashlib.sha256(raw.encode()).hexdigest()})

    def test_run_snapshot_and_steps_bound_to_template(self):
        _,template,run=fixture()
        snapshot,steps=verified_run(run,template)
        self.assertEqual(snapshot,bound_snapshot(template))
        self.assertEqual(steps["marker"]["status"],"pending")
        for changes in ({"template_id":10},{"snapshot":canonical({**snapshot,"source_id":4})},
                        {"snapshot":canonical({**snapshot,"reviewed_by":2})},
                        {"snapshot":canonical({**snapshot,"content":{**snapshot["content"],"steps":[]}})},
                        {"steps":canonical({})},{"steps":canonical({"marker":{**steps["marker"],"status":"invalid"}})}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                verified_run({**run,**changes},template)
        # Withdrawal changes last reviewer but never rewrites historical approved snapshot.
        self.assertEqual(verified_run(run,{**template,"status":"revoked","reviewed_by":2})[0],snapshot)
