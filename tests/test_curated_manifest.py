"""Pure receipt protocol tests: no remote services, clinical data or credentials."""
import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import curated_manifest as cm


class ManifestTests(unittest.TestCase):
    def setUp(self):
        directory=tempfile.TemporaryDirectory(prefix='raphael-manifest-protocol-')
        self.addCleanup(directory.cleanup)
        self.directory=Path(directory.name)
        flags=patch.dict(os.environ,{cm.PATH_ENV:'',cm.PIN_ENV:''})
        flags.start();self.addCleanup(flags.stop)

    def payload(self,label,ordinal=0):
        sha=cm.digest(label)
        chunk=cm.digest([label,ordinal])
        row={key:'synthetic '+key for key in cm.SOURCE_FIELDS}
        row.update(url='https://example.org/'+label,doc_id=sha,source_version=sha,
                   content_sha256=sha,license_policy_sha256=sha,ordinal=ordinal,
                   chunk_id=chunk,source_html_sha256=sha,retrieved_at='2024-01-01T00:00:00+00:00',
                   text='Synthetic fixture, not clinical evidence.')
        return row

    def snap(self,*payloads,collection='synthetic-collection'):
        return cm.snapshot({p['chunk_id']:p for p in payloads},collection=collection,
                           corpus='synthetic-corpus',embedding_model='synthetic-encoder',dimensions=384)

    def approve(self,proposal,current,previous=None,attested=True):
        return cm.approve(proposal,cm.digest(proposal),current,previous,
                          reviewer='Synthetic operator',attested=attested)

    def test_snapshot_is_order_independent_and_binds_exact_payload_without_body(self):
        a,b=self.payload('test',0),self.payload('test',1)
        first=self.snap(a,b)
        self.assertEqual(first,self.snap(b,a))
        self.assertNotIn('text',first['sources'][0]['chunks'][0])
        self.assertEqual(first['sources'][0]['chunks'][0]['payload_sha256'],cm.digest(a))
        b['text']='Changed synthetic body'
        self.assertNotEqual(first,self.snap(a,b))

    def test_proposal_lists_add_remove_change_and_unchanged_with_bound_predecessor(self):
        old=self.snap(self.payload('removed'),self.payload('changed'),self.payload('unchanged'))
        initial=cm.proposal(old)
        prior=self.approve(initial,old)
        changed=self.payload('changed');changed['title']='Changed synthetic title'
        new=self.snap(changed,self.payload('unchanged'),self.payload('added'))
        proposed=cm.proposal(new,prior)
        self.assertEqual(proposed['previous_receipt_sha256'],cm.digest(prior))
        self.assertEqual(proposed['changes'],{name:['https://example.org/'+name] for name in ('added','removed','changed','unchanged')})
        receipt=self.approve(proposed,new,prior)
        cm.require_snapshot(new,receipt)
        with self.assertRaises(ValueError):cm.require_snapshot(old,receipt)

    def test_approval_requires_exact_proposal_digest_current_snapshot_and_attestation(self):
        snap=self.snap(self.payload('a'));candidate=cm.proposal(snap)
        for hash_value,current,attested in [('0'*64,snap,True),(cm.digest(candidate),self.snap(),True),(cm.digest(candidate),snap,False)]:
            with self.subTest(hash=hash_value,attested=attested),self.assertRaises(ValueError):
                cm.approve(candidate,hash_value,current,None,reviewer='Synthetic operator',attested=attested)
        self.assertEqual(self.approve(candidate,snap)['attestation'],cm.ATTESTATION)

    def test_changed_predecessor_and_collection_identity_are_rejected(self):
        snap=self.snap(self.payload('a'));prior=self.approve(cm.proposal(snap),snap)
        next_snapshot=self.snap(self.payload('b'))
        candidate=cm.proposal(next_snapshot,prior)
        with self.assertRaises(ValueError):self.approve(candidate,next_snapshot,None)
        with self.assertRaises(ValueError):cm.proposal(self.snap(collection='another'),prior)

    def test_receipt_requires_independent_pin_and_is_not_overwritten(self):
        snap=self.snap(self.payload('a'));receipt=self.approve(cm.proposal(snap),snap)
        path=self.directory/'reviewed.json';cm.write_new(path,receipt)
        pin=cm.digest(receipt)
        with self.assertRaises(FileExistsError):cm.write_new(path,{'new':'synthetic'})
        self.assertEqual(cm.read_file(path),receipt)
        self.assertIsNone(cm.configured_receipt(required=False))
        with self.assertRaises(ValueError):cm.configured_receipt()
        with patch.dict(os.environ,{cm.PATH_ENV:str(path),cm.PIN_ENV:pin}):
            self.assertEqual(cm.configured_receipt(),receipt)
            revised=copy.deepcopy(receipt);revised['reviewer']='Changed synthetic operator'
            path.write_bytes(cm.canonical(revised))
            with self.assertRaises(ValueError):cm.configured_receipt()

    def test_duplicate_json_invalid_schema_and_symlink_are_rejected(self):
        path=self.directory/'invalid.json';path.write_text('{"duplicate":1,"duplicate":2}')
        with self.assertRaises(ValueError):cm.read_file(path)
        path.write_text('{"invalid":NaN}')
        with self.assertRaises(ValueError):cm.read_file(path)
        snap=self.snap(self.payload('a'));receipt=self.approve(cm.proposal(snap),snap)
        altered=copy.deepcopy(receipt);altered['proposal']['snapshot']['sources'][0]['title']='Forged title'
        with self.assertRaises(ValueError):cm.validate_receipt(altered)
        path.write_bytes(cm.canonical(receipt))
        if hasattr(os,'O_NOFOLLOW'):
            link=self.directory/'link.json';link.symlink_to(path)
            with self.assertRaises(ValueError):cm.read_file(link)

    def test_empty_inventory_requires_approved_empty_snapshot_not_missing_documents(self):
        old=self.snap(self.payload('a'));prior=self.approve(cm.proposal(old),old)
        empty=self.snap()
        with self.assertRaises(ValueError):cm.require_snapshot(empty,prior)
        candidate=cm.proposal(empty,prior)
        self.assertEqual(candidate['changes']['removed'],['https://example.org/a'])
        cm.require_snapshot(empty,self.approve(candidate,empty,prior))

    def test_bounded_schema_rejects_duplicate_chunks_ordinals_and_oversized_file(self):
        payload=self.payload('a')
        with self.assertRaises(ValueError):self.snap(dict(payload,ordinal=3))
        snap=self.snap(payload);snap['sources'][0]['chunks'].append(dict(snap['sources'][0]['chunks'][0],ordinal=1))
        with self.assertRaises(ValueError):cm.validate_snapshot(snap)
        path=self.directory/'too-large.json'
        with patch.object(cm,'MAX_BYTES',10):
            path.write_bytes(b' '*11)
            with self.assertRaises(ValueError):cm.read_file(path)
            with self.assertRaises(ValueError):cm.canonical({'long':'synthetic content'})
