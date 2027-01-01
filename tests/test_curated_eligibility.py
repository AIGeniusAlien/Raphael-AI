"""Exact Qdrant payload integrity and role boundaries using only local synthetic records."""
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from sqlalchemy import text

import curated_evidence as ce
import curated_manifest as manifest
from tests.curated_manifest_fixture import reset_manifest, review_manifest
from dev_patient_ai import public_evidence
import test_retrieval_eligibility_api as role_fixture
import test_assessment_dispatch as assessment_fixture
from test_recovery import main


class LocalCurated:
    def setup_curated(self, *, count=1, length=6):
        reset_manifest(self)
        directory=tempfile.TemporaryDirectory(prefix='raphael-curated-boundary-')
        self.addCleanup(directory.cleanup)
        self.factory=lambda:QdrantClient(path=directory.name)
        self.encoder=patch.object(ce,'encode',side_effect=lambda texts:np.ones((len(texts),ce.DIMENSIONS),dtype=np.float32))
        self.encoder_mock=self.encoder.start();self.addCleanup(self.encoder.stop)
        client=patch.object(ce,'client',side_effect=self.factory)
        client.start();self.addCleanup(client.stop)
        self.sources=[self.curated_source(url,length=length) for url in ce.URLS[:count]]
        ce.ingest(self.sources)
        review_manifest(self)
        self.hits=ce.search('violet calibrator')
        self.assertTrue(self.hits)

    def curated_source(self,url,*,length=6,marker='Violet calibrator'):
        body=(marker+' synthetic nonclinical educational fixture. ')*length
        return ce.parse_source(url,'<h1>Synthetic fixture</h1><time datetime="2024-01-01"></time><div class="cdc-dfe-body"><p>'+body+'</p></div>',ce.digest('synthetic policy'))

    def points(self):
        c=self.factory()
        try:return ce.inventory(c)
        finally:c.close()

    def update(self,identifier,**changes):
        c=self.factory()
        try:c.set_payload(ce.collection(),payload=changes,points=[identifier],wait=True)
        finally:c.close()

    def withdraw(self,url=None):
        return ce.withdraw_source(url or self.sources[0]['url'],'Synthetic operator safety review')


class CuratedIntegrityTests(LocalCurated,unittest.TestCase):
    def setUp(self):self.setup_curated(length=60)

    def assert_blocked(self):
        self.encoder_mock.reset_mock()
        with self.assertRaises(ValueError):ce.search('unmatching query',top_k=1)
        self.encoder_mock.assert_not_called()
        with self.assertRaises(ValueError):ce.citation(self.hits[0]['chunk_id'])
        with self.assertRaises(ValueError):ce.coverage_status()
        with self.assertRaises(ValueError):ce.verify_current_evidence(self.hits)

    def test_entire_reviewed_document_missing_blocks_with_healthy_remaining_inventory(self):
        second=self.curated_source(ce.URLS[1])
        ce.ingest([second]);review_manifest(self)
        points=self.points()
        removed=[p.id for p in points if p.payload['url']==self.sources[0]['url']]
        c=self.factory()
        try:c.delete(ce.collection(),points_selector=qm.PointIdsList(points=removed),wait=True)
        finally:c.close()
        self.assertTrue(ce.eligible_payloads(self.points()))
        self.assert_blocked()
        candidate=ce.manifest_candidate()
        self.assertEqual(candidate['changes']['removed'],[self.sources[0]['url']])
        self.assertEqual(candidate['changes']['unchanged'],[second['url']])
        self.assert_blocked()  # preparing never activates the proposal

    def test_structurally_valid_unreviewed_addition_blocks_until_explicit_review(self):
        second=self.curated_source(ce.URLS[1])
        ce.ingest([second])
        self.assert_blocked()
        candidate,pin,receipt=review_manifest(self)
        self.assertEqual(candidate['changes']['added'],[second['url']])
        self.assertEqual(ce.coverage_status()['reviewed_manifest_sha256'],pin)
        self.assertTrue(ce.search('violet calibrator'))
        self.assertTrue(receipt.is_file())

    def test_consistently_changed_metadata_with_same_content_hash_is_detected(self):
        for point in self.points():
            self.update(point.id,title='Different synthetic title')
        self.assertTrue(ce.eligible_payloads(self.points()))
        self.assert_blocked()

    def test_stale_proposal_cannot_create_receipt_or_change_configured_pin(self):
        candidate=ce.manifest_candidate()
        prior=os.environ[manifest.PIN_ENV]
        ce.ingest([self.curated_source(ce.URLS[1])])
        output=self.manifest_dir/'must-not-exist.json'
        with self.assertRaises(ValueError):
            ce.approve_manifest(candidate,manifest.digest(candidate),reviewer='Synthetic test operator',
                                attested=True,output=output)
        self.assertFalse(output.exists())
        self.assertEqual(os.environ[manifest.PIN_ENV],prior)

    def test_missing_or_wrong_pin_never_connects_to_qdrant_or_embeddings(self):
        for changes in ({manifest.PATH_ENV:'',manifest.PIN_ENV:''},{manifest.PIN_ENV:'0'*64}):
            with self.subTest(changes=changes),patch.dict(os.environ,changes),patch.object(ce,'client') as client:
                self.encoder_mock.reset_mock()
                with self.assertRaises(ValueError):ce.search('violet calibrator')
                with self.assertRaises(ValueError):ce.coverage_status()
                with self.assertRaises(ValueError):ce.verify_current_evidence(self.hits)
                with self.assertRaises(ValueError):ce.citation(self.hits[0]['chunk_id'])
                client.assert_not_called();self.encoder_mock.assert_not_called()

    def test_corrupted_excerpt_fails_whole_version_before_embedding(self):
        point=self.points()[0]
        self.update(point.id,text='Tampered synthetic body')
        self.assert_blocked()

    def test_missing_final_chunk_fails_even_with_healthy_first_excerpt(self):
        point=max(self.points(),key=lambda p:p.payload['ordinal'])
        c=self.factory()
        try:c.delete(ce.collection(),points_selector=qm.PointIdsList(points=[point.id]),wait=True)
        finally:c.close()
        self.assert_blocked()

    def test_mixed_active_versions_fail_even_if_both_have_valid_ids(self):
        old=self.points()[0]
        revised=self.curated_source(self.sources[0]['url'],length=60,marker='Violet calibrator revised')
        ce.ingest([revised])
        self.update(old.id,is_current=True,ingestion_state='published')
        self.assert_blocked()

    def test_rights_scope_or_state_tamper_fails_closed(self):
        point=self.points()[0]
        original=point.payload
        for changes in ({'license_url':'https://example.org/unauthorized'},
                        {'population':'pediatric'},{'ingestion_state':'staged'},
                        {'source_version':'0'*64},{'source_html_sha256':'bad'}):
            with self.subTest(changes=changes):
                self.update(point.id,**changes)
                self.assert_blocked()
                self.update(point.id,**{key:original[key] for key in changes})
        self.assertTrue(ce.search('violet calibrator'))

    def test_unknown_payload_field_is_not_exposed(self):
        point=self.points()[0]
        self.update(point.id,unexpected_private='Synthetic unreviewed payload field')
        self.assert_blocked()

    def test_current_snapshot_and_patient_projection_require_exact_payload(self):
        self.encoder_mock.reset_mock()
        ce.verify_current_evidence(self.hits)
        public=[public_evidence(h) for h in self.hits]
        ce.verify_current_evidence(public,patient=True)
        self.encoder_mock.assert_not_called()
        for field,value in [('text','Tampered synthetic text'),('content_sha256','0'*64),
                            ('license_url','https://example.org/forged')]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                ce.verify_current_evidence([dict(public[0],**{field:value})],patient=True)
        with self.assertRaises(ValueError):ce.verify_current_evidence([dict(public[0],unexpected_private='Synthetic')],patient=True)
        self.withdraw()
        with self.assertRaises(ValueError):ce.verify_current_evidence(self.hits)
        with self.assertRaises(ValueError):ce.verify_current_evidence(public,patient=True)
        self.assert_blocked()
        review_manifest(self)
        self.assertIsNone(ce.citation(self.hits[0]['chunk_id']))
        self.assertEqual(ce.search('violet calibrator'),[])

    def test_search_hit_not_equal_to_inventory_blocks_before_rerank(self):
        point=self.points()[0]
        c=self.factory()
        try:
            forged=SimpleNamespace(id=point.id,payload=dict(point.payload,text='Forged synthetic excerpt'),score=.9)
            with patch.object(ce,'client',return_value=c),patch.object(c,'close'),patch.object(c,'search',return_value=[forged]):
                with self.assertRaisesRegex(ValueError,'differs from verified inventory'):
                    ce.search('violet calibrator')
        finally:c.close()

    def test_repeated_inventory_page_fails_boundedly(self):
        point=self.points()[0]
        mock=SimpleNamespace(count=lambda *_,**__:SimpleNamespace(count=2),
                             scroll=lambda **_:([point],point.id))
        with self.assertRaisesRegex(ValueError,'repeated a point'):ce.inventory(mock)

    def test_withdrawal_flag_cannot_be_bypassed_by_reactivation(self):
        self.withdraw()
        point=self.points()[0]
        self.update(point.id,is_current=True,ingestion_state='published')
        self.assert_blocked()


class CuratedRoleTests(LocalCurated,unittest.TestCase):
    login=role_fixture.RetrievalRoleIntegrationTests.login
    paths=role_fixture.RetrievalRoleIntegrationTests.paths
    ask=role_fixture.RetrievalRoleIntegrationTests.ask
    assert_eligibility_failure=role_fixture.RetrievalRoleIntegrationTests.assert_eligibility_failure

    def setUp(self):
        role_fixture.RetrievalRoleIntegrationTests.setUp(self)
        self.setup_curated()
        flags=patch.dict(os.environ,{'RAPHAEL_STREAM_EVIDENCE_BACKEND':'qdrant'})
        flags.start();self.addCleanup(flags.stop)
        self.chunk_id=self.hits[0]['chunk_id']

    def test_entire_document_deletion_after_retrieval_blocks_both_role_providers(self):
        # Recreate two separate reviewed sources for each role, so actual
        # retrieval can succeed before the last reviewed document disappears.
        original=ce.search
        for i,(role,path) in enumerate(self.paths()):
            if i:
                new=self.curated_source(ce.URLS[0],marker='Violet calibrator renewed')
                ce.ingest([new]);review_manifest(self)
                self.chunk_id=ce.search('violet calibrator')[0]['chunk_id']
            self.login(role)
            def retrieve(*args,**kwargs):
                result=original(*args,**kwargs)
                self.assertTrue(result)
                c=self.factory()
                try:c.delete(ce.collection(),points_selector=qm.PointIdsList(points=[p.id for p in ce.inventory(c)]),wait=True)
                finally:c.close()
                return result
            with patch.object(ce,'search',side_effect=retrieve):
                self.assert_eligibility_failure(self.ask(path),path)
        self.assertEqual(self.calls,[])

    def test_both_role_routes_use_verified_current_qdrant(self):
        for role,path in self.paths():
            self.login(role)
            response=self.ask(path)
            self.assertIn('event: complete',response.text)
            self.assertEqual(self.client.get(path).json()['messages'][-1]['status'],'complete')
        self.assertEqual([role for role,_ in self.calls],['clinician','patient'])

    def test_remote_checks_do_not_hold_local_write_lock(self):
        original=ce.verify_current_evidence
        checks=[]
        def verify(items,**kwargs):
            # A separate SQLite connection can acquire an immediate transaction
            # at every remote check; even completion holds no writer lock yet.
            with self.engine.begin() as connection:
                connection.exec_driver_sql("BEGIN IMMEDIATE")
                connection.execute(text("SELECT 1"))
            checks.append(kwargs.get('patient'))
            return original(items,**kwargs)
        with patch.object(ce,'verify_current_evidence',side_effect=verify),patch.dict(os.environ,{'RAPHAEL_VERIFY_CLAIMS':'1'}),patch('rag.claim_support.screen_claims',return_value={'status':'passed'}):
            for role,path in self.paths():
                self.login(role)
                self.assertIn('event: complete',self.ask(path).text)
        self.assertEqual(checks,[False,False,False,True,True,True])

    def test_clinician_revoked_after_retrieval_blocks_provider(self):
        original=ce.search
        def retrieve(*args,**kwargs):
            result=original(*args,**kwargs)
            self.withdraw()
            return result
        role,path=self.paths()[0];self.login(role)
        with patch.object(ce,'search',side_effect=retrieve):
            self.assert_eligibility_failure(self.ask(path),path)
        self.assertEqual(self.calls,[])

    def test_patient_revocation_after_retrieval_blocks_provider(self):
        original=ce.search
        def retrieve(*args,**kwargs):
            result=original(*args,**kwargs)
            self.withdraw()
            return result
        role,path=self.paths()[1];self.login(role)
        with patch.object(ce,'search',side_effect=retrieve):
            self.assert_eligibility_failure(self.ask(path),path)
        self.assertEqual(self.calls,[])

    def test_clinician_revocation_during_stream_blocks_claim_checker(self):
        self.after_provider=self.withdraw
        role,path=self.paths()[0];self.login(role)
        with patch.dict(os.environ,{'RAPHAEL_VERIFY_CLAIMS':'1'}),patch('rag.claim_support.screen_claims') as checker:
            self.assert_eligibility_failure(self.ask(path),path)
            checker.assert_not_called()
        self.assertEqual(len(self.calls),1)

    def test_patient_revocation_after_claim_check_blocks_completion(self):
        def checker(*args,**kwargs):
            self.withdraw()
            return {'status':'passed'}
        role,path=self.paths()[1];self.login(role)
        with patch.dict(os.environ,{'RAPHAEL_VERIFY_CLAIMS':'1'}),patch('rag.claim_support.screen_claims',side_effect=checker) as screen:
            self.assert_eligibility_failure(self.ask(path),path)
            screen.assert_called_once()

    def test_stale_history_blocks_both_roles_even_with_new_current_evidence(self):
        saved={}
        for role,path in self.paths():
            self.login(role);self.assertIn('event: complete',self.ask(path).text)
            saved[role]=self.client.get(path).json()['messages']
        ce.ingest([self.curated_source(self.sources[0]['url'],marker='Violet calibrator revised')])
        review_manifest(self)
        self.chunk_id=ce.search('violet calibrator')[0]['chunk_id']
        for role,path in self.paths():
            self.login(role);self.assert_eligibility_failure(self.ask(path),path)
            self.assertEqual(self.client.get(path).json()['messages'][:len(saved[role])],saved[role])
        self.assertEqual(len(self.calls),2)


class CuratedAssessmentTests(LocalCurated,unittest.TestCase):
    login=assessment_fixture.AssessmentDispatchTests.login
    source=assessment_fixture.AssessmentDispatchTests.source
    approve=assessment_fixture.AssessmentDispatchTests.approve
    search=assessment_fixture.AssessmentDispatchTests.search
    provider=assessment_fixture.AssessmentDispatchTests.provider
    ask=assessment_fixture.AssessmentDispatchTests.ask
    assert_no_provisional=assessment_fixture.AssessmentDispatchTests.assert_no_provisional

    def setUp(self):
        assessment_fixture.AssessmentDispatchTests.setUp(self)
        self.setup_curated(count=3)
        flags=patch.dict(os.environ,{'RAPHAEL_EVIDENCE_BACKEND':'qdrant'})
        flags.start();self.addCleanup(flags.stop)
        config=patch.object(main,'QDRANT_URL','https://qdrant.invalid')
        config.start();self.addCleanup(config.stop)
        self.draft['ranked_differential'][0]['citations']=[self.hits[0]['chunk_id']]

    def test_assessments_use_curated_result_not_legacy_vector_path(self):
        with patch.object(main,'retrieve_evidence') as legacy:
            for portal in (False,True):
                response=self.ask(portal)
                self.assertEqual(response.status_code,200,response.text)
                self.assertEqual({h['chunk_id'] for h in response.json()['evidence_used']},
                                 {h['chunk_id'] for h in self.hits})
            legacy.assert_not_called()
        self.assertEqual(len(self.calls),8)

    def test_revocation_after_draft_blocks_critic(self):
        self.after_call=lambda n:self.withdraw() if n==1 else None
        response=self.ask()
        self.assertEqual(response.status_code,409,response.text)
        self.assertEqual(len(self.calls),1)
        self.assert_no_provisional()

    def test_revocation_after_generator_blocks_persistence(self):
        self.after_generation=lambda result:self.withdraw()
        response=self.ask()
        self.assertEqual(response.status_code,409,response.text)
        self.assertEqual(len(self.calls),4)
        self.assert_no_provisional()
