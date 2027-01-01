"""Synthetic referral API integration; never a real referral or clinical result."""
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine,text

from dev_portal import init_portal_schema,install_dev_portal,create_dev_user
from dev_referrals import init_referral_schema,install_referrals


class ReferralTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='raphael-referral-')
        self.addCleanup(self.tmp.cleanup)
        self.engine=create_engine('sqlite:///'+self.tmp.name+'/synthetic.db')
        self.addCleanup(self.engine.dispose)
        flag=patch.dict(os.environ,{'RAPHAEL_DEV_SYNTHETIC_ONLY':'1','RAPHAEL_DEV_PORTAL':'1'})
        flag.start();self.addCleanup(flag.stop)
        init_portal_schema(self.engine);init_referral_schema(self.engine)
        self.password='Synthetic-test-referral-password'
        self.users={}
        for tenant,name,role in [('one','sender','clinician'),('one','receiver','clinician'),
                ('one','bystander','clinician'),('one','patient','patient'),
                ('one','admin','org_admin'),('two','foreign','clinician')]:
            self.users[name]=create_dev_user(self.engine,tenant,name,self.password,role)['id']
        self.app=FastAPI()
        ctx=install_dev_portal(self.app,self.engine);install_referrals(self.app,ctx)
        self.client=TestClient(self.app);self.addCleanup(self.client.close)
        self.login('sender')
        result=self.client.post('/api/dev/patients',json={'name':'Synthetic referral patient',
                    'patient_username':'patient'})
        self.assertEqual(result.status_code,200,result.text);self.patient=result.json()['id']
        self.path='/api/dev/referrals'
        self.chart=f'/api/dev/patients/{self.patient}'
        self.payload={'patient_id':self.patient,'recipient_id':self.users['receiver'],
                      'request_id':'synthetic_request_0001','specialty':'Synthetic consultation',
                      'reason':'Fixture referral discussion; not a clinical referral.'}

    def login(self,name,tenant='one',client=None):
        target=client if client is not None else self.client
        result=target.post('/api/dev/login',json={'tenant':tenant,'username':name,'password':self.password})
        self.assertEqual(result.status_code,200,result.text)

    def grant(self,recipient='receiver'):
        self.login('patient')
        result=self.client.post(self.chart+'/chart-access',json={'clinician_username':recipient,
                'expires_in_minutes':60,'purpose':'Synthetic fixture consultation','authorize_full_chart':True})
        self.assertEqual(result.status_code,200,result.text)
        self.login('sender')

    def create(self):
        self.grant()
        result=self.client.post(self.path,json=self.payload)
        self.assertEqual(result.status_code,201,result.text)
        return result.json()['id']

    def transition(self,identifier,action,version,note=None,client=None):
        target=client if client is not None else self.client
        return target.post(f'{self.path}/{identifier}/transition',
                           json={'action':action,'expected_version':version,'note':note})

    def test_full_internal_workflow_and_idempotence(self):
        self.assertEqual(self.client.get(f'{self.path}/eligible-clinicians/{self.patient}').json(),[])
        self.assertEqual(self.client.post(self.path,json=self.payload).status_code,404)
        identifier=self.create()
        self.assertEqual(self.client.get(f'{self.path}/eligible-clinicians/{self.patient}').json(),
                         [{'id':self.users['receiver'],'username':'receiver'}])
        repeated=self.client.post(self.path,json=self.payload)
        self.assertEqual(repeated.status_code,200,repeated.text)
        self.assertEqual(repeated.json()['id'],identifier)
        self.assertEqual(self.client.post(self.path,json=dict(self.payload,specialty='Different')).status_code,409)
        self.assertEqual(self.client.get(self.path).json()['items'][0]['direction'],'outgoing')
        self.assertEqual(self.transition(identifier,'accept',1).status_code,403)
        self.login('receiver')
        listing=self.client.get(self.path).json()['items']
        self.assertEqual(len(listing),1);self.assertEqual(listing[0]['direction'],'incoming')
        self.assertNotIn('reason',listing[0])
        self.assertEqual(self.transition(identifier,'complete',1,'Premature').status_code,409)
        accepted=self.transition(identifier,'accept',1)
        self.assertEqual(accepted.status_code,200,accepted.text)
        self.assertEqual(accepted.json()['status'],'accepted')
        self.assertEqual(self.transition(identifier,'complete',1,'Stale').status_code,409)
        completed=self.transition(identifier,'complete',2,'Manually submitted synthetic consultation result.')
        self.assertEqual(completed.status_code,200,completed.text)
        self.assertFalse(completed.json()['external_delivery_confirmed'])
        self.assertEqual(completed.json()['clinical_publication_status'],'not_published_to_chart')
        self.assertEqual(self.transition(identifier,'complete',3,'Cannot replace').status_code,409)
        self.login('sender')
        detail=self.client.get(f'{self.path}/{identifier}').json()
        self.assertEqual(detail['status'],'completed')
        self.assertEqual(detail['result'],'Manually submitted synthetic consultation result.')
        self.assertEqual([e['action'] for e in detail['events']],['create','accept','complete'])
        self.assertEqual([e['version'] for e in detail['events']],[1,2,3])
        self.assertEqual(self.client.get(self.chart+'/notes').json(),[])
        self.assertEqual(self.transition(identifier,'cancel',3,'Terminal').status_code,409)
        with self.engine.connect() as c:
            events=c.execute(text("SELECT event FROM dev_audit WHERE resource_type='referral' AND resource_id=:id"),
                {'id':identifier}).scalars().all()
            self.assertTrue({'referral_create','referral_accept','referral_complete'}<=set(events))
        init_referral_schema(self.engine)
        self.assertEqual(self.client.get(f'{self.path}/{identifier}').json()['result'],detail['result'])

    def test_participant_scope_and_live_revocation(self):
        identifier=self.create()
        self.grant('bystander')
        self.login('bystander')
        self.assertEqual(self.client.get(self.path).json()['items'],[])
        self.assertEqual(self.client.get(f'{self.path}/{identifier}').status_code,404)
        self.login('foreign','two')
        self.assertEqual(self.client.get(self.path).json()['items'],[])
        self.assertEqual(self.client.get(f'{self.path}/{identifier}').status_code,404)
        for name in ('patient','admin'):
            self.login(name)
            self.assertEqual(self.client.get(self.path).status_code,403)
            self.assertEqual(self.client.get(f'{self.path}/{identifier}').status_code,403)
        self.login('receiver')
        self.assertEqual(self.client.get(f'{self.path}/{identifier}').status_code,200)
        self.login('patient')
        self.client.post(self.chart+'/chart-access/'+str(self.users['receiver'])+'/revoke',json={}).raise_for_status()
        self.login('receiver')
        self.assertEqual(self.client.get(self.path).json()['items'],[])
        self.assertEqual(self.client.get(f'{self.path}/{identifier}').status_code,404)
        self.assertEqual(self.transition(identifier,'accept',1).status_code,404)
        self.login('sender')
        self.assertEqual(self.client.post(self.path,json=dict(self.payload,request_id='synthetic_request_0002')).status_code,404)
        self.assertEqual(self.transition(identifier,'cancel',1,'Recipient chart access revoked.').status_code,200)

    def test_recipient_selection_validation_origin_and_expiry(self):
        self.grant()
        for recipient in ('sender','patient','admin','foreign','bystander'):
            result=self.client.post(self.path,json=dict(self.payload,recipient_id=self.users[recipient]))
            self.assertIn(result.status_code,(404,422),result.text)
        self.assertEqual(self.client.post(self.path,json=dict(self.payload,unknown='field')).status_code,422)
        self.assertEqual(self.client.post(self.path,json=dict(self.payload,reason=' ')).status_code,422)
        self.assertEqual(self.client.post(self.path,json=self.payload,headers={'Origin':'https://example.org'}).status_code,403)
        identifier=self.client.post(self.path,json=self.payload).json()['id']
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_chart_access_decisions SET expires_at='2000-01-01T00:00:00+00:00' WHERE clinician_id=:u"),
                      {'u':self.users['receiver']})
        self.login('receiver')
        self.assertEqual(self.client.get(f'{self.path}/{identifier}').status_code,404)

    def test_decline_and_cancel_require_actor_and_reason(self):
        identifier=self.create()
        self.assertEqual(self.transition(identifier,'decline',1,'Wrong participant').status_code,403)
        self.login('receiver')
        self.assertEqual(self.transition(identifier,'cancel',1,'Wrong participant').status_code,403)
        self.assertEqual(self.transition(identifier,'decline',1).status_code,422)
        self.assertEqual(self.transition(identifier,'decline',1,'Synthetic clinic unavailable.').status_code,200)
        self.assertEqual(self.transition(identifier,'accept',2).status_code,409)
        self.login('sender')
        self.assertEqual(self.client.get(f'{self.path}/{identifier}').json()['events'][-1]['note'],
                         'Synthetic clinic unavailable.')

    def test_version_conflict_in_concurrent_actions_and_paging(self):
        identifier=self.create()
        sender=TestClient(self.app);receiver=TestClient(self.app)
        self.addCleanup(sender.close);self.addCleanup(receiver.close)
        self.login('sender',client=sender);self.login('receiver',client=receiver)
        with ThreadPoolExecutor(max_workers=2) as pool:
            a=pool.submit(self.transition,identifier,'cancel',1,'Synthetic cancellation',sender)
            b=pool.submit(self.transition,identifier,'accept',1,None,receiver)
            self.assertEqual(sorted([a.result().status_code,b.result().status_code]),[200,409])
        self.login('sender')
        self.client.post(self.path,json=dict(self.payload,request_id='synthetic_request_0002')).raise_for_status()
        first=self.client.get(self.path,params={'limit':1}).json()
        second=self.client.get(self.path,params={'limit':1,'before_id':first['next_before_id']}).json()
        self.assertNotEqual(first['items'][0]['id'],second['items'][0]['id'])

    def test_exact_session_revocation_at_transaction_boundary(self):
        identifier=self.create()
        with patch('dev_referrals.session_active',return_value=False):
            for path in (self.path,self.path+f'/{identifier}',
                         self.path+f'/eligible-clinicians/{self.patient}'):
                self.assertEqual(self.client.get(path).status_code,401,path)
            self.assertEqual(self.client.post(self.path,json=dict(self.payload,request_id='synthetic_request_0002')).status_code,401)
            self.assertEqual(self.transition(identifier,'cancel',1,'Synthetic cancellation').status_code,401)
        detail=self.client.get(f'{self.path}/{identifier}').json()
        self.assertEqual(detail['status'],'pending')
        self.assertEqual([e['action'] for e in detail['events']],['create'])
        self.assertEqual(len(self.client.get(self.path).json()['items']),1)

    def test_schema_rejects_non_synthetic_configuration(self):
        with patch.dict(os.environ,{'RAPHAEL_DEV_SYNTHETIC_ONLY':'0'}):
            with self.assertRaises(RuntimeError):init_referral_schema(self.engine)

    def test_runtime_component_stamps_and_candidate_boundary(self):
        from dev_runtime import migrate,schema_status
        from release_policy import ReleasePolicy,install_release_policy
        from starlette.staticfiles import StaticFiles
        identifier=self.create()
        migrate(self.engine);migrate(self.engine)
        stamps=schema_status(self.engine)
        self.assertTrue(stamps['ready']);self.assertEqual(stamps['components']['referrals'],1)
        self.assertEqual(self.client.get(f'{self.path}/{identifier}').status_code,200)
        app=FastAPI()
        ctx=install_dev_portal(app,self.engine);install_referrals(app,ctx)
        app.mount('/static',StaticFiles(directory='static'),name='static')
        install_release_policy(app,ctx,ReleasePolicy('consumer_candidate'))
        candidate=TestClient(app);self.addCleanup(candidate.close);self.login('patient',client=candidate)
        for path in (self.path,self.path+f'/{identifier}',self.path+f'/eligible-clinicians/{self.patient}',
                     '/static/referrals.html','/static/referrals.js','/static/referrals.css'):
            self.assertEqual(candidate.get(path).status_code,403,path)
        self.assertEqual(candidate.post(self.path,json=self.payload).status_code,403)
        self.assertEqual(candidate.post(self.path+f'/{identifier}/transition',
                                        json={'action':'accept','expected_version':1}).status_code,403)
