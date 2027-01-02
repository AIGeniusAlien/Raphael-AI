"""Real Chromium local term review/retrieval/revocation;no medical/model claims."""
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import httpx
from playwright.sync_api import expect,sync_playwright
from sqlalchemy import create_engine,text
from dev_portal import init_portal_schema,create_dev_user
from dev_verify import isolated_environment

class TermsBrowserTests(unittest.TestCase):
    def test_reviewed_alias_search_coverage_and_source_revocation(self):
        with tempfile.TemporaryDirectory(prefix='raphael-terms-browser-') as directory:
            url='sqlite:///'+directory+'/synthetic.db';engine=create_engine(url);password=secrets.token_urlsafe(24)
            with patch.dict(os.environ,{'RAPHAEL_DEV_SYNTHETIC_ONLY':'1'}):
                init_portal_schema(engine);create_dev_user(engine,'synthetic','doctor',password,'clinician')
            engine.dispose()
            with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
            base=f'http://127.0.0.1:{port}';env=isolated_environment();env.update(DATABASE_URL=url,RAPHAEL_DEV_PORTAL='1',RAPHAEL_DEV_SYNTHETIC_ONLY='1',STATIC_PATH='static')
            with tempfile.TemporaryFile(mode='w+') as log:
                process=subprocess.Popen([sys.executable,'-m','uvicorn','main:app','--host','127.0.0.1','--port',str(port)],cwd=Path(__file__).resolve().parents[1],env=env,stdout=log,stderr=log,start_new_session=True)
                try:
                    with httpx.Client(base_url=base,trust_env=False) as client:
                        deadline=time.monotonic()+45
                        while True:
                            if process.poll() is not None or time.monotonic()>deadline:log.seek(0);self.fail(log.read())
                            try:
                                if client.get('/healthz').status_code==200:break
                            except httpx.TransportError:pass
                            time.sleep(.1)
                    with sync_playwright() as p:
                        browser=p.chromium.launch(executable_path=os.getenv('CHROMIUM_EXECUTABLE','/usr/bin/chromium'),headless=True,args=['--no-sandbox']);context=browser.new_context(base_url=base,viewport={'width':390,'height':844});page=context.new_page();errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
                        try:
                            self.assertEqual(context.request.post('/api/dev/login',data={'tenant':'synthetic','username':'doctor','password':password}).status,200)
                            response=context.request.post('/api/dev/knowledge/sources',data={'title':'Synthetic terminology source','url':'https://example.org/browser-terms','content':'Violet calibrator baseline fixture. This is nonclinical synthetic text, not medical evidence.','license_declaration':'Test-owned synthetic fixture only.','permission_attested':True,'org':'Synthetic fixture'})
                            self.assertEqual(response.status,200);source=response.json();self.assertEqual(context.request.post(f"/api/dev/knowledge/sources/{source['id']}/approve",data={}).status,200)
                            page.goto('/static/knowledge.html');expect(page.locator('#workspace')).to_be_visible();expect(page.locator('#term-source option')).to_have_count(2);expect(page.locator('#discovery-status')).to_contain_text('disabled');expect(page.locator('#discover')).to_be_disabled()
                            expect(page.locator('#scope-summary')).to_contain_text('0 of 128 fixed discovery topics')
                            expect(page.locator('#scope-summary')).to_contain_text('Manual excerpts: 1 approved')
                            page.locator('#scope-provider').select_option('clinvar')
                            page.locator('#scope-topic').select_option('brca2')
                            expect(page.locator('#scope-summary')).to_contain_text('0 approved, 0 pending')
                            page.locator('#scope-provider').select_option('clinicaltrials')
                            page.locator('#scope-topic').select_option('cardiology')
                            expect(page.locator('#scope-summary')).to_contain_text('0 approved, 0 pending')
                            page.locator('#scope-provider').select_option('clinvar')
                            page.locator('#scope-topic').select_option('hbb')
                            expect(page.locator('#scope-summary')).to_contain_text('0 approved, 0 pending')
                            expect(page.locator('#use-terms')).to_be_disabled()
                            page.locator('#query').fill('violet')
                            page.locator('#search-form button').click()
                            expect(page.locator('#results')).to_contain_text('No approved excerpt matched')
                            expect(page.locator('#status')).to_contain_text('original discovery query')
                            page.locator('#scope-provider').select_option('')
                            expect(page.locator('#use-terms')).to_be_enabled()
                            page.locator('#term-source').select_option(str(source['id']));page.locator('#term-canonical').fill('violet calibrator');page.locator('#term-aliases').fill('violetwand');page.locator('#term-specialty').fill('Synthetic calibration');page.locator('#term-form button').click();expect(page.locator('#terms')).to_contain_text('pending');expect(page.locator('#term-coverage')).to_contain_text('No active')
                            page.locator('#query').fill('violetwand');page.locator('#search-form button').click();expect(page.locator('#results')).to_contain_text('No approved excerpt matched')
                            page.locator('#terms input[type=checkbox]').check();page.get_by_role('button',name='Review term mapping',exact=True).click();expect(page.locator('#terms')).to_contain_text('active for opt-in search');expect(page.locator('#term-coverage')).to_contain_text('1 active terms')
                            expect(page.locator('#terms')).to_contain_text('Exact local review audit recorded')
                            # In this isolated synthetic database only, simulate a legacy
                            # deployment with the former unpinned audit shape.
                            with engine.begin() as connection:
                                changed=connection.execute(text("UPDATE dev_audit SET resource_type='medical_term' WHERE tenant='synthetic' AND event='review_medical_term'"))
                                self.assertEqual(changed.rowcount,1)
                            engine.dispose()
                            page.reload()
                            expect(page.locator('#terms')).to_contain_text('Legacy review lacks exact audit binding')
                            expect(page.locator('#term-coverage')).to_contain_text('integrity review required')
                            response=context.request.post('/api/dev/knowledge/search',data={'query':'violetwand','use_terms':True})
                            self.assertEqual(response.status,409)
                            page.locator('#terms input[type=checkbox]').check()
                            page.get_by_role('button',name='Re-review legacy mapping',exact=True).click()
                            expect(page.locator('#terms')).to_contain_text('Exact local review audit recorded')
                            expect(page.locator('#term-coverage')).to_contain_text('1 active terms')
                            page.locator('#query').fill('violetwand')
                            page.locator('#search-form button').click();expect(page.locator('#status')).to_contain_text('disabled');expect(page.locator('#results')).to_contain_text('No approved excerpt matched')
                            page.locator('#use-terms').check();page.locator('#search-form button').click();expect(page.locator('#status')).to_contain_text('expanded');expect(page.locator('#results')).to_contain_text('Synthetic terminology source')
                            page.get_by_role('button',name='Resolve stored citation and checksum').click();expect(page.locator('#citation')).to_contain_text('Violet calibrator')
                            output=Path(os.getenv('RAPHAEL_VISUAL_OUTPUT',directory));output.mkdir(parents=True,exist_ok=True)
                            for name,width,size in [('terms-mobile',390,16),('terms-enlarged',320,20),('terms-desktop',1280,16)]:
                                page.set_viewport_size({'width':width,'height':844});page.evaluate('(size)=>document.documentElement.style.fontSize=size+"px"',size)
                                self.assertTrue(page.evaluate('document.documentElement.scrollWidth <= innerWidth'),name);page.screenshot(path=str(output/(name+'.png')),full_page=True)
                            self.assertEqual(context.request.post(f"/api/dev/knowledge/sources/{source['id']}/revoke",data={}).status,200)
                            page.locator('#refresh').click();expect(page.locator('#terms')).to_contain_text('inactive for search');expect(page.locator('#term-coverage')).to_contain_text('No active')
                            page.locator('#search-form button').click();expect(page.locator('#results')).to_contain_text('No approved excerpt matched');expect(page.locator('#status')).to_contain_text('no_reviewed_alias_match')
                            # Exercise real Chromium rendering with synthetic registry metadata.
                            # The backend remains disabled; no public service is contacted.
                            catalog=context.request.get('/api/dev/knowledge/discovery/catalog').json()
                            catalog['enabled']=True
                            page.route('**/api/dev/knowledge/discovery/catalog',lambda route:route.fulfill(json=catalog))
                            calls=[]
                            def trial_fixture(route):
                                calls.append(route.request.post_data_json)
                                route.fulfill(json={'provider':'clinicaltrials','specialty':'gene_therapy',
                                    'retrieved_at':'2026-12-31T00:00:00Z','clinical_evidence':False,'indexed':False,
                                    'notice':'Synthetic registry metadata; not clinical evidence.','excluded':[],'receipt_ttl_seconds':900,
                                    'records':[{'id':'NCT00000001','title':'Synthetic registry candidate',
                                    'url':'https://clinicaltrials.gov/study/NCT00000001','overall_status_reported':'UNKNOWN',
                                    'last_update_post_date_reported':None,'has_results_reported':None,'metadata_sha256':'0'*64,'discovery_receipt':'a'*43}]})
                            page.route('**/api/dev/knowledge/discovery/clinicaltrials',trial_fixture)
                            page.reload();expect(page.locator('#discover')).to_be_enabled()
                            page.locator('#discovery-provider').select_option('clinicaltrials')
                            page.locator('#discovery-specialty').select_option('gene_therapy')
                            page.locator('#discover').click()
                            expect(page.locator('#discovery-results')).to_contain_text('Synthetic registry candidate')
                            expect(page.locator('#discovery-results')).to_contain_text('Unreviewed metadata candidate')
                            page.get_by_role('button',name='Bind metadata to authorized excerpt').click()
                            expect(page.locator('#intake-provenance')).to_contain_text('NCT00000001')
                            expect(page.locator('#url')).to_have_value('https://clinicaltrials.gov/study/NCT00000001')
                            expect(page.locator('#url')).not_to_be_editable()
                            expect(page.locator('#content')).to_have_value('')
                            expect(page.locator('#permission')).not_to_be_checked()
                            page.locator('#clear-provenance').click()
                            expect(page.locator('#url')).to_be_editable()
                            # Actual local packet staging, not intercepted registry calls.
                            page.set_viewport_size({'width':390,'height':844});page.evaluate('document.documentElement.style.fontSize="16px"')
                            page.locator('#source-form').evaluate('(form) => form.reset()')
                            for idx in (1,2):
                                page.locator('#title').fill(f'Synthetic packet browser {idx}')
                                page.locator('#url').fill(f'https://example.org/browser-packet-{idx}')
                                page.locator('#org').fill('Synthetic fixture')
                                page.locator('#license').fill('Test-owned synthetic fixture only.')
                                page.locator('#content').fill(f'Synthetic packet quartz marker {idx}. No medical evidence.')
                                page.locator('#permission').check()
                                page.locator('#packet-add').click()
                                expect(page.locator('#packet-count')).to_contain_text(f'{idx} of 12')
                            self.assertEqual(len(context.request.get('/api/dev/knowledge/sources').json()),1)
                            expect(page.locator('#packet-save')).to_be_disabled()
                            page.locator('#packet-confirm').check()
                            with page.expect_response(lambda r:r.url==base+'/api/dev/knowledge/source-packets' and r.request.method=='POST') as packet_response:
                                page.locator('#packet-save').click()
                            receipt=packet_response.value
                            self.assertEqual(receipt.status,200)
                            packet_record=receipt.json()
                            self.assertEqual(packet_record['intake_audit_status'],'exact_intake_audit_recorded')
                            results=packet_record['results']
                            self.assertEqual([(r['status'],r['deduplicated']) for r in results],[('pending',False),('pending',False)])
                            expect(page.locator('#packet-results')).to_contain_text('pending individual review')
                            expect(page.locator('#packet-count')).to_contain_text('No queued excerpts')
                            expect(page.locator('#status')).to_contain_text('2 new pending versions')
                            self.assertEqual(context.request.post('/api/dev/knowledge/search',data={'query':'quartz'}).json()['results'],[])
                            self.assertEqual(len(context.request.get('/api/dev/knowledge/sources').json()),3)
                            page.locator('#packet-results button').first.click()
                            expect(page.locator('#source-detail')).to_contain_text('Synthetic packet browser 1')
                            expect(page.locator('#source-detail')).to_contain_text('Exact local source intake audit recorded')
                            page.locator('#source-detail input[type=checkbox]').check()
                            with page.expect_response(lambda r:r.url==base+'/api/dev/knowledge/sources/'+str(results[0]['id'])+'/approve' and r.request.method=='POST') as pending_approval:
                                page.get_by_role('button',name='Approve this version for local retrieval').click()
                            self.assertEqual(pending_approval.value.status,200)
                            expect(page.locator('#status')).to_contain_text('Version explicitly reviewed')
                            expect(page.locator('#source-detail')).to_contain_text('Original local approval audit binds this exact receipt')
                            approved_hits=context.request.post('/api/dev/knowledge/search',data={'query':'quartz'}).json()['results']
                            self.assertEqual({hit['source_id'] for hit in approved_hits},{results[0]['id']})
                            self.assertEqual(context.request.get('/api/dev/knowledge/sources/'+str(results[1]['id'])).json()['status'],'pending')
                            # Reload and recover durable intake lineage, not the prior in-memory queue.
                            packet_id=packet_record['packet_id']
                            page.reload()
                            expect(page.locator('#workspace')).to_be_visible()
                            page.locator('#packet-history-refresh').click()
                            page.get_by_role('button',name=f'Inspect packet #{packet_id}').click()
                            expect(page.locator('#packet-history-detail')).to_contain_text('at intake: pending · current status: approved')
                            expect(page.locator('#packet-history-detail')).to_contain_text('at intake: pending · current status: pending')
                            expect(page.locator('#packet-history-detail')).to_contain_text(packet_record['manifest_sha256'])
                            expect(page.locator('#packet-history-detail')).to_contain_text('Exact local intake audit recorded')
                            page.locator('#packet-history-detail button').first.click()
                            expect(page.locator('#source-detail')).to_contain_text('Synthetic packet browser 1')

                            # A damaged local fixture must not leave old approved counts or
                            # silently broaden the explicitly selected scope.
                            expect(page.locator('#coverage')).to_contain_text('1 approved chunks')
                            page.locator('#query').fill('quartz')
                            page.locator('#search-form button').click()
                            expect(page.locator('#results')).to_contain_text('Synthetic packet browser 1')
                            page.get_by_role('button',name='Resolve stored citation and checksum').click()
                            expect(page.locator('#citation')).to_contain_text('quartz marker')
                            fixture_engine=create_engine(url)
                            try:
                                with fixture_engine.begin() as c:
                                    c.execute(text("UPDATE dev_evidence_fts SET body='altered synthetic index text'"))
                                # Even without a scope, do not return a misleading empty
                                # search or retain a prior hit when the index lost the match.
                                with page.expect_response(lambda r:r.url==base+'/api/dev/knowledge/search') as damaged_search:
                                    page.locator('#search-form button').click()
                                self.assertEqual(damaged_search.value.status,409)
                                expect(page.locator('#status')).to_contain_text('integrity review')
                                expect(page.locator('#results')).to_be_empty()
                                expect(page.locator('#citation')).to_be_empty()
                                page.locator('#scope-provider').select_option('clinicaltrials')
                                page.locator('#scope-topic').select_option('gene_therapy')
                                with page.expect_response(lambda r:r.url==base+'/api/dev/knowledge/discovery/inventory') as damaged_inventory:
                                    page.locator('#refresh').click()
                                self.assertEqual(damaged_inventory.value.status,409)
                                expect(page.locator('#coverage')).to_contain_text('no counts reported')
                                expect(page.locator('#scope-summary')).to_contain_text('inventory unavailable')
                                expect(page.locator('#scope-provider')).to_have_value('clinicaltrials')
                                expect(page.locator('#scope-topic')).to_have_value('gene_therapy')
                                expect(page.locator('#scope-topic')).to_be_disabled()
                                page.locator('#query').fill('quartz')
                                page.locator('#search-form button').click()
                                expect(page.locator('#status')).to_contain_text('no unscoped fallback')
                                # Restore only the ephemeral synthetic fixture's exact original index.
                                with fixture_engine.begin() as c:
                                    c.execute(text("UPDATE dev_evidence_fts SET body=(SELECT body FROM dev_evidence_chunks ch WHERE ch.chunk_id=dev_evidence_fts.chunk_id)"))
                                with page.expect_response(lambda r:r.url==base+'/api/dev/knowledge/discovery/inventory') as restored_inventory:
                                    page.locator('#refresh').click()
                                self.assertEqual(restored_inventory.value.status,200)
                                expect(page.locator('#coverage')).to_contain_text('1 approved chunks')
                                expect(page.locator('#scope-topic')).to_have_value('gene_therapy')
                                expect(page.locator('#scope-topic')).to_be_enabled()

                                # Reject a healthy pending excerpt through the actual UI,
                                # never by first granting retrieval eligibility.
                                pending_id=results[1]['id']
                                pending_row=page.locator('#sources article').filter(has_text='Synthetic packet browser 2')
                                pending_row.get_by_role('button',name='Read excerpt and review').click()
                                expect(page.locator('#source-detail')).to_contain_text('Synthetic packet browser 2')
                                with page.expect_response(lambda r:r.url==base+f'/api/dev/knowledge/sources/{pending_id}/revoke' and r.request.method=='POST') as withdrawn:
                                    page.get_by_role('button',name='Withdraw pending version',exact=True).click()
                                self.assertEqual(withdrawn.value.status,200)
                                expect(page.locator('#source-detail')).to_contain_text('revoked')
                                with fixture_engine.begin() as c:
                                    pin=c.execute(text("SELECT resource_type FROM dev_evidence_withdrawal_receipts WHERE source_id=:i"),{"i":pending_id}).scalar_one()
                                    self.assertTrue(pin.startswith('evidence_source_withdrawal:v2:'))
                                    c.execute(text("DELETE FROM dev_audit WHERE event='revoke_evidence_source' AND resource_id=:i"),{"i":pending_id})
                                    c.execute(text("UPDATE dev_evidence_sources SET status='pending' WHERE id=:i"),{"i":pending_id})
                                page.locator('#refresh').click()
                                expect(page.locator('#coverage')).to_contain_text('no counts reported')
                                pending_row.get_by_role('button',name='Read excerpt and review').click()
                                expect(page.locator('#source-detail')).to_contain_text('Stored source intake or withdrawal audit requires integrity review')
                                expect(page.get_by_role('button',name='Approve this version for local retrieval')).to_have_count(0)
                                with page.expect_response(lambda r:r.url==base+f'/api/dev/knowledge/sources/{pending_id}/revoke' and r.request.method=='POST') as safe_withdrawal:
                                    page.get_by_role('button',name='Withdraw pending version',exact=True).click()
                                self.assertEqual(safe_withdrawal.value.status,200)
                                expect(page.locator('#source-detail')).to_contain_text('revoked')
                                with fixture_engine.connect() as c:
                                    self.assertEqual(c.execute(text("SELECT resource_type FROM dev_evidence_withdrawal_receipts WHERE source_id=:i"),{"i":pending_id}).scalar_one(),pin)
                                    self.assertEqual(c.execute(text("SELECT count(*) FROM dev_audit WHERE event='revoke_evidence_source' AND resource_id=:i"),{"i":pending_id}).scalar(),0)
                            finally:fixture_engine.dispose()

                            self.assertEqual(calls,[{'specialty':'gene_therapy','limit':10}])
                            self.assertEqual(len(context.request.get('/api/dev/knowledge/sources').json()),3)
                            self.assertTrue(page.evaluate('document.documentElement.scrollWidth <= innerWidth'))
                            self.assertFalse(errors,errors)
                        finally:browser.close()
                finally:
                    os.killpg(process.pid,signal.SIGTERM)
                    try:process.wait(timeout=10)
                    except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=10)
