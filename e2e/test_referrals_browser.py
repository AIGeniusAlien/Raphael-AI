"""Real Chromium synthetic referral journey through the actual application."""
import os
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
from playwright.sync_api import sync_playwright,expect
from sqlalchemy import create_engine
from dev_portal import init_portal_schema,create_dev_user


class ReferralBrowserTests(unittest.TestCase):
    def test_patient_grant_internal_consultation_and_revoked_access(self):
        with tempfile.TemporaryDirectory(prefix='raphael-referral-browser-') as directory:
            url='sqlite:///'+directory+'/synthetic.db'
            engine=create_engine(url);password=secrets.token_urlsafe(24)
            with patch.dict(os.environ,{'RAPHAEL_DEV_SYNTHETIC_ONLY':'1'}):
                init_portal_schema(engine)
                users={name:create_dev_user(engine,'synthetic',name,password,role)['id']
                       for name,role in [('sender','clinician'),('receiver','clinician'),('patient','patient')]}
            engine.dispose()
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
            base=f'http://127.0.0.1:{port}'
            env=dict(os.environ,DATABASE_URL=url,RAPHAEL_DEV_PORTAL='1',RAPHAEL_DEV_SYNTHETIC_ONLY='1',
                     RAPHAEL_RELEASE_SCOPE='development',QDRANT_URL='',QDRANT_API_KEY='',
                     LLM_BASE_URL='',LLM_API_KEY='',STATIC_PATH='static',PYTHONDONTWRITEBYTECODE='1')
            with tempfile.TemporaryFile(mode='w+') as log:
                process=subprocess.Popen([sys.executable,'-m','uvicorn','main:app','--host','127.0.0.1',
                    '--port',str(port)],env=env,stdout=log,stderr=log,start_new_session=True)
                try:
                    with httpx.Client(base_url=base,trust_env=False) as web:
                        deadline=time.monotonic()+45
                        while True:
                            if process.poll() is not None or time.monotonic()>deadline:
                                log.seek(0);self.fail(log.read()[-5000:])
                            try:
                                if web.get('/readyz').status_code==200:break
                            except httpx.TransportError:pass
                            time.sleep(.1)
                    with sync_playwright() as playwright:
                        browser=playwright.chromium.launch(executable_path=os.getenv('CHROMIUM_EXECUTABLE','/usr/bin/chromium'),
                            headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
                        try:
                            contexts={name:browser.new_context(base_url=base,viewport={'width':390,'height':844})
                                      for name in ('sender','receiver','patient')}
                            for name,context in contexts.items():
                                self.assertEqual(context.request.post('/api/dev/login',data={'tenant':'synthetic',
                                    'username':name,'password':password}).status,200)
                            sender,receiver,patient=[contexts[name] for name in ('sender','receiver','patient')]
                            record=sender.request.post('/api/dev/patients',data={'name':'Synthetic referral patient',
                                'patient_username':'patient'})
                            self.assertEqual(record.status,200,record.text());identifier=record.json()['id']
                            chart='/api/dev/patients/'+str(identifier)
                            self.assertEqual(receiver.request.get(chart).status,404)
                            grant=patient.request.post(chart+'/chart-access',data={'clinician_username':'receiver',
                                'expires_in_minutes':60,'purpose':'Synthetic referral consultation','authorize_full_chart':True})
                            self.assertEqual(grant.status,200,grant.text())
                            errors=[]
                            a=sender.new_page();b=receiver.new_page()
                            for page in (a,b):page.on('pageerror',lambda error:errors.append(str(error)))
                            a.bring_to_front();a.goto('/static/referrals.html');expect(a.locator('#workspace')).to_be_visible()
                            a.locator('#patient').select_option(str(identifier))
                            expect(a.locator('#recipient')).to_contain_text('receiver')
                            a.locator('#recipient').select_option(str(users['receiver']))
                            a.locator('#specialty').fill('Synthetic consultation')
                            a.locator('#reason').fill('Synthetic internal referral question.')
                            a.locator('#submit-referral').click()
                            expect(a.locator('#status')).to_contain_text('No external delivery occurred')
                            expect(a.locator('#detail')).to_contain_text('Synthetic internal referral question')
                            row=sender.request.get('/api/dev/referrals').json()['items'][0]
                            b.bring_to_front();b.goto('/static/referrals.html');expect(b.locator('#workspace')).to_be_visible()
                            b.get_by_role('button',name='Review referral '+str(row['id']),exact=True).click()
                            b.get_by_role('button',name='Accept referral',exact=True).click()
                            expect(b.locator('#detail')).to_contain_text('accepted')
                            b.get_by_role('button',name='Submit internal consultation result',exact=True).click()
                            b.locator('#detail textarea').fill('Reviewed synthetic consultation result.')
                            b.get_by_role('button',name='Confirm complete',exact=True).click()
                            expect(b.locator('#detail')).to_contain_text('Reviewed synthetic consultation result')
                            a.bring_to_front();expect(a.locator('#workspace')).to_be_visible();a.locator('#refresh').click()
                            a.get_by_role('button',name='Review referral '+str(row['id']),exact=True).click()
                            expect(a.locator('#detail')).to_contain_text('Reviewed synthetic consultation result')
                            self.assertEqual(patient.request.get(chart+'/notes').json(),[])
                            self.assertEqual(patient.request.get('/api/dev/referrals').status,403)
                            self.assertEqual(patient.request.post(chart+'/chart-access/'+str(users['receiver'])+'/revoke',data={}).status,200)
                            b.bring_to_front();expect(b.locator('#workspace')).to_be_visible();b.locator('#refresh').click()
                            expect(b.locator('#worklist')).to_contain_text('No authorized referrals')
                            expect(b.locator('#detail')).not_to_contain_text('Reviewed synthetic consultation result')
                            for page in (a,b):
                                self.assertTrue(page.evaluate('() => document.documentElement.scrollWidth <= innerWidth'))
                            self.assertFalse(errors,errors)
                        finally:browser.close()
                finally:
                    os.killpg(process.pid,signal.SIGTERM)
                    try:process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)
