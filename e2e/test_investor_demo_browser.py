"""Rehearse docs/INVESTOR_DEMO_RUNBOOK.md with the actual command and one browser.

AI is off here, so this proves the scripted workflow and the honest unavailable
state only. It is not live-provider, native, physical-device or clinical evidence.
"""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

import httpx
from playwright.sync_api import expect, sync_playwright

from dev_verify import isolated_environment
from scripts.investor_demo import APPROVED_NOTE, DRAFT_NOTE

ROOT = Path(__file__).resolve().parents[1]


def free_ports(count):
    sockets = [socket.socket() for _ in range(count)]
    try:
        for item in sockets:
            item.bind(('127.0.0.1', 0))
        return [item.getsockname()[1] for item in sockets]
    finally:
        for item in sockets:
            item.close()


class InvestorDemoBrowserTests(unittest.TestCase):
    def test_scripted_clinician_and_patient_story(self):
        with tempfile.TemporaryDirectory(prefix='raphael-demo-') as temporary, tempfile.TemporaryFile(mode='w+') as log:
            directory = Path(temporary) / 'demo'
            command = [sys.executable, '-m', 'scripts.investor_demo']
            environment = isolated_environment()
            subprocess.run([*command, 'prepare', '--directory', str(directory)], cwd=ROOT, env=environment, check=True, capture_output=True, timeout=120)
            again = subprocess.run([*command, 'prepare', '--directory', str(directory)], cwd=ROOT, env=environment, capture_output=True, text=True, timeout=60)
            self.assertEqual(again.returncode, 2, 'An existing demo must never be overwritten.')
            credentials = json.loads((directory / 'credentials.json').read_text())
            clinician_port, patient_port = free_ports(2)
            process = subprocess.Popen([*command, 'run', '--directory', str(directory), '--clinician-port', str(clinician_port), '--patient-port', str(patient_port)],
                                       cwd=ROOT, env=environment, stdout=log, stderr=log, start_new_session=True)
            clinician_base, patient_base = f'http://127.0.0.1:{clinician_port}', f'http://localhost:{patient_port}'
            try:
                with httpx.Client(trust_env=False, timeout=2) as client:
                    deadline = time.monotonic() + 90
                    while True:
                        if process.poll() is not None or time.monotonic() > deadline:
                            log.seek(0)
                            self.fail(log.read()[-3000:])
                        try:
                            if client.get(f'http://127.0.0.1:{patient_port}/readyz').status_code == 200:
                                break
                        except httpx.TransportError:
                            pass
                        time.sleep(.1)
                log.seek(0)
                printed = log.read()
                for account in credentials['accounts'].values():
                    self.assertNotIn(account['password'], printed)
                self.story(credentials, directory, clinician_base, patient_base, temporary)
            finally:
                process.send_signal(signal.SIGTERM)
                try:
                    self.assertEqual(process.wait(timeout=30), 0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    raise
            with httpx.Client(trust_env=False, timeout=2) as client:
                for port in (clinician_port, patient_port):
                    with self.assertRaises(httpx.ConnectError):
                        client.get(f'http://127.0.0.1:{port}/healthz')

    def story(self, credentials, directory, clinician_base, patient_base, temporary):
        output = Path(os.getenv('RAPHAEL_VISUAL_OUTPUT', temporary))
        output.mkdir(parents=True, exist_ok=True)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.getenv('CHROMIUM_EXECUTABLE', '/usr/bin/chromium'), headless=True,
                                                 args=['--no-sandbox', '--disable-dev-shm-usage'])
            try:
                # One context on purpose: a presenter uses two tabs of one browser.
                context = browser.new_context(viewport={'width': 1280, 'height': 900})
                errors = []
                clinician, patient = context.new_page(), context.new_page()
                patient.set_viewport_size({'width': 390, 'height': 844})
                for page in (clinician, patient):
                    page.on('pageerror', lambda error: errors.append(str(error)))

                def login(page, base, account):
                    page.goto(base + '/')
                    expect(page.locator('#login-panel')).to_be_visible()
                    page.locator('#tenant').fill(credentials['tenant'])
                    page.locator('#username').fill(credentials['accounts'][account]['username'])
                    page.locator('#password').fill(credentials['accounts'][account]['password'])
                    page.locator('#login-form button').click()
                    expect(page.locator('#workspace')).to_be_visible()

                # 1. Two simultaneous roles.
                login(clinician, clinician_base, 'clinician')
                login(patient, patient_base, 'patient')
                clinician.reload()
                expect(clinician.locator('#workspace')).to_be_visible()
                expect(clinician.locator('#role-heading')).to_have_text('Your clinical workspace')
                expect(clinician.locator('#intelligence-link')).to_be_visible()
                expect(clinician.locator('#patient-ai-link')).to_be_hidden()
                # The patient uses the separately hosted consumer-candidate preview,
                # not the unrestricted development portal or its patient AI workspace.
                expect(patient).to_have_url(patient_base + '/static/release-preview.html')
                expect(patient.get_by_role('heading', name='Personal records preview')).to_be_visible()
                expect(patient.get_by_role('heading', name='My linked records')).to_be_visible()
                expect(patient.locator('#patient-ai-link')).to_have_count(0)
                expect(patient.locator('#intelligence-link')).to_have_count(0)
                self.assertEqual(context.request.get(patient_base + '/static/patient-ai.html').status, 403)
                self.assertEqual(context.request.get(patient_base + '/static/portal.html').status, 403)
                self.assertTrue(patient.evaluate('document.documentElement.scrollWidth <= window.innerWidth'))
                # 2. The patient sees approved information only.
                expect(patient.locator('#notes')).to_contain_text(APPROVED_NOTE)
                expect(patient.locator('#notes')).not_to_contain_text('UNSIGNED DRAFT')
                expect(patient.locator('#entries')).to_contain_text('Example measurement C')
                self.assertEqual(patient.locator('#patient option').count(), 1)
                self.assertEqual(context.request.get(f"{patient_base}/api/dev/patients/{credentials['other_patient_id']}").status, 404)
                patient.screenshot(path=str(output / 'demo-patient-before.png'), full_page=True)
                # 3. The clinician reviews and explicitly approves the draft.
                clinician.get_by_role('button', name='Demo Patient (fictional)').first.click()
                expect(clinician.locator('#chart-heading')).to_have_text('Demo Patient (fictional)')
                expect(clinician.locator('#notes')).to_contain_text(DRAFT_NOTE)
                clinician.screenshot(path=str(output / 'demo-clinician-draft.png'), full_page=True)
                clinician.get_by_role('button', name='Approve this note for the patient account', exact=True).click()
                expect(clinician.get_by_role('button', name='Approve this note for the patient account', exact=True)).to_have_count(0)
                # 4. The approval reaches the separate patient-only server.
                patient.locator('#refresh').click()
                expect(patient.locator('#notes')).to_contain_text(DRAFT_NOTE)
                patient.screenshot(path=str(output / 'demo-patient-after.png'), full_page=True)
                # 5. Chat-centered workspace: with AI off it says so and invents nothing.
                clinician.goto(f"{clinician_base}/static/intelligence.html?patient={credentials['patient_id']}")
                expect(clinician.locator('#prompt-form')).to_be_visible()
                clinician.locator('#title').fill('Demo conversation')
                clinician.locator('#thread-form button').click()
                expect(clinician.locator('#thread-title')).to_have_text('Demo conversation')
                clinician.locator('#prompt').fill('Example question')
                clinician.locator('#prompt').press('Enter')
                expect(clinician.locator('#status')).to_contain_text('Configure a dedicated development LLM provider')
                expect(clinician.locator('#messages')).to_contain_text('No response was generated.')
                expect(clinician.locator('#messages')).not_to_contain_text('Provisional stream')
                clinician.screenshot(path=str(output / 'demo-clinician-chat-ai-off.png'), full_page=True)
                self.assertEqual(context.request.get(patient_base + '/static/intelligence.html').status, 403)
                # 6. The operator can pause record access and resume it.
                pause = directory / 'control' / 'paused'
                pause.touch(mode=0o600)
                patient.locator('#refresh').click()
                expect(patient.locator('#status')).to_contain_text('temporarily paused')
                expect(patient.locator('#notes')).to_be_empty()
                pause.unlink()
                patient.locator('#refresh').click()
                expect(patient.locator('#notes')).to_contain_text(APPROVED_NOTE)
                # 7. Signing out one role leaves the other signed in.
                patient.locator('#logout').click()
                expect(patient.locator('#login-panel')).to_be_visible()
                expect(patient.locator('#workspace')).to_be_hidden()
                expect(patient.locator('#entries')).to_be_empty()
                expect(patient.locator('#notes')).to_be_empty()
                expect(patient.locator('#documents')).to_be_empty()
                self.assertEqual(context.request.get(patient_base + '/api/dev/session').status, 401)
                self.assertEqual(context.request.get(clinician_base + '/api/dev/session').status, 200)
                clinician.goto(clinician_base + '/')
                clinician.locator('#logout').click()
                expect(clinician.locator('#workspace')).to_be_hidden()
                self.assertEqual(errors, [])
            finally:
                browser.close()


if __name__ == '__main__':
    unittest.main()
