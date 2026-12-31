"""Real Chromium controller race regression using intercepted synthetic API fixtures.

This verifies browser UI/session ordering only. It does not replace real backend
release-boundary or encrypted investigator-demo browser tests.
"""
import os
from pathlib import Path
import unittest

from playwright.sync_api import expect, sync_playwright


class ReleasePreviewInitializationBrowserTests(unittest.TestCase):
    def test_initial_session_and_delayed_unauthenticated_response(self):
        static = Path(__file__).resolve().parents[1] / 'static'
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.getenv('CHROMIUM_EXECUTABLE', '/usr/bin/chromium'), headless=True,
                                                  args=['--no-sandbox', '--disable-dev-shm-usage'])
            try:
                context = browser.new_context()
                pending = {}
                calls = []
                patient = {'role': 'patient', 'username': 'synthetic-patient', 'tenant': 'synthetic'}
                profile = {'profile': {'display_name': 'Synthetic patient', 'language': 'en', 'time_zone': 'UTC', 'internal_notifications': True}}
                policy = {'scope': 'consumer_candidate', 'operator_paused': False}

                def intercept(route):
                    path = route.request.url.removeprefix('http://preview.test')
                    calls.append(path)
                    if path == '/':
                        return route.fulfill(path=static / 'release-preview.html', content_type='text/html')
                    if path == '/static/release-preview.js':
                        return route.fulfill(path=static / 'release-preview.js', content_type='application/javascript')
                    if path == '/static/release-preview.css':
                        return route.fulfill(path=static / 'release-preview.css', content_type='text/css')
                    if path in ('/api/dev/session', '/api/dev/account') and calls.count(path) == 1:
                        pending[path] = route
                        return
                    replies = {'/api/dev/release-policy': policy, '/api/dev/session': patient,
                               '/api/dev/account': profile, '/api/dev/login': patient,
                               '/api/dev/patients': [], '/api/dev/feedback/reports': {'items': []},
                               '/api/dev/account/deletion-requests': []}
                    if path in replies:
                        return route.fulfill(json=replies[path])
                    return route.fulfill(status=404, json={'detail': 'Unexpected fixture request'})

                context.route('http://preview.test/**', intercept)
                page = context.new_page()
                # Catch the two initial requests and deliberately defer their responses.
                with page.expect_request('**/api/dev/account'), page.expect_request('**/api/dev/session'):
                    page.goto('http://preview.test/', wait_until='domcontentloaded')
                expect(page.locator('#login-panel')).to_be_hidden()
                expect(page.locator('#workspace')).to_be_hidden()
                self.assertNotIn('/api/dev/login', calls)
                pending['/api/dev/session'].fulfill(status=401, json={'detail': 'Authentication required.'})
                expect(page.locator('#login-panel')).to_be_visible()
                page.locator('#tenant').fill('synthetic')
                page.locator('#username').fill('synthetic-patient')
                page.locator('#password').fill('fixture-password-only')
                page.locator('#login-form button').click()
                expect(page.locator('#workspace')).to_be_visible()
                expect(page.locator('#status')).to_contain_text('Signed in to your synthetic personal records.')
                with page.expect_response('**/api/dev/account'):
                    pending['/api/dev/account'].fulfill(status=401, json={'detail': 'Obsolete authentication result.'})
                expect(page.locator('#workspace')).to_be_visible()
                expect(page.locator('#login-panel')).to_be_hidden()
                expect(page.locator('#identity')).to_have_text('synthetic-patient · synthetic')
                expect(page.locator('#status')).to_contain_text('Signed in to your synthetic personal records.')
                self.assertEqual(calls.count('/api/dev/login'), 1)
            finally:
                browser.close()


if __name__ == '__main__':
    unittest.main()
