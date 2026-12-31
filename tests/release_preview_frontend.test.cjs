// Exercise the candidate patient preview's shipped controller with deferred HTTP responses.
// This complements (not replaces) the real Chromium and server boundary tests.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync('static/release-preview.html', 'utf8');
const source = fs.readFileSync('static/release-preview.js', 'utf8');

function deferred() {
  let resolve;
  const promise = new Promise(done => { resolve = done; });
  return { promise, resolve };
}
const turn = () => new Promise(resolve => setImmediate(resolve));
const patient = { role: 'patient', username: 'synthetic-patient', tenant: 'synthetic' };
const policy = { scope: 'consumer_candidate', operator_paused: false };
const account = { profile: { display_name: 'Synthetic patient', language: 'en', time_zone: 'UTC', internal_notifications: true } };
const unauthenticated = { status: 401, data: { detail: 'Authentication required.' } };

function controller(routes) {
  const elements = new Map(), calls = [];
  function element() {
    const button = { disabled: false };
    return { hidden: false, value: '', checked: false, textContent: '', children: [], listeners: {},
      append(...children) { this.children.push(...children); },
      replaceChildren(...children) { this.children = children; this.textContent = ''; },
      addEventListener(name, fn) { this.listeners[name] = fn; },
      querySelector(selector) { assert.equal(selector, 'button'); return button; },
      reset() {},
    };
  }
  for (const match of html.matchAll(/<[^>]+\bid="([^\"]+)"[^>]*>/g)) {
    const value = element();
    value.hidden = /\bhidden(?=\s|>)/.test(match[0]);
    elements.set(match[1], value);
  }
  const context = vm.createContext({ document: {
    getElementById(id) { assert.ok(elements.has(id), `Unknown element ${id}`); return elements.get(id); },
    createElement: element,
  }, fetch: async (path, options) => {
    calls.push({ path, options });
    const key = (options.method || 'GET') + ' ' + path;
    assert.ok(Object.hasOwn(routes, key), `Unexpected API request ${key}`);
    const value = typeof routes[key] === 'function' ? await routes[key](options) : routes[key];
    return { status: value.status || 200, ok: (value.status || 200) < 400, json: async () => value.data };
  }});
  vm.runInContext(source, context);
  return { elements, calls, submit: () => elements.get('login-form').listeners.submit({ preventDefault() {} }) };
}

test('candidate sign-in waits for the initial session check, then tolerates an obsolete account 401', async () => {
  const oldSession = deferred(), oldAccount = deferred();
  let sessionCalls = 0, accountCalls = 0;
  const { elements, calls, submit } = controller({
    'GET /api/dev/release-policy': { data: policy },
    'GET /api/dev/session': () => ++sessionCalls === 1 ? oldSession.promise : { data: patient },
    'GET /api/dev/account': () => ++accountCalls === 1 ? oldAccount.promise : { data: account },
    'POST /api/dev/login': { data: patient },
    'GET /api/dev/patients': { data: [] },
    'GET /api/dev/feedback/reports': { data: { items: [] } },
    'GET /api/dev/account/deletion-requests': { data: [] },
  });
  await turn();
  assert.equal(elements.get('login-panel').hidden, true);
  submit(); // Even a programmatic submission cannot race the initial check.
  await turn();
  assert.equal(calls.some(call => call.path === '/api/dev/login'), false);
  oldSession.resolve(unauthenticated);
  await turn();
  assert.equal(elements.get('login-panel').hidden, false);
  elements.get('tenant').value = 'synthetic';
  elements.get('username').value = patient.username;
  elements.get('password').value = 'fixture-password-only';
  submit();
  await turn();
  const login = calls.find(call => call.path === '/api/dev/login');
  assert.equal(login.options.credentials, 'same-origin');
  assert.equal(JSON.parse(login.options.body).password, 'fixture-password-only');
  assert.equal(elements.get('password').value, '');
  assert.equal(elements.get('workspace').hidden, false);
  oldAccount.resolve(unauthenticated);
  await turn();
  assert.equal(elements.get('workspace').hidden, false);
  assert.equal(elements.get('login-panel').hidden, true);
  assert.match(elements.get('status').textContent, /Signed in to your synthetic/);
});

test('candidate preview fails closed before accepting credentials on the wrong release scope', async () => {
  const { elements, calls, submit } = controller({
    'GET /api/dev/release-policy': { data: { ...policy, scope: 'development' } },
  });
  await turn();
  assert.equal(elements.get('login-panel').hidden, true);
  assert.equal(elements.get('workspace').hidden, true);
  assert.match(elements.get('status').textContent, /operator-selected consumer candidate scope/);
  submit();
  await turn();
  assert.deepEqual(calls.map(call => call.path), ['/api/dev/release-policy']);
});
