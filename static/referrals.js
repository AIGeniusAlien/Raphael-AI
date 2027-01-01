(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const base = '/api/dev/referrals';
  let generation = 0, busy = false, cursor = null, requestKey = null, requestFingerprint = null;
  const status = (message, error = false) => {
    $('status').textContent = message;
    $('status').dataset.error = String(error);
  };
  function node(tag, message = '') {
    const e = document.createElement(tag);
    e.textContent = String(message);
    return e;
  }
  function button(label, action) {
    const e = node('button', label);
    e.type = 'button';
    e.onclick = action;
    return e;
  }
  function option(value, label) {
    const e = node('option', label);
    e.value = String(value);
    return e;
  }
  function clearDetail() {
    $('detail').replaceChildren(node('h3', 'Referral detail'), node('p', 'Select an authorized referral.'));
  }
  function reset() {
    generation += 1;
    busy = false;
    cursor = null;
    requestKey = requestFingerprint = null;
    $('workspace').hidden = true;
    $('identity').textContent = '';
    $('patient').replaceChildren();
    $('recipient').replaceChildren();
    $('specialty').value = '';
    $('reason').value = '';
    $('worklist').replaceChildren();
    $('more').hidden = true;
    clearDetail();
  }
  async function api(path, body, stamp) {
    const response = await fetch(path, {
      method: body === undefined ? 'GET' : 'POST',
      credentials: 'same-origin', cache: 'no-store', headers: {'Content-Type': 'application/json'},
      body: body === undefined ? undefined : JSON.stringify(body)
    });
    const data = await response.json();
    if (stamp !== generation) throw Error('Stale referral request.');
    if (!response.ok) {
      const err = Error(typeof data.detail === 'string' ? data.detail : 'Request failed (' + response.status + ').');
      err.status = response.status;
      throw err;
    }
    return data;
  }
  function setControls(disabled) {
    for (const id of ['patient','recipient','specialty','reason','submit-referral','refresh','more']) {
      $(id).disabled = disabled;
    }
  }
  async function run(task) {
    if (busy) return;
    busy = true;
    const stamp = generation;
    setControls(true);
    try {
      await task(stamp);
    } catch (error) {
      if (stamp !== generation) return;
      clearDetail();
      if ([401,403].includes(error.status)) {
        reset();
        status('Authorization changed. Return to the portal and sign in again.', true);
      } else {
        if (error.status === 404) {
          $('worklist').replaceChildren(); $('recipient').replaceChildren(); $('more').hidden = true; cursor = null;
        }
        status(error.message, true);
      }
    } finally {
      if (stamp === generation) {
        busy = false;
        setControls(false);
      }
    }
  }
  async function loadRecipients(stamp) {
    const patient = $('patient').value;
    $('recipient').replaceChildren(option('', 'Select a receiving clinician'));
    if (!patient) return;
    const recipients = await api(base + '/eligible-clinicians/' + encodeURIComponent(patient), undefined, stamp);
    for (const recipient of recipients) {
      $('recipient').appendChild(option(recipient.id, recipient.username));
    }
    if (!recipients.length) status('No other clinician currently has chart authorization for this patient.');
  }
  async function list(stamp, append = false) {
    const path = base + (append && cursor ? '?before_id=' + encodeURIComponent(cursor) : '');
    const page = await api(path, undefined, stamp);
    if (!append) $('worklist').replaceChildren();
    if (!page.items.length && !append) $('worklist').appendChild(node('p', 'No authorized referrals in this page.'));
    for (const row of page.items) {
      const item = node('article');
      item.appendChild(node('h3', row.specialty + ' · ' + row.status));
      item.appendChild(node('p', 'Referral ' + row.id + ' · Patient ' + row.patient_id + ' · ' + row.direction));
      item.appendChild(button('Review referral ' + row.id, () => run(s => detail(row.id, s))));
      $('worklist').appendChild(item);
    }
    cursor = page.next_before_id;
    $('more').hidden = cursor === null;
  }
  async function detail(identifier, stamp) {
    clearDetail();
    const row = await api(base + '/' + identifier, undefined, stamp);
    const wrap = $('detail');
    wrap.replaceChildren(node('h3', 'Referral ' + row.id),node('p', row.specialty + ' · ' + row.status));
    wrap.appendChild(node('h4','Reason'));wrap.appendChild(node('p',row.reason));
    if (row.result !== null) {
      wrap.appendChild(node('h4','Clinician-submitted internal consultation result'));
      wrap.appendChild(node('p',row.result));
    }
    wrap.appendChild(node('h4','Internal history'));
    for (const event of row.events) {
      wrap.appendChild(node('p', event.action + ' · Actor ' + event.actor_id + ' · ' + event.recorded_at));
      if (event.note) wrap.appendChild(node('p',event.note));
    }
    const labels = {accept:'Accept referral',decline:'Decline referral',cancel:'Cancel referral',complete:'Submit internal consultation result'};
    for (const action of row.allowed_actions) {
      wrap.appendChild(button(labels[action], () => {
        if (action === 'accept') return run(s => perform(row,action,null,s));
        const form = node('form');
        const label = node('label', action === 'complete' ? 'Your reviewed synthetic consultation result' : 'Reason for ' + action);
        const input = node('textarea');
        input.required = true;input.maxLength = 12000;input.rows = 4;
        label.appendChild(input);
        const submit = node('button','Confirm ' + action);submit.type = 'submit';
        form.appendChild(label);form.appendChild(submit);
        form.onsubmit = event => {
          event.preventDefault();
          run(s => perform(row, action, input.value, s));
        };
        const area = node('div');
        area.appendChild(form);
        wrap.replaceChildren(node('h3',labels[action]),area,
          button('Back to referral detail', () => run(s => detail(row.id,s))));
      }));
    }
  }
  async function perform(row, action, note, stamp) {
    const result = await api(base + '/' + row.id + '/transition',
      {action,expected_version:row.version,note},stamp);
    status('Internal referral ' + result.status + '. No external message or clinical publication occurred.');
    await list(stamp);await detail(row.id,stamp);
  }
  async function create(stamp) {
    const body = {patient_id:Number($('patient').value),recipient_id:Number($('recipient').value),
      specialty:$('specialty').value.trim(),reason:$('reason').value.trim()};
    const fingerprint = JSON.stringify(body);
    if (fingerprint !== requestFingerprint) {
      requestFingerprint = fingerprint;
      requestKey = Array.from(crypto.getRandomValues(new Uint8Array(16)), v => v.toString(16).padStart(2,'0')).join('');
    }
    const result = await api(base, {...body,request_id:requestKey},stamp);
    requestKey = requestFingerprint = null;
    $('reason').value = ''; $('specialty').value = '';
    status('Internal referral ' + result.id + ' saved. No external delivery occurred.');
    await list(stamp);await detail(result.id,stamp);
  }
  async function boot(stamp) {
    const user = await api('/api/dev/session',undefined,stamp);
    if (user.role !== 'clinician') throw Object.assign(Error('Clinician role required.'),{status:403});
    $('identity').textContent = 'Signed in as ' + user.username;
    await refresh(stamp);
    $('workspace').hidden = false;
  }
  async function refresh(stamp) {
    const previous = $('patient').value;
    clearDetail(); $('worklist').replaceChildren(); $('more').hidden = true; cursor = null;
    const patients = await api('/api/dev/patients',undefined,stamp);
    $('patient').replaceChildren(option('','Select a patient'));
    for (const patient of patients) $('patient').appendChild(option(patient.id,patient.name));
    $('patient').value = patients.some(patient => String(patient.id) === previous) ? previous : '';
    await loadRecipients(stamp); await list(stamp);
  }
  $('patient').onchange = () => run(loadRecipients);
  $('refresh').onclick = () => run(refresh);
  $('more').onclick = () => run(stamp => list(stamp,true));
  $('referral-form').onsubmit = event => {event.preventDefault();run(create);};
  document.addEventListener('visibilitychange',() => {
    if (document.hidden) reset();
    else {reset();run(boot);}
  });
  window.addEventListener('pagehide',reset);
  window.addEventListener('pageshow',event => {if(event.persisted){reset();run(boot);}});
  reset();run(boot);
})();
