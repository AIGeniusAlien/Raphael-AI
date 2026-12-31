# Synthetic investor demonstration and iPhone acceptance runbook

Synthetic, invented data only. This is a software demonstration, not clinical
performance evidence, a public release, or approval to deploy or upload anything.

## 1. Demo on one computer (no hosting, no Apple account)

Use Python 3.12 and the installed project environment (`python -m dev_start --setup`,
then stop it with Ctrl-C, creates `.venv`).

```bash
source .venv/bin/activate
python -m scripts.investor_demo prepare --directory ~/raphael-demo
python -m scripts.investor_demo run --directory ~/raphael-demo
```

`prepare` refuses to overwrite an existing directory; use a new one to reset.
Passwords exist only in `credentials.json` there. Never screen-share that file.
Open the clinician at `http://127.0.0.1:8000/` and the patient at
`http://localhost:8001/`. The different host names are deliberate: browsers share
cookies across ports, so using one name for both would sign one role out.

| Step | Show | Say |
|---|---|---|
| 1 | Patient tab: records, one approved note | The patient sees only their own approved information |
| 2 | Clinician tab: the unsigned draft note | Drafts stay private until a clinician acts |
| 3 | Clinician approves; patient presses **Refresh my records** | Human approval controls what is released |
| 4 | Clinical conversations and active notes | The chat-centered workspace, with citations and provisional status |
| 5 | `touch ~/raphael-demo/control/paused`, refresh patient; then remove the file | The operator can stop record access without losing account controls |

Step 4 has two honest forms. With AI off, the workspace says no provider is
configured and generates nothing. With `run --live-ai`, it uses the owner's own
`LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`, `QDRANT_URL` and `QDRANT_API_KEY`,
and provider charges can apply. Rehearse the exact question beforehand; claim
screening may correctly block an answer. Do not show test fixtures as AI output.

`python -m unittest e2e.test_investor_demo_browser` rehearses this story with AI off.

## 2. Hosted patient preview (owner authorization required)

`render.yaml` and `run_staging.sh` are prepared, not deployed. A non-loopback
start is refused unless it is the patient-only `consumer_candidate` scope with a
public HTTPS origin, encrypted database, distinct keys, a durable database path
and an operator pause file. Check a configuration with `python -m dev_hosting check`.

1. Owner approves the host, cost, hostname and access. A persistent disk is required.
2. Create each key separately with `python -m dev_keys create --output <new-private-file>`
   and enter it in the host's secret settings. Keep a protected backup.
3. Set `RAPHAEL_PUBLIC_ORIGIN=https://<host>` with no trailing slash.
4. In the host's private shell, once: `python -m scripts.investor_demo seed --credentials-output <private-durable-path>/credentials.json`.
   Move that file to private storage and remove the hosted copy.
5. From a trusted computer:
   `python -m scripts.staging_smoke --origin https://<host> --credentials <file> --output <new-report>.json`

All visitors behind the host's proxy share one request budget (300 requests per
minute). Client addresses supplied by forwarding headers are not trusted.

Alternatively, `run --public-origin https://<host>` accepts an owner-authorized
HTTPS tunnel to the **patient port only**. Never forward the clinician port.

## 3. Physical iPhone

A development install from Xcode does not need TestFlight. It does need a Mac
with Xcode, an iPhone with Developer Mode, an Apple account selected as signing
team, and the HTTPS origin from section 2. The app refuses `localhost`, IP
addresses, custom ports and `.local` hosts by design.

1. Copy `mobile/ios/Configuration/Local.xcconfig.example` to `Local.xcconfig` and set
   the origin, matching host, unique bundle identifier, support address and team.
2. Select the iPhone, run the shared Raphael scheme, and record each result:

| Check | Expected |
|---|---|
| Cold start | Sign-in screen; no configuration-required screen |
| Patient sign-in | "Personal records preview"; own approved notes only |
| Clinician sign-in | Refused in the candidate preview |
| Background, app switcher, foreground | Records hidden, then restored |
| Airplane mode, then retry | Clear problem message; recovers |
| Operator pause | Records withheld; sign-out still works |
| Export: copy and share cancel | Warning shown; cancel leaves nothing shared |
| Force quit and reopen | Sign-in required |
| Largest text size and VoiceOver | Every control readable and reachable |
| Sign out | Back to sign-in; session is revoked |

Record device model, iOS version, commit, date, tester and screenshots. No row
here has been performed yet.

## 4. Conditional TestFlight

Needs a paid Apple Developer membership, registered bundle identifier, App Store
Connect record, reviewed privacy answers and a support address. Increase
`RAPHAEL_BUILD_NUMBER` in `Local.xcconfig` for every upload. Follow
`mobile/submission/REVIEW_AND_TESTFLIGHT.md`; uploading needs separate owner approval.

Accounts are provisioned by an operator; the app has no registration. Apple's
in-app deletion rule (guideline 5.1.1(v)) is written for apps that support account
creation. The owner should still confirm how it applies, and must resolve it
before adding registration. Today the preview offers a deletion *review request*.
Credential-verified deactivation exists in the development portal but is
deliberately outside the candidate allowlist; adding it is an owner decision.
