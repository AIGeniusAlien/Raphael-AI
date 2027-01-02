# Exact-session local evidence and vocabulary transactions — January 1, 2027

## Recovered precise baseline

Latest draft PR #43 remote `2c1f47fb91ffe4309a5df02af2e3ac53785f3ee0`,
local archive `3f394bdc9a45fd6e32128c9576f1450e47793b37`, tree
`322647176b6aad0d0b1cb3e26d675918217b1a3f`. No newer open PR or development
branch was returned by the GitHub connector. [Run 53210908203](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/53210908203)
checked merge ref `46b4d6df1bf2b1fa0e4c598abadf7feee038b2e6`, compared to
that head with zero changed files. Regression 164779282134 passed 801 Python,
120 Node, 14 actual Chromium, six mobile-source, nine supported checks and
three explicit skips. Scoped dependency audit 164779282169 and engineering-watch
164779282385 passed (no broken requirements, no known vulnerabilities reported
by scoped pip-audit; CPU upstream advisory status no_public_advisories).
Native iOS job 164779281900 was cancelled without recorded steps; job logs
were unavailable (404). No new native acceptance; earlier PR #42 had 32 actual
simulator passes. None establishes clinical or physical-device acceptance.

## Implemented scope

The user's medical-brain, provenance and clinician-review priorities require
authorization to remain valid throughout consequential local evidence
operations. Initial FastAPI clinician dependency checks did not guarantee
the exact token remained valid when a later transaction started or after
expensive provenance/receipt checks. Several single-source writes only
checked the token at entry; local terminology routes only checked the
dependency. Packet, citation, scoped search and inventory already used
their own start/end checks.

- Add a shared exact-session SQLite transaction context in `dev_account.py`.
  Acquire BEGIN IMMEDIATE, then revalidate exact cookie token hash, account
  ID, tenant, active role and expiration through the existing session query.
  Revalidate again after successful operation construction but before commit
  or returning the result. Invalid session raises 401 and rolls the whole
  transaction back, including audit, FTS, source/term review receipts and
  alias/quarantine/monitor state.
- Apply this consistently to eight local evidence actions: source list/detail,
  single intake (including existing-version deduplication), approval (including
  prior-version supersession), explicit withdrawal including the existing
  integrity-damaged fallback, observation history, observation recording
  (including changed quarantine and deduplication), and independent
  PubMed concern review (including exact retry).
- Apply the same fence to the five terminology actions: list, coverage,
  create, review and revoke. Preserve source-bound approval gates and
  idempotent retry semantics for valid sessions. Add local observation-history
  read audit; expired reads return no history or committed read audit.
- Existing packet/search/citation/inventory fencing and public fixed-query
  catalog/remote lookup paths are not rewritten. No changed permissions,
  source status meanings, clinical workflow eligibility, source verification
  or independent clinical-validation claims. Authorized withdrawal continues
  to work, including integrity-damaged sources; if authentication expires
  during an action, a currently authorized clinician must retry.

Seven new integration tests use actual synthetic SQLite, real token and
expiry SQL with a controlled local clock, and a separate committed exact-token
deletion between dependency acceptance and transaction entry while a
sibling session remains valid. They verify generic 401, complete before/after
durable state equality (including actual FTS, audit, review receipts,
monitor/quarantine history), no stale read, successful fresh review/withdrawal,
and valid pending/reviewed/withdrawn terminology behavior. No model, registry,
patient or clinical assertions. The change does not solve race conditions
after the database transaction commits, distributed authorization, or
production database/identity architecture. Local SQLite write locks serialize
the covered operations; throughput under production load is unvalidated.

## Verification checkpoint

Local exact SQLAlchemy 2.0.35 restored; seven new tests passed and 73 existing
related knowledge/discovery, monitoring, independent concern review,
source receipt, terminology and intake/packet tests passed. Node 120/120,
standalone frontend 4/4, six mobile-source, mobile structure, compilation,
ledger/platform acceptance checks passed. Founder completion gate exits 2,
1,169 canonical rows unchanged: 872 partial, 189 not implemented,
86 verified, 22 implemented-unverified. Fresh locked integration and native
CI are required; no real data, proprietary Beam material, live provider call,
deployment, billing, purchases, protected merge or Claude review.

Full local Python discovery initially ran 808 tests with six errors and ten
skips: five Qdrant route subtests hit the inherited SOCKS proxy (missing
socksio), and the hosted synthetic seed failed on absent SQLCipher. Both
Qdrant tests passed after removing inherited proxy variables; SQLCipher
3 binary 0.6.0 was restored. Fresh isolated full discovery, with proxy
variables removed, completed 808 tests in 220.304 seconds: 807 passed, zero
failures/errors, one skip (optional local ML runtime not installed). The
wrong-key/tamper SQLCipher negative tests emitted expected decrypt errors
and passed. pip check showed no broken requirements; the local transitive
environment is not the complete locked CI profile. Local Chromium term
workflow reached app startup but could not launch because the Chromium
executable target was absent. Its one attempted case errored; no local
browser pass or current native pass claimed. Fresh remote CI must establish
the locked regression/browser/native result.

## Recovery and additional verification

Recovered the unpublished committed candidate on this exact PR #43 parent.
The recovery adds an eighth real SQLite integration test: retaining the
exact original session token while committing account deactivation, role
change or tenant reassignment after dependency acceptance but before the
transaction begins. Each subcase must deny the stale context with HTTP 401,
leave evidence and audit state unchanged, and permit valid review once
the synthetic account is restored. No change to production authorization
semantics or the test's earlier seven cases.

On the recovered and extended checkout, the initial targeted run was
blocked by absent SQLAlchemy; installing the exact 2.0.35 pin restored
the environment for this scope. All eight targeted cases then passed
(including all three new account-scope subcases); Node 120/120,
standalone frontend 4/4, compilation, diff whitespace, canonical ledger
and platform acceptance checks passed. Founder audit remains incomplete
(exit 2); the prior 808-test broad result above predates this eighth test.
Fresh full regression/browser/native CI remains required.
