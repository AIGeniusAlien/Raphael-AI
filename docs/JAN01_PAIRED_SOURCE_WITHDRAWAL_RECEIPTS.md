# Paired explicit terminal source withdrawal — January 1, 2027 Eastern

## Recovered release and evidence baseline

PR #49, remote `c65991d748507e87575314b25fc17d9a77edf952`, exact tree
`b17190ef5f89b45d5e5def64aa5f71e553859266`, is the development parent
after PR #48's explicit withdrawal-membership gate. PR #49
[run 53248491919](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/53248491919)
passed regression (839 Python outcomes, 123 Node, 14 actual Chromium, seven
mobile-source cases, nine supported isolated checks and three documented skips),
dependency audit and engineering-watch. Native simulator still running at
recovery. [Unsigned Release compile 53248491944](https://github.com/AIGeniusAlien/Raphael-AI/actions/runs/53248491944)
passed Xcode build; no signing/physical-device acceptance.

Recovered exact local PR #49: 839 Python outcomes (838 pass, one optional
skip), 123 Node, seven mobile-source, protected encrypted runtime and
14/14 synthetic safety checks passed. All 14 local Chromium attempts failed
before browser interaction at missing Chromium binary (exit 127); fresh
actual remote CI passed the earlier exact candidate. The candidate below
requires its own exact regression and native evidence.

## Bounded gap and implementation

PR #48 recorded one withdrawal marker for a previously unreviewed source.
Deleting it and reversing a source's status could remove the only evidence
that a pending version had been withdrawn. New explicit withdrawals now
atomically insert a separate local withdrawal receipt and version-2 audit
marker, both bound to source ID, tenant, original immutable intake header
and withdrawal actor. Corrupted original header can still be safely
withdrawn via paired membership-only records, without attesting damaged
bytes. No change to clinical decisions, source permission review or
provider integrations.

- At tenant intake, approval, inventory and matched retrieval/citation,
  reconcile bounded receipt/event sets. Missing, mismatched, duplicate,
  malformed, orphaned or downgraded records fail closed. Receipt scope is
  checked using the stored tenant and actual source ID/owner, not only the
  potentially modified receipt tenant.
- A new v2 event without its receipt or a receipt without its event is an
  integrity problem. No historical repair at startup or repeated withdrawal.
  Older v1 and generic audit events retain their earlier guarantees; no
  legacy receipt is fabricated.
- Explicit revocation, FTS removal, approval-closure history, receipt and
  audit remain inside the exact-session transaction. Safe repeat withdrawal
  is possible without rewriting any surviving evidence. Healthy unrelated
  matched retrieval remains available for damaged pending-only history.
- Expose the already-authorized pending withdrawal action for healthy as
  well as damaged pending sources in the clinician UI. Pending rejection
  no longer requires initial approval or direct API access.

This is same-database redundancy, not independently signed or off-site
anti-rollback proof. Coordinated alteration/removal of both records and
status can still defeat this new gate; legacy missing-event rollback is
not retroactively repaired. No medical source rights, evidence efficacy,
clinical specialty competence, physician approval or legal compliance
is demonstrated. No actual source/provider requests, real patient data,
proprietary Beam material, billing, purchases, deployment, distribution,
protected merge or Claude review occurred.

## Verification and traceability

Requirements MK-012, KNOW-017, KNOW-019, KNOW-022 and KNOW-023 advance in
this bounded safety increment; no canonical state promotion. Existing
review/monitor/registry/terminology safeguards remain in scope. New
synthetic API cases cover pending deletion and rollback, ClinVar missing
receipt, trial downgrade, legacy no-backfill, moved/orphaned receipt,
damaged-header withdrawal and coherent approved rollback with both role
providers withheld. Session-fence state comparison includes the new table.
The frontend test exercises withdrawal without approval in every pending
integrity state. Actual Chromium journey extended for pending UI withdrawal,
audit deletion, rollback, locked approval and safe repeat withdrawal.
Fresh full local and remote checks are reported on the draft PR.

Original founder PDFs and unavailable historical chats were not
independently re-read; preserved source-derived audit and relevant directive
requirements govern this increment.
