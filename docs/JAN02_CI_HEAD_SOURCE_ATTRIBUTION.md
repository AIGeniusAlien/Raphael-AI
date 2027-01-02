# CI candidate-source attribution (2027-01-02)

PR workflows previously checked out GitHub's pull-request merge ref and compared
it with `GITHUB_SHA`. That made the evidence summary identify the merge commit,
not the proposed development-branch head. The two commits had identical trees
in the prior run, but the attribution would become unsafe when the base branch
changed.

All four jobs now check out `${{ github.event.pull_request.head.sha ||
github.sha }}`, assert the checkout against that candidate SHA, and pass that
same value to `dev_verify --expected-source`. Pushes and manual runs continue to
use `github.sha`. Merge-ref integration remains a separate CI concept and is not
relabeled as candidate-branch evidence.

The workflow contract has three static regression tests. This change does not
authenticate unsigned CI transcription, prove synthetic-data provenance, or
establish clinical validation. Fresh CI on this exact branch is required.
