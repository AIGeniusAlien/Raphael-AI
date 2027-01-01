"""Bound a synthetic assessment's actual selected evidence and authorization.

The model does not control this state. Each boundary is a fresh SQLite
snapshot; the caller must never hold a transaction across provider I/O.
"""
import json

from fastapi import HTTPException

from dev_evidence_context import EvidenceContextUnavailable, verify_context, verify_curated_context


class AssessmentBoundary:
    def __init__(self, engine, tenant, authorize, history=()):
        self.engine, self.tenant, self.authorize = engine, tenant, authorize
        self.history = history
        self.backend = None
        self._snapshot = None

    def select_backend(self, backend):
        if backend not in ("sqlite", "qdrant") or self.backend is not None:
            raise HTTPException(503, "Assessment evidence backend is unavailable.")
        self.backend = backend

    @staticmethod
    def _serialize(items):
        try:
            if not isinstance(items, list) or len(items) > 12:
                raise ValueError()
            snapshot = json.dumps(items, sort_keys=True, ensure_ascii=True, allow_nan=False)
            if len(snapshot) > 24000:
                raise ValueError()
            return snapshot
        except (TypeError, ValueError, RecursionError):
            raise HTTPException(409, "Assessment evidence snapshot is unavailable.") from None

    def _check(self, c):
        self.authorize(c)
        if self.backend is None:
            raise HTTPException(503, "Assessment evidence backend is unavailable.")
        if self._snapshot is not None:
            try:
                verify_context(c, self.tenant, json.loads(self._snapshot), [], backend=self.backend)
            except EvidenceContextUnavailable:
                raise HTTPException(409, "Reviewed assessment evidence is no longer eligible. Start a new assessment.") from None

    def _remote(self):
        try:
            verify_curated_context(json.loads(self._snapshot) if self._snapshot else [],
                                   self.history,backend=self.backend)
        except EvidenceContextUnavailable:
            raise HTTPException(409,"Reviewed assessment evidence is no longer eligible. Start a new assessment.") from None

    def before_retrieval(self):
        self._remote()
        with self.engine.connect() as c:
            c.exec_driver_sql("BEGIN")
            self._check(c)

    def dispatch(self, items):
        """Bind the exact selected prompt excerpts, then check before transmission."""
        snapshot = self._serialize(items)
        if self._snapshot is None:
            self._snapshot = snapshot
        elif snapshot != self._snapshot:
            raise HTTPException(409, "Assessment evidence changed during generation.")
        self._remote()
        with self.engine.connect() as c:
            c.exec_driver_sql("BEGIN")
            self._check(c)

    def verify_external_result(self):
        """Fresh external evidence check before the caller opens its final transaction."""
        self._remote()

    def verify_result(self, c, items):
        """Verify within the caller's read or persistence transaction.

        Even an abstention must carry the exact bound list. No unbound callback
        result, substituted model evidence or stale reviewed source is returned.
        """
        if self._snapshot is None or self._serialize(items) != self._snapshot:
            raise HTTPException(409, "Assessment result does not match the bound evidence.")
        self._check(c)
