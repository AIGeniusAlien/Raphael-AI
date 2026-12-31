#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
: "${DATABASE_URL:?Set a dedicated synthetic SQLite database URL}"
if [ "${RAPHAEL_DEV_PORTAL:-0}" != 1 ] || [ "${RAPHAEL_DEV_SYNTHETIC_ONLY:-0}" != 1 ]; then
  echo 'Staging requires explicit synthetic portal flags.' >&2
  exit 2
fi
bind_host="${RAPHAEL_BIND_HOST:-127.0.0.1}"
case "$bind_host" in
  127.0.0.1|::1|localhost) ;;
  *)
    # A network-reachable bind may serve only the patient-only candidate scope.
    # Issue names are printed; configuration values and keys never are.
    python -m dev_hosting check
    # Create owner-only state directories on the operator's durable volume.
    # Existing directories are left unchanged and are verified at startup.
    for state in "$(dirname "${DATABASE_URL#sqlite:///}")" "$(dirname "$RAPHAEL_RELEASE_PAUSE_FILE")"; do
      [ -d "$state" ] || mkdir -p -m 700 "$state"
    done
    ;;
esac
python -m dev_runtime migrate --database-url "$DATABASE_URL"
exec python -m uvicorn main:app --host "$bind_host" --port "${PORT:-8000}"
