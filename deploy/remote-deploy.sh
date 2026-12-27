#!/usr/bin/env bash
# Activate a ModelAtlas release on the host.
#
# .github/workflows/deploy.yml pipes this file over SSH
# (`ssh host "bash -s -- <tarball> <app-root> <service> <health-url>" < this-file`),
# so the script that runs is the one from the commit being deployed. Nothing has
# to be installed on the host for it except the shared venv and the systemd unit.
#
# Layout it expects (created once by the server setup):
#   <app-root>/venv        shared Python 3.12 venv
#   <app-root>/releases/   one directory per deploy
#   <app-root>/current     symlink to the live release
#   <app-root>/incoming/   uploaded tarballs
#
# The release tarball holds backend/ (source, without tests), frontend/dist
# (built static site) and REVISION (the commit sha).
set -euo pipefail
# Caddy runs as another user and reads the static files straight from the release.
umask 022

log() { printf '[deploy] %s\n' "$*"; }
die() { log "$*"; exit 1; }

TARBALL="${1:-}"
APP_ROOT="${2:-/srv/modelatlas}"
SERVICE="${3:-modelatlas-api.service}"
HEALTH_URL="${4:-http://127.0.0.1:8000/api/health}"
KEEP_RELEASES="${KEEP_RELEASES:-5}"
HEALTH_ATTEMPTS="${HEALTH_ATTEMPTS:-30}"
HEALTH_INTERVAL="${HEALTH_INTERVAL:-2}"

[[ -n "$TARBALL" ]] || die "usage: bash -s -- <release.tar.gz> [app-root] [service] [health-url]"
[[ "$TARBALL" == /* ]] || die "release tarball must be an absolute path: $TARBALL"
[[ -f "$TARBALL" ]] || die "release tarball not found: $TARBALL"
[[ "$APP_ROOT" == /* && "$APP_ROOT" != *[[:space:]]* ]] || die "app root must be an absolute path without whitespace: $APP_ROOT"
[[ "$SERVICE" =~ ^[A-Za-z0-9][A-Za-z0-9._@-]*(\.service)?$ ]] || die "unexpected systemd unit name: $SERVICE"
[[ "$KEEP_RELEASES" =~ ^[0-9]+$ ]] || die "KEEP_RELEASES must be a number: $KEEP_RELEASES"
[[ "$HEALTH_ATTEMPTS" =~ ^[1-9][0-9]*$ ]] || die "HEALTH_ATTEMPTS must be a positive number: $HEALTH_ATTEMPTS"
[[ "$HEALTH_INTERVAL" =~ ^[0-9]+$ ]] || die "HEALTH_INTERVAL must be a number of seconds: $HEALTH_INTERVAL"

RELEASES="$APP_ROOT/releases"
VENV="$APP_ROOT/venv"
CURRENT="$APP_ROOT/current"

[[ -x "$VENV/bin/python" ]] || die "missing $VENV/bin/python: run the one-time server setup first"
systemctl cat "$SERVICE" > /dev/null 2>&1 || die "systemd unit $SERVICE is not installed: run the one-time server setup first"

release_id="$(basename "$TARBALL" .tar.gz)"
[[ "$release_id" =~ ^[A-Za-z0-9._-]+$ ]] || die "unexpected release name: $release_id"
if grep -Eq '(^/|(^|/)\.\.(/|$))' < <(tar -tzf "$TARBALL"); then
  die "release tarball contains an absolute or parent path"
fi

mkdir -p "$RELEASES"
new_release="$RELEASES/${release_id}-$(date -u +%Y%m%d%H%M%S)"
previous=""
if [[ -L "$CURRENT" ]]; then
  previous="$(readlink -f "$CURRENT" || true)"
fi

log "extracting $release_id into $new_release"
mkdir -p "$new_release"
tar -xzf "$TARBALL" -C "$new_release"
[[ -f "$new_release/backend/main.py" ]] || die "release has no backend/main.py"
[[ -f "$new_release/frontend/dist/index.html" ]] || die "release has no frontend/dist/index.html"
[[ -f "$new_release/REVISION" ]] || die "release has no REVISION marker"

# One shared venv for every release: dependencies are refreshed from the
# release's requirements before the switch. A rollback therefore runs the
# previous code with the newest requirements.
log "installing backend requirements into $VENV"
if command -v uv > /dev/null 2>&1; then
  uv pip install --quiet --python "$VENV/bin/python" -r "$new_release/backend/requirements.txt"
else
  "$VENV/bin/python" -m pip install --quiet -r "$new_release/backend/requirements.txt"
fi

restart_service() { sudo -n systemctl restart "$SERVICE"; }

log "switching $CURRENT to $(basename "$new_release")"
rm -f "$APP_ROOT/.current.next"
ln -s "$new_release" "$APP_ROOT/.current.next"
mv -Tf "$APP_ROOT/.current.next" "$CURRENT"

log "restarting $SERVICE"
restart_service

log "waiting for $HEALTH_URL"
healthy=0
for _ in $(seq 1 "$HEALTH_ATTEMPTS"); do
  if curl -fsS --max-time 5 "$HEALTH_URL" > /dev/null 2>&1; then
    healthy=1
    break
  fi
  sleep "$HEALTH_INTERVAL"
done

if [[ "$healthy" != 1 ]]; then
  log "health check failed"
  if [[ -n "$previous" && -d "$previous" ]]; then
    log "rolling back to $(basename "$previous")"
    rm -f "$APP_ROOT/.current.rollback"
    ln -s "$previous" "$APP_ROOT/.current.rollback"
    mv -Tf "$APP_ROOT/.current.rollback" "$CURRENT"
    restart_service || log "rollback restart failed; the service needs manual attention"
  else
    log "no previous release to roll back to"
  fi
  exit 1
fi

# Keep the newest releases plus whatever is live; never touch the live one.
current_target="$(readlink -f "$CURRENT" || true)"
mapfile -t releases < <(find "$RELEASES" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' | sort -rn | cut -d' ' -f2-)
index=0
for dir in ${releases[@]+"${releases[@]}"}; do
  index=$((index + 1))
  if (( index <= KEEP_RELEASES )) || [[ "$dir" == "$current_target" ]]; then
    continue
  fi
  log "removing old release $(basename "$dir")"
  rm -rf -- "$dir"
done

rm -f -- "$TARBALL"
log "revision $(cat "$new_release/REVISION") is live"