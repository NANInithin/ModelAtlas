#!/usr/bin/env bash
set -euo pipefail
umask 077

root=/opt/modelatlas
project=modelatlas-production
domain=modelatlas.naninithin.me
sha=${1:?Missing commit SHA}
registry_user=${2:?Missing registry username}
image=${3:?Missing image digest}
env_file="$root/production.env"
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)

[[ "$sha" =~ ^[a-f0-9]{40}$ ]] || { echo 'Expected a full commit SHA.' >&2; exit 1; }
[[ "$image" =~ ^ghcr\.io/naninithin/modelatlas@sha256:[a-f0-9]{64}$ ]] || {
    echo 'Expected a ModelAtlas GHCR image pinned by digest.' >&2
    exit 1
}
[[ -r "$env_file" ]] || { echo "Create $env_file before deploying." >&2; exit 1; }

exec 9>"$root/deploy.lock"
flock -w 180 9
docker network inspect agentkeireki-edge > /dev/null

previous=
if [[ -f "$root/current" ]]; then
    previous=$(<"$root/current")
    [[ "$previous" == "$root/releases/release."* && -r "$previous/compose.yaml" && -r "$previous/image" ]] || {
        echo 'The current release marker does not point to a complete release.' >&2
        exit 1
    }
fi

mkdir -p "$root/releases"
candidate=$(mktemp -d "$root/releases/release.XXXXXXXX")
cp -- "$source_dir/compose.yaml" "$candidate/compose.yaml"
printf '%s\n' "$image" > "$candidate/image"
printf '%s\n' "$sha" > "$candidate/sha"

DOCKER_CONFIG=$(mktemp -d)
export DOCKER_CONFIG
trap 'rm -rf -- "$DOCKER_CONFIG"' EXIT
docker login ghcr.io --username "$registry_user" --password-stdin

compose() {
    local release=$1
    shift
    MODELATLAS_IMAGE=$(<"$release/image") MODELATLAS_ENV_FILE="$env_file" \
        docker compose --project-name "$project" --env-file "$env_file" \
        --file "$release/compose.yaml" "$@"
}

verify_application() {
    docker run --rm --network agentkeireki-edge --entrypoint python "$image" -c '
import json
from urllib.request import urlopen

base = "http://modelatlas-production:8000"
with urlopen(f"{base}/api/health", timeout=5) as response:
    if json.load(response)["status"] != "ok":
        raise SystemExit("ModelAtlas did not report a healthy status on the edge network")
with urlopen(f"{base}/api/auth/session", timeout=5) as response:
    if json.load(response) != {"email": None}:
        raise SystemExit("ModelAtlas did not report an anonymous app session")
'
}

verify_ingress() {
    local phase=$1
    local status
    for _ in {1..10}; do
        if status=$(curl --noproxy '*' --silent --max-time 8 --output /dev/null \
            --write-out '%{http_code}' --resolve "$domain:443:127.0.0.1" \
            "https://$domain/api/health"); then
            if [[ "$status" == 200 || "$status" == 401 || ( "$phase" == before && "$status" == 502 ) ]]; then
                ingress_status=$status
                return 0
            fi
        fi
        sleep 3
    done
    echo "Expected a ModelAtlas HTTPS response at https://$domain/api/health (got ${status:-000})." >&2
    return 1
}

restore_previous() {
    # Older images rely on Caddy for access control. Roll back to them only
    # while the original Caddy login is still active.
    if [[ -n "$previous" && ( -f "$previous/app-auth" || "$initial_ingress_status" == 401 ) ]]; then
        compose "$previous" up -d --wait --wait-timeout 120 --pull missing
    elif [[ "$initial_ingress_status" == 401 && -r "$root/compose.yaml" && -r "$root/release.env" ]]; then
        # A first CI deployment may replace the earlier manually started Compose project.
        docker compose --project-name "$project" --env-file "$root/release.env" \
            --file "$root/compose.yaml" up -d --wait --wait-timeout 120 --pull never
    else
        compose "$candidate" stop
    fi
}

compose "$candidate" config --quiet
verify_ingress before
initial_ingress_status=$ingress_status
compose "$candidate" pull
if compose "$candidate" up -d --wait --wait-timeout 120 --pull never &&
    verify_application && verify_ingress after &&
    touch "$candidate/app-auth" &&
    printf '%s\n' "$candidate" > "$root/current.new" &&
    mv -f -- "$root/current.new" "$root/current"; then
    printf 'production deployment verified at %s (%s)\n' "$sha" "$image"
else
    compose "$candidate" ps --all || true
    echo 'Release failed verification. Restoring the previous deployment if available.' >&2
    restore_previous || echo 'The previous deployment could not be restored.' >&2
    exit 1
fi
