#!/usr/bin/env bash
set -euo pipefail
umask 077

: "${DEPLOY_SSH_KEY:?Set the ModelAtlas DEPLOY_SSH_KEY secret}"
: "${DEPLOY_SSH_KNOWN_HOSTS:?Set the ModelAtlas DEPLOY_SSH_KNOWN_HOSTS secret}"
: "${GHCR_TOKEN:?Missing GHCR token}"
[[ "$DEPLOY_HOST" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ ]]

ssh_dir=$(mktemp -d)
remote_dir=
cleanup() {
    if [[ "$remote_dir" =~ ^/tmp/modelatlas\.[a-zA-Z0-9]+$ ]]; then
        "${connection[@]}" "rm -f -- '$remote_dir/remote-deploy.sh' '$remote_dir/compose.yaml'; rmdir -- '$remote_dir'" \
            </dev/null || true
    fi
    rm -f -- "$ssh_dir/key" "$ssh_dir/known_hosts"
    rmdir -- "$ssh_dir"
}
trap cleanup EXIT
printf '%s\n' "$DEPLOY_SSH_KEY" > "$ssh_dir/key"
printf '%s\n' "$DEPLOY_SSH_KNOWN_HOSTS" > "$ssh_dir/known_hosts"
unset DEPLOY_SSH_KEY DEPLOY_SSH_KNOWN_HOSTS

connection=(ssh -T -F /dev/null -i "$ssh_dir/key" -o BatchMode=yes -o IdentitiesOnly=yes
    -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$ssh_dir/known_hosts"
    -o GlobalKnownHostsFile=/dev/null -o ConnectTimeout=20 "naninithin@$DEPLOY_HOST")

remote_dir=$("${connection[@]}" 'mktemp -d /tmp/modelatlas.XXXXXXXXXX' </dev/null)
[[ "$remote_dir" =~ ^/tmp/modelatlas\.[a-zA-Z0-9]+$ ]]
tar -C deploy -cf - remote-deploy.sh compose.yaml | "${connection[@]}" "tar -xf - -C '$remote_dir'"

printf -v command 'bash %q %q %q %q' "$remote_dir/remote-deploy.sh" \
    "$DEPLOY_SHA" "$GITHUB_ACTOR" "$DEPLOY_IMAGE"
"${connection[@]}" "$command" <<< "$GHCR_TOKEN"
