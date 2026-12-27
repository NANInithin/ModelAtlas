# Deploy ModelAtlas on UpCloud

ModelAtlas uses the `modelatlas-production` Compose project on `friday`. The container serves the frontend and API on `agentkeireki-edge` at `modelatlas-production:8000`. AgentKeireki's existing staging Caddy terminates public HTTPS for `modelatlas.naninithin.me`. The Compose project publishes zero host ports and keeps its cache in `modelatlas-production_cache`.

CI builds and smoke-tests the image after the backend, frontend and deployment checks pass on `main`. It publishes the tested container to `ghcr.io/naninithin/modelatlas` and records its digest in the successful CI run. The manual **Deploy** workflow uses that digest and joins the tailnet for the duration of the deploy. The server checks the HTTPS login challenge before starting the candidate and verifies the container and login again before recording the release.

## One-time server and Caddy setup

Run the server commands as `naninithin` through the operator's usual Tailscale connection. Reuse Docker, Compose and the existing Docker network.

```bash
docker info --format '{{.Architecture}}'
docker compose version
docker network inspect agentkeireki-edge --format '{{.Name}}'
sudo install -d -m 0750 -o "$(id -un)" -g "$(id -gn)" /opt/modelatlas
if [ ! -e /opt/modelatlas/production.env ]; then
    (umask 077; printf '%s\n' 'MODELATLAS_CORS_ORIGINS=https://modelatlas.naninithin.me' \
        > /opt/modelatlas/production.env)
fi
```

The environment file follows [the template](modelatlas.env.example). In a BYOK deployment, leave the server LLM credentials and `MODELATLAS_BYOK_ALLOW_PRIVATE` unset. Set `HF_TOKEN` only if you want to use an account's Hugging Face quota or access its gated models.

1. Point `modelatlas.naninithin.me` at the UpCloud public IP in DNS.
2. Keep the full app behind the Caddy login for trusted users. The current paper and blog fetcher accepts user-provided URLs, and the cache deletion route has no application authentication.
3. Generate the site's bcrypt password hash using `caddy hash-password` inside the shared staging Caddy container. Save the line `modelatlas-admin HASH` in `/config/modelatlas-users.caddy` inside that container with mode `0600`. The `/config` volume persists this file. Keep the hash and password out of Git.
4. Append [the ModelAtlas site block](modelatlas.caddy) to AgentKeireki's tracked `infra/caddy/Caddyfile`. Compare the tracked host configuration with live Caddy, preserve the existing routes, validate the candidate, and gracefully reload the same shared Caddy instance. In case the running container has an older single-file mount, feed the validated candidate to Caddy from the host file. Use the [AgentKeireki infrastructure procedure](https://github.com/NANInithin/AgentKeireki/blob/main/docs/upcloud-staging-production-runbook.md).

## One-time GitHub and Tailscale setup

1. In **ModelAtlas → Settings → Environments**, create `production` and restrict it to `main`.
2. Create a ModelAtlas Tailscale federated identity with the `auth_keys` scope and `tag:github-deploy`. Use subject `repo:NANInithin@77537690/ModelAtlas@1494980071:environment:production` and require `ref=refs/heads/main`. The existing deploy tag should be allowed to reach `friday` on TCP 22 only. [Tailscale GitHub Action](https://tailscale.com/docs/integrations/github/github-action)
3. Generate a dedicated ModelAtlas SSH key and add its public key with `restrict` to `naninithin`'s `~/.ssh/authorized_keys` on `friday`. Pin the server's existing SSH host key for the exact Tailscale hostname or IP the workflow will use. Obtain it from the server through your existing verified operator connection.
4. Set these GitHub Actions settings for ModelAtlas:

   | Kind | Name | Value |
   | --- | --- | --- |
   | Production secret | `TS_OAUTH_CLIENT_ID` | ModelAtlas Tailscale federated identity client ID |
   | Production secret | `TS_AUDIENCE` | That identity's audience |
   | Production secret | `DEPLOY_SSH_KEY` | Dedicated ModelAtlas SSH private key |
   | Production secret | `DEPLOY_SSH_KNOWN_HOSTS` | Verified known-hosts line for the Tailscale address |
   | Repository variable | `UPCLOUD_TAILSCALE_HOST` | Optional. Defaults to `100.124.79.120` |
   | Repository variable | `UPCLOUD_ARCH` | Set to `arm64` if Docker reports `arm64` or `aarch64`. The default image is `amd64` |

CI and Deploy use their GitHub job tokens for GHCR. If the GHCR package already exists, grant this repository Actions access in the package settings.

## Deploy a release

1. Merge the changes into `main` and wait for **CI → Verify and publish image**. Take the full commit SHA from the successful run. If the release artifact expired, run **CI** manually on `main` to publish a fresh verified digest.
2. In **Actions → Deploy**, enable the workflow if it was previously disabled. Choose **Run workflow**, select `main`, enter the verified SHA, and type `deploy-production` in the confirmation field. The SHA must match the current `main` commit and have a successful publish artifact.
3. Confirm the job prints `production deployment verified at <SHA>`. Open the site, sign in through Caddy, load a preset, and use **Test connection** with your BYOK settings. Verify a known model or paper analysis as appropriate.

The deployment uses a server-side lock and pulls the CI image by digest. If activation or verification fails, the script attempts to restore the previous Compose release, or stops the candidate on the first deploy. The cache volume stays attached to the same Compose project. Caddy configuration changes use the separate shared ingress procedure above.
