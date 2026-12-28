# Local development setup

Jarvie uses the personal Python setup from `ai-dev-setup`. [AGENTS.md](../AGENTS.md)
lists the project commands and safeguards. Claude Code imports it through
[CLAUDE.md](../CLAUDE.md).

## Python and Git checks

Install uv, pre-commit, and Gitleaks. From the repository root, run:

```sh
uv sync --project server --locked
pre-commit install
pre-commit run --all-files
pre-commit run --all-files --hook-stage pre-push
```

The commit hooks check Ruff lint and formatting, staged secrets, and file hygiene.
The push hook runs pytest. Run Pyright separately with the command in AGENTS.md. The
existing type errors make it unsuitable as a blocking hook.

## Live API key checks

From the repository root, run the checks in your own terminal with your local keys:

```sh
JARVIE_LIVE_KEYS=1 uv run --project server --locked --no-sync --env-file server/.env \
  pytest server/tests/test_live_keys.py -q -ra
```

If the keys are already exported in your shell, omit `--env-file server/.env`. The
tests skip missing keys and report HTTP status codes without showing response bodies.
A 403 means the key lacks access to that endpoint. For example, a Deepgram key with
limited scopes may work for transcription and lack access to project metadata.
The checks use read-only endpoints. They cover API access and leave voice inference,
Google OAuth, and mail delivery for separate tests.

## Serena

With Docker Desktop running and the `ai-dev-setup` checkout available:

```sh
bash "$AI_DEV_SETUP/scripts/setup-serena.sh" "$PWD"
bash "$AI_DEV_SETUP/scripts/setup-serena.sh" "$PWD" --apply
```

Set `AI_DEV_SETUP` to the absolute path of that checkout. The script uses the
`serena-isolated:local` image and registers Serena for this project in Claude Code
and Codex. Restart open sessions after registration. Codex loads its local
registration when it trusts this checkout.

Serena serves a read-only source snapshot with networking disabled. The snapshot is
refreshed before every tool call, so file changes are visible without a restart.
Claude Code and Codex keep separate Serena memories.
The launcher excludes environment files and agent configuration from the snapshot.

## Docker smoke test

Build the same Dockerfile used for Jarvie's hosted image, with `server/` as the build
context. The context allowlist includes the application, project manifest, and lockfile.

```sh
docker build --tag jarvie-dev:local server
docker run --rm --network none --entrypoint python jarvie-dev:local \
  -c 'import bot; assert callable(bot.bot)'
```

The smoke test imports the voice pipeline in a disposable container. It uses no host
mounts, service credentials, or live services.
