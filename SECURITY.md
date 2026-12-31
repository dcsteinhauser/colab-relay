# Security Policy

## Trust Boundary

`colab-relay` is designed so untrusted or autonomous coding agents inside project workspaces cannot bypass compute caps or execute arbitrary commands on the host machine:

- **Host-side caps and secrets live outside project repos:** `~/colab-relay/caps` and `~/colab-relay/secrets.env` (mode `0600`) are stored outside every linked workspace.
- **Data-only outbox parsing:** Files written to `<project>/.colab_relay/outbox/` (`.batch` and `.json`) are parsed strictly as structured data and validated against regexes and allowlists. Nothing placed in `outbox/` is ever executed on the host.
- **Secret scrubbing:** Only environment variable names listed in `SECRETS_ENV_WHITELIST` are forwarded to remote Colab workers. Values are removed from `job_spec.json` on disk after startup and redacted by `_redact_snippet()` / `_sanitize_text()` in host logs.
- **Artifact extraction safety:** Downloaded artifact tarballs reject non-regular files (symlinks, hardlinks, FIFOs) and canonicalize destination paths against `inbox/<batch>/artifacts/` to prevent path traversal (`../`).
- **No silent tier escalation:** `ALLOW_HIGHER_TIER_FALLBACK=0` is enforced at the host trust boundary.

## Reporting Issues Safely

Never attach or paste any of the following into GitHub issues or pull requests:
- `~/colab-relay/secrets.env`
- `~/colab-relay/state/sessions.json`
- `~/.config/colab-cli/colab.log`
- OAuth bearer tokens (`ya29.*`), proxy tokens, or cookies.
- Your personal GCP project ID or private API keys.

If you discover a security vulnerability, please open a private security advisory on GitHub instead of a public issue.
