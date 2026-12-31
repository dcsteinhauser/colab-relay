# Colab Relay.app (macOS Companion)

Native macOS menu-bar companion app for `colab-relay`. Displays daemon state, live Google Colab Compute Unit balance, hourly burn rate, active/warm VMs, and unfinished batches, and lets you start/stop the daemon or trigger an emergency stop on managed VMs.

## Menu-Bar Icon (Apple Privacy-Indicator Style)

Uses an original geometric compute-chip / bidirectional relay template glyph:
- **Pure monochrome template** — relay running and idle (no active/warm VMs)
- **Tiny green corner dot** — at least one relay-managed Colab VM is active or warm
- **Tiny orange corner dot** — warning (stale heartbeat, auth needed, or rate limit)
- **Dimmed monochrome** — busy/starting (`65%`) or stopped (`35%`)

## Build from Source

Requires macOS 14+, Xcode Command Line Tools (`swiftc`), and `uv` (for `make-icon.py` via Pillow):

```bash
bash macos-app/build.sh
```

Installs to `~/Applications/Colab Relay.app`. Pass a custom destination directory as `$1` if testing without overwriting your installed app.

CLI usage:
```bash
"$HOME/Applications/Colab Relay.app/Contents/MacOS/Colab Relay" --status
```
