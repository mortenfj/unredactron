#!/usr/bin/env bash
# Install the private-data guard as this clone's git pre-commit hook.
#   scripts/install-hooks.sh
# Re-running is safe. An existing foreign pre-commit hook is kept as pre-commit.local
# and still runs first.
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
HOOKS="$(cd "$ROOT" && git rev-parse --git-path hooks)"
case "$HOOKS" in /*) ;; *) HOOKS="$ROOT/$HOOKS" ;; esac
mkdir -p "$HOOKS"
HOOK="$HOOKS/pre-commit"
MARK="# unredactron check_private hook"

if [ -f "$HOOK" ] && ! grep -q "$MARK" "$HOOK"; then
  mv "$HOOK" "$HOOKS/pre-commit.local"
  echo "kept existing hook as $HOOKS/pre-commit.local"
fi

cat >"$HOOK" <<EOF
#!/usr/bin/env bash
$MARK
set -e
HOOKS_DIR="\$(dirname "\$0")"
if [ -x "\$HOOKS_DIR/pre-commit.local" ]; then "\$HOOKS_DIR/pre-commit.local" "\$@"; fi
cd "\$(git rev-parse --show-toplevel)"
exec python3 scripts/check_private.py
EOF
chmod +x "$HOOK"
echo "installed $HOOK (runs scripts/check_private.py on every commit)"
