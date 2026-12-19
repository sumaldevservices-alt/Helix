#!/usr/bin/env bash
# Helix Agent installer — one command, no manual clone or cd.
#
#   curl -fsSL https://raw.githubusercontent.com/sumaldevservices-alt/Helix/main/install.sh | bash
#
# Installs Helix into ~/.helix/app, adds a `helix` launcher to ~/.helix/bin,
# updates your shell PATH and (on a fresh install) launches `helix setup`.
#
# Environment overrides:
#   HELIX_INSTALL_ROOT  installation root (default: ~/.helix)
#   HELIX_REPO_URL      git repository URL
#   HELIX_BRANCH        branch or tag to install (default: main)
#   HELIX_PYTHON        Python 3.10+ interpreter to use
#   HELIX_NO_SETUP=1    skip launching the setup wizard at the end

set -euo pipefail

REPO_URL="${HELIX_REPO_URL:-https://github.com/sumaldevservices-alt/Helix.git}"
BRANCH="${HELIX_BRANCH:-main}"
INSTALL_ROOT="${HELIX_INSTALL_ROOT:-$HOME/.helix}"
APP_DIR="$INSTALL_ROOT/app"
BIN_DIR="$INSTALL_ROOT/bin"
RUN_SETUP=1
UNINSTALL=0
if [ "${HELIX_NO_SETUP:-0}" = "1" ]; then RUN_SETUP=0; fi

if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
  GOLD=$'\033[38;2;255;215;0m'; AMBER=$'\033[38;2;255;191;0m'
  BRONZE=$'\033[38;2;205;127;50m'; MUTED=$'\033[38;2;139;134;130m'
  TEXT=$'\033[38;2;255;248;220m'; GREEN=$'\033[38;2;61;214;140m'
  RED=$'\033[38;2;248;113;113m'; BOLD=$'\033[1m'; DIM=$'\033[2m'; RST=$'\033[0m'
else
  GOLD=""; AMBER=""; BRONZE=""; MUTED=""; TEXT=""; GREEN=""; RED=""; BOLD=""; DIM=""; RST=""
fi

say() { printf '  %s\n' "$*"; }
step() { printf '\n%s%s%s\n' "${AMBER}${BOLD}" "$*" "${RST}"; }
ok() { printf '  %s✓%s %s\n' "${GREEN}" "${RST}" "$*"; }
warn() { printf '  %s▲%s %s\n' "${AMBER}" "${RST}" "$*"; }
fail() { printf '  %s✗%s %s\n' "${RED}" "${RST}" "$*" >&2; exit 1; }

usage() {
  cat <<EOF
Helix Agent installer

  --branch NAME    Branch or tag to install (default: main)
  --dir PATH       Installation root (default: ~/.helix)
  --no-setup       Do not launch the setup wizard after installing
  --uninstall      Remove Helix (keeps your config, sessions and memory)
  --help           Show this help

One-liner:
  curl -fsSL $REPO_URL_RAW_INSTALL | bash
EOF
}
REPO_URL_RAW_INSTALL="https://raw.githubusercontent.com/sumaldevservices-alt/Helix/${BRANCH}/install.sh"

while [ $# -gt 0 ]; do
  case "$1" in
    --branch) BRANCH="${2:?missing value for --branch}"; shift 2 ;;
    --branch=*) BRANCH="${1#*=}"; shift ;;
    --dir) INSTALL_ROOT="${2:?missing value for --dir}"; shift 2 ;;
    --dir=*) INSTALL_ROOT="${1#*=}"; shift ;;
    --no-setup) RUN_SETUP=0; shift ;;
    --uninstall) UNINSTALL=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) fail "unknown option: $1 (try --help)" ;;
  esac
done
APP_DIR="$INSTALL_ROOT/app"
BIN_DIR="$INSTALL_ROOT/bin"
CONFIG_FILE="${HELIX_HOME:-$INSTALL_ROOT}/config.json"

printf '\n%s%s  ☤  HELIX AGENT%s %sinstaller%s\n\n' "${GOLD}" "${BOLD}" "${RST}" "${DIM}" "${RST}"

if [ "$UNINSTALL" = "1" ]; then
  rm -f "$BIN_DIR/helix"
  rm -rf "$APP_DIR"
  ok "Helix removed from $INSTALL_ROOT (config, sessions and memory were kept)"
  say "${DIM}Remove ${INSTALL_ROOT} entirely if you also want to delete your data.${RST}"
  exit 0
fi

# ── 1. Python 3.10+ ──────────────────────────────────────────────────────────
step "Python"
PYTHON_BIN=""
for candidate in "${HELIX_PYTHON:-}" python3 python3.13 python3.12 python3.11 python3.10 python; do
  [ -n "$candidate" ] || continue
  command -v "$candidate" >/dev/null 2>&1 || continue
  if "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v "$candidate")"
    break
  fi
done
if [ -z "$PYTHON_BIN" ]; then
  fail "Python 3.10+ was not found.
    macOS:  brew install python
    Ubuntu: sudo apt update && sudo apt install python3
    Then run this installer again."
fi
ok "Using $("$PYTHON_BIN" --version 2>&1) ($PYTHON_BIN)"

# ── 2. Fetch Helix ───────────────────────────────────────────────────────────
step "Download"
mkdir -p "$INSTALL_ROOT"
if command -v git >/dev/null 2>&1; then
  if [ -d "$APP_DIR/.git" ]; then
    say "${DIM}Updating existing checkout in $APP_DIR${RST}"
    git -C "$APP_DIR" fetch --depth 1 origin "$BRANCH" --quiet \
      || fail "could not fetch branch '$BRANCH' from $REPO_URL"
    git -C "$APP_DIR" checkout --quiet -B "$BRANCH" FETCH_HEAD
  else
    [ -d "$APP_DIR" ] && rm -rf "$APP_DIR"
    say "${DIM}Cloning $REPO_URL ($BRANCH)${RST}"
    git clone --quiet --depth 1 --branch "$BRANCH" "$REPO_URL" "$APP_DIR" \
      || fail "could not clone $REPO_URL. Check your network and that the repository is public."
  fi
else
  if ! command -v curl >/dev/null 2>&1 || ! command -v tar >/dev/null 2>&1; then
    fail "Need git, or curl + tar, to download Helix. Install git and try again."
  fi
  TARBALL="${REPO_URL%.git}/archive/refs/heads/${BRANCH}.tar.gz"
  TMP_DIR="$(mktemp -d)"
  say "${DIM}Downloading $TARBALL${RST}"
  curl -fsSL "$TARBALL" | tar -xz -C "$TMP_DIR" --strip-components=1 \
    || { rm -rf "$TMP_DIR"; fail "could not download Helix from GitHub"; }
  rm -rf "$APP_DIR"
  mv "$TMP_DIR" "$APP_DIR"
fi
ok "Helix source ready in $APP_DIR"

# ── 3. Launcher ──────────────────────────────────────────────────────────────
step "Launcher"
mkdir -p "$BIN_DIR"
cat > "$BIN_DIR/helix" <<EOF
#!/usr/bin/env sh
# Helix Agent launcher (generated by install.sh)
export PYTHONPATH="$APP_DIR\${PYTHONPATH:+:\$PYTHONPATH}"
exec "$PYTHON_BIN" -m helix "\$@"
EOF
chmod +x "$BIN_DIR/helix"
VERSION="$("$BIN_DIR/helix" --version 2>/dev/null || true)"
[ -n "$VERSION" ] || fail "the launcher was created but could not start Helix"
ok "Installed $VERSION at $BIN_DIR/helix"

# ── 4. PATH ──────────────────────────────────────────────────────────────────
step "Shell PATH"
add_path_line() {
  # $1 = rc file, $2 = line, $3 = optional shell name
  local rc="$1" line="$2"
  mkdir -p "$(dirname "$rc")"
  if [ -f "$rc" ] && grep -qF "$BIN_DIR" "$rc" 2>/dev/null; then
    say "${DIM}Already present in $rc${RST}"
    return 0
  fi
  {
    printf '\n# >>> helix >>>
%s
# <<< helix <<<\n' "$line"
  } >> "$rc"
  say "Added $BIN_DIR to $rc"
}

SHELL_NAME="$(basename "${SHELL:-bash}")"
case "$SHELL_NAME" in
  zsh)
    add_path_line "$HOME/.zshrc" "export PATH=\"$BIN_DIR:\$PATH\""
    ;;
  fish)
    add_path_line "$HOME/.config/fish/config.fish" "fish_add_path \"$BIN_DIR\""
    ;;
  *)
    add_path_line "$HOME/.bashrc" "export PATH=\"$BIN_DIR:\$PATH\""
    ;;
esac
export PATH="$BIN_DIR:$PATH"

# ── 5. Setup wizard ──────────────────────────────────────────────────────────
if [ "$RUN_SETUP" = "1" ]; then
  if [ -f "$CONFIG_FILE" ]; then
    step "Setup"
    ok "Existing configuration found at $CONFIG_FILE (run \`helix setup\` to change it)"
  elif [ -t 0 ] && [ -t 1 ]; then
    step "Setup"
    say "${DIM}Starting the setup wizard...${RST}"
    "$BIN_DIR/helix" setup || warn "setup was not completed; run \`helix setup\` when ready"
  else
    step "Setup"
    say "${DIM}Run \`helix setup\` after the installer finishes (no interactive terminal detected).${RST}"
  fi
fi

printf '\n%s── Helix Agent installed %s──%s\n' "${BRONZE}" "$(printf '─%.0s' $(seq 1 36))" "${RST}"
say "${DIM}launcher:${RST}  $BIN_DIR/helix"
say "${DIM}source:${RST}    $APP_DIR"
printf '\n'
ok "Open a new terminal (or run: source ~/.bashrc) and start chatting:"
say "  ${GOLD}${BOLD}helix${RST}"
say "${DIM}Update later with: helix update${RST}"
printf '\n'
