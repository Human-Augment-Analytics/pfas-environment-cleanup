[[ $- == *i* ]] || return 0

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/.venv/bin/activate"
source "$REPO_ROOT/mccloskey/aliases.bash"

alias pfas="$REPO_ROOT/pf_cli"

if command -v register-python-argcomplete >/dev/null 2>&1; then
    eval "$(register-python-argcomplete pfas)"
fi

git status
