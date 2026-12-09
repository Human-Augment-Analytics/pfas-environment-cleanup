[[ $- == *i* ]] || return 0

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/.venv/bin/activate"
source "$REPO_ROOT/mccloskey/aliases.bash"

alias pfas="$REPO_ROOT/pf_cli"

eval "$(register-python-argcomplete \
    --external-argcomplete-script "$REPO_ROOT/pf_cli" \
    pfas)"

git status

