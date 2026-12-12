# Sourced by the experiment scripts. Same resolution order as aumambafer/utils/paths.py:
# environment variable, then configs/paths.env, then a default relative to the repository.
_repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_preset() { for v in FER_ROOT FER_PYTHON HF_HOME TMPDIR FER_STATE_DIR; do [ -n "${!v:-}" ] && echo "$v=${!v}"; done; }
_keep="$(_preset)"
if [ -f "$_repo/configs/paths.env" ]; then set -a; . "$_repo/configs/paths.env"; set +a; fi
if [ -n "$_keep" ]; then while IFS= read -r kv; do export "$kv"; done <<< "$_keep"; fi
: "${FER_ROOT:=$(dirname "$_repo")}"
: "${FER_PYTHON:=$(command -v python3)}"
: "${HF_HOME:=$HOME/.cache/huggingface}"
: "${TMPDIR:=/tmp}"
export FER_ROOT FER_PYTHON HF_HOME TMPDIR
unset _repo _keep
unset -f _preset
