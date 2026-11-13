#!/usr/bin/env bash
# Copy the repo's existing data into the Compose named volumes, so the stack starts with the
# same index (no re-embedding, no re-OCR, no Gemini calls).
#
#   scripts/seed_volumes.sh [--force [--yes]] [--hf-cache] [--help]
#
#   data/chroma     -> search volume     /app/data/chroma
#   data/ocr_cache  -> documents volume  /app/data/ocr_cache
#   sources/        -> documents volume  /app/sources   (dot-files like .titles.json included)
#   data/askncu.db  -> feedback volume   /app/data/askncu.db
#   --hf-cache      -> search volume     /app/hf-cache/hub/models--<org>--<name> (saves a ~2 GB
#                      download). The model is SEARCH_EMBEDDING_MODEL if set in your shell,
#                      else BAAI/bge-m3. The hub folder is HF_HUB_CACHE, else HF_HOME/hub, else
#                      ~/.cache/huggingface/hub. Only that one model folder is mounted
#                      (read-only), never the rest of the Hugging Face folder (it may hold a
#                      token). Skipped, with a note, if the model is not cached on the host.
#
# BEFORE YOU RUN IT
# - Stop the stack (`docker compose stop`) and any host-run search or feedback service: copying
#   under a running service corrupts Chroma. The script refuses if the project has running
#   containers, or if something answers /health on 127.0.0.1:8003 (search) or :8005 (feedback).
# - Every host source (data/chroma, data/ocr_cache, sources/) must exist, or it refuses, so a
#   volume is never left half-replaced. data/askncu.db may be missing on a first seed (nothing
#   to copy) but not with --force. The hf cache is the only optional source.
#
# TARGETS
# - A target that is not empty is refused. --force replaces it: the copy goes to "<target>.new"
#   first (for /app/sources, to a hidden folder inside it) and replaces the old data only after
#   the copy succeeded. --force asks you to type the project name when run in a terminal;
#   pass --yes to skip that (needed when there is no terminal).
#
# PROJECT
# - The project is `askncu`, the `name:` in compose.yaml. This script ignores .env, so a
#   COMPOSE_PROJECT_NAME written there has no effect; one exported in your shell does (only for
#   testing with a throwaway project). It prints the project before it does anything.
# - Files are copied by the service's own image, so they end up owned by uid 10001, the user
#   the services run as.
set -euo pipefail

cd "$(dirname "$0")/.."
FORCE=0
YES=0
HF=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    --yes) YES=1 ;;
    --hf-cache) HF=1 ;;
    -h | --help) awk 'NR > 1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg (try --help)" >&2; exit 2 ;;
  esac
done

PROJECT="${COMPOSE_PROJECT_NAME:-askncu}"
if [ -z "$PROJECT" ]; then
  echo "COMPOSE_PROJECT_NAME is empty; refusing to guess a project." >&2
  exit 2
fi
export COMPOSE_PROJECT_NAME="$PROJECT"
echo "Seeding volumes of Compose project '$PROJECT'."
# Seeding needs no secrets: do not read the repo .env (an empty env file is enough).
COMPOSE=(docker compose --env-file /dev/null -f compose.yaml)

# ---- 1. host sources: all there, or nothing happens ----
for d in data/chroma data/ocr_cache sources; do
  if [ ! -d "$d" ]; then
    echo "Refusing: $d is missing on the host. Nothing was changed." >&2
    exit 1
  fi
done
if [ ! -f data/askncu.db ] && [ "$FORCE" = 1 ]; then
  echo "Refusing: data/askncu.db is missing, so --force would leave the volume's old feedback database in place. Nothing was changed." >&2
  exit 1
fi

HF_MODEL="${SEARCH_EMBEDDING_MODEL:-BAAI/bge-m3}"
if [ "$HF" = 1 ]; then
  case "$HF_MODEL" in
    *[!A-Za-z0-9._/-]* | */*/* | /* | */ | "")
      echo "Refusing: SEARCH_EMBEDDING_MODEL='$HF_MODEL' is not an <org>/<name> model id." >&2
      exit 2 ;;
  esac
  HF_REPO="models--${HF_MODEL//\//--}"
  HF_HUB="${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}}"
fi

# ---- 2. Docker reachable, nothing of the project running ----
ERR_FILE="$(mktemp)"
trap 'rm -f "$ERR_FILE"' EXIT
if ! RUNNING="$("${COMPOSE[@]}" ps -q 2>"$ERR_FILE")"; then
  echo "Couldn't ask Docker about project '$PROJECT' (is Docker running?):" >&2
  sed 's/^/  /' "$ERR_FILE" >&2
  exit 1
fi
if [ -n "$RUNNING" ]; then
  echo "Refusing: project '$PROJECT' has running containers. Run 'docker compose stop' first (volumes are kept)." >&2
  exit 1
fi

# ---- 3. no host-run service holding data/chroma or the db ----
host_answers() { # PORT
  if command -v curl > /dev/null 2>&1; then
    curl -s --max-time 2 -o /dev/null "http://127.0.0.1:$1/health"
  else
    (exec 3<> "/dev/tcp/127.0.0.1/$1") 2> /dev/null
  fi
}
for pair in "8003:search" "8005:feedback"; do
  if host_answers "${pair%%:*}"; then
    echo "Refusing: something answers on 127.0.0.1:${pair%%:*} (${pair##*:}). A host-run service keeps data/chroma or the feedback db open; stop it first." >&2
    exit 1
  fi
done

# run_in SERVICE HOST_PATH_OR_EMPTY SHELL_SCRIPT : runs the script in the service's image
# with the host path mounted read-only at /seed (volumes of the service are mounted too).
run_in() {
  local service="$1" host="$2" script="$3"
  local mount=()
  if [ -n "$host" ]; then mount=(-v "$host:/seed:ro"); fi
  "${COMPOSE[@]}" run --rm --no-deps -T ${mount[@]+"${mount[@]}"} --entrypoint sh "$service" -c "$script"
}

# ---- 4. targets empty (unless --force) ----
# The inner check exits 3 for "not empty"; anything else is a failure to check.
check_empty() { # SERVICE DIR...
  local service="$1"; shift
  local dir rc
  for dir in "$@"; do
    if [ "$FORCE" = 1 ]; then continue; fi
    rc=0
    run_in "$service" "" "[ -z \"\$(ls -A '$dir' 2>/dev/null)\" ] || exit 3" || rc=$?
    case "$rc" in
      0) ;;
      3) echo "Refusing: $service:$dir is not empty. Nothing was changed. (--force replaces it.)" >&2
         exit 1 ;;
      *) echo "Couldn't check $service:$dir (is Docker running / did the image build?). Nothing was changed." >&2
         exit 1 ;;
    esac
  done
}

check_empty search /app/data/chroma
check_empty documents /app/data/ocr_cache /app/sources
check_empty feedback /app/data
if [ "$HF" = 1 ]; then check_empty search "/app/hf-cache/hub/$HF_REPO"; fi

# ---- 5. confirm --force ----
if [ "$FORCE" = 1 ] && [ "$YES" = 0 ]; then
  if [ -t 0 ]; then
    echo "--force replaces the data in the volumes of project '$PROJECT'."
    printf "Type the project name to continue: "
    read -r answer
    if [ "$answer" != "$PROJECT" ]; then echo "Not confirmed. Nothing was changed." >&2; exit 1; fi
  else
    echo "Refusing: --force needs a typed confirmation, and there is no terminal. Add --yes to confirm." >&2
    exit 1
  fi
fi

# ---- 6. copy ----
# swap_script TARGET MODE SOURCE_CMD : shell that fills a staging folder with SOURCE_CMD and
# replaces TARGET with it only once that worked.
#   MODE sibling: staging is "<target>.new", swapped in with mv (the old one is kept as
#                 "<target>.old" until the swap is done).
#   MODE root:    TARGET is a volume's mount point, which can't be renamed; staging is
#                 "<target>/.seed-new"; the old entries move to "<target>/.seed-old", the new
#                 content moves up, and only then is ".seed-old" deleted.
swap_script() {
  local t="$1" mode="$2" fill="$3"
  if [ "$mode" = sibling ]; then
    cat <<EOF
set -e
t='$t'
if [ -d "\$t.old" ] && [ ! -e "\$t" ]; then mv "\$t.old" "\$t"; fi   # an interrupted swap
rm -rf "\$t.new" "\$t.old"
mkdir -p "\$t.new"
$fill
[ -e "\$t" ] && mv "\$t" "\$t.old"
mv "\$t.new" "\$t"
rm -rf "\$t.old"
EOF
  else
    cat <<EOF
set -e
t='$t'
n="\$t/.seed-new"
o="\$t/.seed-old"
# an interrupted swap: put the old entries back before starting over
if [ -d "\$o" ]; then
  find "\$o" -mindepth 1 -maxdepth 1 -exec mv {} "\$t/" \;
  rmdir "\$o"
fi
rm -rf "\$n"
mkdir -p "\$n"
$fill
mkdir "\$o"
find "\$t" -mindepth 1 -maxdepth 1 ! -name .seed-new ! -name .seed-old -exec mv {} "\$o/" \;
find "\$n" -mindepth 1 -maxdepth 1 -exec mv {} "\$t/" \;
rmdir "\$n"
rm -rf "\$o"
EOF
  fi
}

# copy SERVICE HOST_DIR TARGET_DIR MODE : replace TARGET_DIR's content with HOST_DIR's
copy() {
  local service="$1" host="$2" target="$3" mode="$4" dest
  echo "Copying $host -> $service:$target"
  if [ "$mode" = sibling ]; then dest="\"\$t.new\""; else dest="\"\$n\""; fi
  run_in "$service" "$(cd "$host" && pwd)" "$(swap_script "$target" "$mode" "cp -a /seed/. $dest/")"
}

copy search data/chroma /app/data/chroma sibling
copy documents data/ocr_cache /app/data/ocr_cache sibling
copy documents sources /app/sources root

if [ -f data/askncu.db ]; then
  echo "Copying data/askncu.db -> feedback:/app/data/askncu.db"
  # to a temp name first, then mv: a failed copy never leaves a truncated database
  run_in feedback "$(pwd)/data" "set -e
    rm -f /app/data/.askncu.db.tmp
    cp /seed/askncu.db /app/data/.askncu.db.tmp
    rm -f /app/data/askncu.db-wal /app/data/askncu.db-shm
    mv -f /app/data/.askncu.db.tmp /app/data/askncu.db"
else
  echo "Skipping data/askncu.db (not found; the feedback volume starts empty)."
fi

if [ "$HF" = 1 ]; then
  if [ -f "$HF_HUB/$HF_REPO/refs/main" ]; then
    echo "Copying the $HF_MODEL model from $HF_HUB/$HF_REPO (about 2 GB)..."
    # Only this model's folder is mounted. Its snapshot files are relative symlinks into its
    # own blobs/ folder, so they resolve inside the mount; cp -L writes real files.
    fill='rev=$(cat /seed/refs/main)
case "$rev" in *[!0-9a-f]* | "") echo "bad refs/main" >&2; exit 1 ;; esac
mkdir -p "$t.new/refs" "$t.new/snapshots"
cp /seed/refs/main "$t.new/refs/main"
cp -rL "/seed/snapshots/$rev" "$t.new/snapshots/$rev"'
    run_in search "$HF_HUB/$HF_REPO" "mkdir -p /app/hf-cache/hub
$(swap_script "/app/hf-cache/hub/$HF_REPO" sibling "$fill")"
  else
    echo "No $HF_REPO in $HF_HUB; the search service will download the model on first start." >&2
  fi
fi
echo "Done. Start the stack with: docker compose up --build -d"
