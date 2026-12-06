#!/usr/bin/env bash
# Mac/laptop side: bring up the devtools check pod and copy the repo in.
#
# Run with the VPN up and `oc login` done. Idempotent. It does NOT start the
# checks; it prints the launch / poll / retrieve commands at the end.
#
#   0. preconditions: oc present and logged in
#   1. apply devtools_pod.yaml, wait for Ready
#   2. copy this repo's tracked files (git archive of HEAD, ~1.5 MB; never the
#      submodules) to /tmp/work/es, plus run_checks.sh
#
# Usage:  bash scripts/devtools/pod/prep.sh
#         NS=other-ns POD=other-name bash scripts/devtools/pod/prep.sh
set -euo pipefail
NS=${NS:-spyre-test1}
POD=${POD:-spyre-devtools-checks}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)

command -v oc >/dev/null || { echo "ERROR: 'oc' not on PATH" >&2; exit 1; }
oc whoami >/dev/null 2>&1 || { echo "ERROR: not logged in (oc login --token=... --server=...)" >&2; exit 1; }
echo "== $(oc whoami) @ $(oc whoami --show-server)"

echo "== 1. pod $NS/$POD"
oc apply -f "$HERE/devtools_pod.yaml"
oc wait --for=condition=Ready "pod/$POD" -n "$NS" --timeout=300s

echo "== 2. copy repo (git archive of HEAD) -> /tmp/work/es"
TAR=$(mktemp -t spyre-es.XXXXXX).tar
git -C "$REPO" archive HEAD --format=tar -o "$TAR"
oc exec -n "$NS" "$POD" -- mkdir -p /tmp/work/es
oc cp "$TAR" "$NS/$POD:/tmp/work/es.tar"
oc exec -n "$NS" "$POD" -- tar xf /tmp/work/es.tar -C /tmp/work/es
oc cp "$HERE/run_checks.sh" "$NS/$POD:/tmp/work/run_checks.sh"
rm -f "$TAR"

cat <<MSG

Ready. Launch (detached; survives oc disconnects), poll, retrieve, tear down:

  oc exec -n $NS $POD -- bash -c 'nohup bash /tmp/work/run_checks.sh > /tmp/work/checks.log 2>&1 < /dev/null &'
  oc exec -n $NS $POD -- tail -20 /tmp/work/checks.log
  oc exec -n $NS $POD -- grep -a "^CHECK\\|^=== checks EXIT" /tmp/work/checks.log
  oc cp $NS/$POD:/tmp/work/checks.log ./checks.pod.log
  oc delete pod $POD -n $NS

The first run builds the devtools runtime (~15-25 min); reruns reuse it.
MSG
