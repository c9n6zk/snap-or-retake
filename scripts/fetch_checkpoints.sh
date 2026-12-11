#!/usr/bin/env bash
# Download the assets of a release of this repository into place and check them against release/<tag>.sha256.
#
#   scripts/fetch_checkpoints.sh                 # release v2.0: the 107 networks of configs/blend22.yaml, the three
#                                                # corner detectors, and blend22_members.tar.gz, unpacked
#   TAG=v2.1 scripts/fetch_checkpoints.sh        # release v2.1: the orientation check (models/sheet/orient*.pt) and
#                                                # blend24_members.tar.gz (configs/blend24.yaml; its networks are v2.0's)
#   GH=1 scripts/fetch_checkpoints.sh            # with the GitHub CLI (gh auth login) instead of curl
#
# An asset is named after its path under models/ with "/" as "__" (models/sheet/heat.pt is sheet__heat.pt). A file
# already in place with the right checksum is not downloaded again, so the script can be rerun after an interruption.
# A blend*_members.tar.gz holds every member's validation files (models/<x>_tta/, models/<x>_ttav3/ or _ttav5/) and test
# prediction (submissions/<member>.csv); it is unpacked into models/ and submissions/ (README, "The checkpoints").
set -euo pipefail
TAG=${TAG:-v2.0}
REPO=c9n6zk/snap-or-retake
cd "$(dirname "$0")/.."
LIST="release/$TAG.sha256"
if command -v sha256sum >/dev/null; then SUM="sha256sum"; else SUM="shasum -a 256"; fi

n=0
while read -r sum path; do
  n=$((n + 1))
  if [ -f "$path" ] && [ "$($SUM "$path" | cut -d' ' -f1)" = "$sum" ]; then
    continue
  fi
  asset=${path#models/}
  asset=${asset//\//__}
  echo "[$n] $asset -> $path"
  mkdir -p "$(dirname "$path")"
  if [ "${GH:-0}" = 1 ]; then
    gh release download "$TAG" -R "$REPO" -p "$asset" -O "$path" --clobber
  else
    curl -fL --retry 3 -o "$path" "https://github.com/$REPO/releases/download/$TAG/$asset"
  fi
done < "$LIST"

$SUM -c --quiet "$LIST"
echo "all $(wc -l < "$LIST" | tr -d ' ') files match $LIST"
for pack in $(awk '/_members\.tar\.gz$/ {print $2}' "$LIST"); do
  if [ -f "$pack" ]; then
    tar -xzf "$pack"
    echo "unpacked $pack into models/ and submissions/"
  fi
done
