#!/usr/bin/env bash
# Trim deps/ (inside the training image, as root) to only what the image does not ship,
# then verify imports from deps/ alone. Run on a host that has the training image.
set -euo pipefail
MFU="${1:?usage: trim_deps_in_image.sh <mfu dir>}"
IMG="${IMG:-dockerhub.kubekey.local/his-test/training-suite:v2.2.0}"
docker run --rm --entrypoint bash -v "$MFU:/mfu" "$IMG" -c '
set -euo pipefail
cd /mfu/deps
pip list --format=freeze 2>/dev/null > /tmp/base_pkgs.txt
keep="qwen-omni-utils librosa audioread pooch"
for di in *.dist-info; do
  name=$(echo "$di" | sed "s/-[0-9][^-]*\.dist-info//")
  k=0; for kp in $keep; do echo "$name" | grep -qi "^$kp$" && k=1; done
  if [ $k = 1 ]; then continue; fi
  if grep -qi "^$name==" /tmp/base_pkgs.txt; then
    echo "drop $di (image has $(grep -i "^$name==" /tmp/base_pkgs.txt | head -1))"
    rm -rf "$di"
  else
    echo "keep $di (not in image)"
  fi
done
# remove importable dirs whose dist-info we removed: use RECORD-less heuristic via the keep list
python3 - <<PY
import os, shutil
keep_mods = {"qwen_omni_utils", "librosa", "audioread", "pooch"}
# packages present in the image are importable from site-packages; drop their copies here
image_mods = set()
for line in open("/tmp/base_pkgs.txt"):
    n = line.split("==")[0].strip().lower().replace("-", "_")
    if n: image_mods.add(n)
alias = {"scikit_learn": ["sklearn"], "pillow": ["PIL"], "typing_extensions": ["typing_extensions.py"],
         "pyyaml": ["yaml"], "beautifulsoup4": ["bs4"], "python_dateutil": ["dateutil"]}
for entry in sorted(os.listdir(".")):
    if entry in keep_mods or entry.endswith(".py") and entry in ("ace_alltoall.py","flops_mbu.py","patch_megatron_logits.py","patch_moe_a2a_overlap.py","README.md"):
        continue
    base = entry.split("-")[0].split(".")[0].lower().replace("-", "_")
    if entry in ("__pycache__", "bin", "licensing") or entry.endswith(".libs"):
        shutil.rmtree(entry, ignore_errors=True) if os.path.isdir(entry) else os.remove(entry); continue
    if base in image_mods or any(a in entry for mods in alias.values() for a in mods):
        if os.path.isdir(entry): shutil.rmtree(entry)
        elif os.path.exists(entry): os.remove(entry)
PY
echo "--- deps/ after trim ---"; ls
echo "--- import check from deps/ only ---"
PYTHONPATH=/mfu/deps python3 - <<PY
import importlib, importlib.metadata as m
for n in ("qwen_omni_utils","librosa","audioread","pooch","ace_alltoall","flops_mbu"):
    importlib.import_module(n); print("  OK", n)
print("  qwen_omni_utils", m.version("qwen_omni_utils"), "| numpy", m.version("numpy"), "(must be the image 1.26.1)")
PY
'
