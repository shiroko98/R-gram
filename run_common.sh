#!/usr/bin/env bash
set -euo pipefail
RGRAM_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RGRAM_ARM=$1; shift
# Help and archive rescore work without loading CANN or creating an NPU context.
RGRAM_NEEDS_CANN=1
for RGRAM_ARG in "$@"; do
 case "$RGRAM_ARG" in --archive|--help|-h) RGRAM_NEEDS_CANN=0;; esac
done
if [[ "$RGRAM_NEEDS_CANN" == 1 ]]; then
 set +u
 source /usr/local/Ascend/ascend-toolkit/set_env.sh
 set -u
fi
export LD_LIBRARY_PATH=/root/miniconda3/envs/rgram/lib:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=2 MAX_JOBS=2
exec /root/miniconda3/envs/rgram/bin/python -u "$RGRAM_ROOT/src/test_driver.py" --arm "$RGRAM_ARM" "$@"
