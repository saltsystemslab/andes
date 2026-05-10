#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:1
#SBATCH --job-name=andes_debug_err
#SBATCH --output=andes_debug_err_%j.log
#SBATCH --error=andes_debug_err_%j.err
#SBATCH --time=02:00:00
#SBATCH --nice=1000

set -euo pipefail
module load cuda
module load cmake
cd /projects/SaltSystemsLab/hunter/andes

# Reuse existing debug build if present, otherwise build fresh
if [ ! -d build_debug ]; then
    mkdir build_debug && cd build_debug
    cmake .. \
        -DCMAKE_BUILD_TYPE=Release \
        -DANDES_DEBUG=ON \
        -DANDES_POISON=ON \
        -DANDES_TRACK_ALLOCS=ON \
        2>&1 | tail -5
    cd ..
fi

# Run full suite and capture everything
./run_tests.sh --sanitizer build_debug 2>&1 | tee /tmp/andes_debug_full.log

echo ""
echo "================================================================"
echo "SANITIZER ERROR SUMMARY"
echo "================================================================"

# Unique error types with counts
echo ""
echo "--- Unique error types ---"
grep -E "^========= (CUDA API Error|Invalid|Program hit)" /tmp/andes_debug_full.log \
    | sed 's/^========= //' \
    | sort | uniq -c | sort -rn

echo ""
echo "--- Per-suite error counts ---"
python3 - <<'PYEOF'
import re

text = open('/tmp/andes_debug_full.log').read()
lines = text.split('\n')
current_suite = "(preamble)"
for line in lines:
    if line.startswith('Running: '):
        current_suite = line[len('Running: '):]
    m = re.search(r'ERROR SUMMARY: (\d+) error', line)
    if m and int(m.group(1)) > 0:
        print(f"  {current_suite}: {m.group(1)} errors")

PYEOF

echo ""
echo "--- All unique sanitizer error messages (first occurrence each) ---"
python3 - <<'PYEOF'
import re

text = open('/tmp/andes_debug_full.log').read()
lines = text.split('\n')
seen = set()
current_suite = "(preamble)"
i = 0
while i < len(lines):
    line = lines[i]
    if line.startswith('Running: '):
        current_suite = line[len('Running: '):]
    if re.match(r'^========= (CUDA API Error|Invalid|Program hit)', line):
        key = re.sub(r'0x[0-9a-f]+', 'ADDR', line)
        if key not in seen:
            seen.add(key)
            print(f"\n[{current_suite}]")
            for j in range(i, min(i+12, len(lines))):
                if lines[j].startswith('=========') or j == i:
                    print(f"  {lines[j]}")
                else:
                    break
    i += 1
PYEOF
