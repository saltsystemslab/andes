#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --job-name=audit_tests
#SBATCH --output=audit_tests_%j.log
#SBATCH --time=00:05:00

RESULTS=/projects/SaltSystemsLab/hunter/andes/test_results_20260509_153745.txt

echo "=== Per-suite test counts ==="
grep -E "Running [0-9]+ tests? from" "$RESULTS" | grep -v "Global"

echo ""
echo "=== FAILED lines ==="
grep "\[  FAILED  \]" "$RESULTS" || echo "(none)"

echo ""
echo "=== SKIPPED lines ==="
grep "\[  SKIPPED  \]" "$RESULTS" | head -20

echo ""
echo "=== Suites that produced no GTest output (crashed?) ==="
# Look for "Running: foo" not followed by "[=========]"
python3 - <<'PYEOF'
import re

with open('/projects/SaltSystemsLab/hunter/andes/test_results_20260509_153745.txt') as f:
    text = f.read()

suites = re.split(r'Running: (\S+)\n={40}', text)
# suites[0] is preamble, then alternating name/content
i = 1
while i < len(suites) - 1:
    name = suites[i]
    content = suites[i+1]
    passed_match = re.search(r'\[  PASSED  \] (\d+)', content)
    failed_match = re.search(r'\[  FAILED  \] (\d+)', content)
    running_match = re.search(r'Running (\d+) tests? from', content)
    passed = int(passed_match.group(1)) if passed_match else 0
    failed = int(failed_match.group(1)) if failed_match else 0
    running = int(running_match.group(1)) if running_match else -1
    print(f"{name:40s}  running={running:4d}  passed={passed:4d}  failed={failed:4d}")
    i += 2
PYEOF
