#!/bin/bash
#SBATCH --partition=SaltSystemsLab
#SBATCH --nodelist=d4067
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --job-name=show_san
#SBATCH --output=show_san_%j.log
#SBATCH --time=00:05:00

RESULTS=/projects/SaltSystemsLab/hunter/andes/test_results_20260509_162408.txt

echo "=== All ERROR SUMMARY lines ==="
grep "ERROR SUMMARY" "$RESULTS"

echo ""
echo "=== All unique sanitizer error types ==="
grep -E "^========= (CUDA API Error|Invalid|Program hit)" "$RESULTS" | sort | uniq -c | sort -rn

echo ""
echo "=== Full sanitizer error blocks (non-zero) ==="
python3 - <<'PYEOF'
import re, sys

text = open('/projects/SaltSystemsLab/hunter/andes/test_results_20260509_162408.txt').read()

# Find all compute-sanitizer error sections
# An error block starts with "========= " and ends before the next "========= " or a blank line
lines = text.split('\n')
in_error = False
current_suite = "(unknown)"
errors_seen = set()

for i, line in enumerate(lines):
    if line.startswith('Running: '):
        current_suite = line[len('Running: '):]
    if line.startswith('========= ERROR SUMMARY:'):
        count_match = re.search(r'(\d+) error', line)
        count = int(count_match.group(1)) if count_match else 0
        if count > 0:
            print(f"\n[{current_suite}] {line.strip()}")
    if re.match(r'^========= (CUDA API Error|Invalid|Program hit)', line):
        key = line.strip()
        if key not in errors_seen:
            errors_seen.add(key)
            # Print context (next few lines)
            block = [f"[{current_suite}] " + line]
            for j in range(i+1, min(i+5, len(lines))):
                if lines[j].startswith('========='):
                    block.append('  ' + lines[j])
                else:
                    break
            print('\n'.join(block))
PYEOF
