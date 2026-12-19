set -eu
export PYTHONPATH=.
python scripts/collect.py --episodes 120
for mode in replay threshold; do
  python scripts/evaluate.py "$mode" --scenario creep --episodes 30 --seed 400 --tag creep --replay-from decisions/flags-creep.txt --out-dir replay
  python scripts/evaluate.py "$mode" --episodes 40 --seed 200 --replay-from decisions/flags.txt --out-dir replay
done

python scripts/check.py
