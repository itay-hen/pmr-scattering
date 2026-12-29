#!/bin/sh
# Regenerate every numerical result of the paper. Run from the repository root.
# Requires a C++17 compiler, Python 3 with NumPy, SciPy, mpmath and Matplotlib.
# Do not run Python with -O: the checks rely on assertions.
set -e
cd general
make CXXFLAGS="-O1 -std=c++17"
S=../scripts
OUT=${1:-fresh}
mkdir -p "$OUT"
python3 $S/packet_e0.py "$OUT/data" > "$OUT/packet_e0.log"
python3 $S/cert_e0.py "$OUT/witness" > "$OUT/cert.log"
python3 tests/bulk_fold.py "$OUT"
python3 tests/bulk_tangent_check.py "$OUT"
python3 $S/benchmark.py "$OUT"
python3 $S/calibration_e0.py "$OUT"
PYTHONPATH=tests python3 $S/pair.py > "$OUT/pair_fold.log"
python3 $S/probe.py "$OUT" > "$OUT/fixed.log"
python3 $S/cert_fixed.py "$OUT/fixed_witness" > "$OUT/fixed_cert.log"
python3 $S/delay.py "$OUT"
python3 $S/fixed_curve.py "$OUT"
python3 $S/fixed_delay.py "$OUT"
python3 $S/replay.py "$OUT"
python3 $S/packet_fixed.py "$OUT/data_fixed" > "$OUT/packet_fixed.log"
python3 $S/convergence.py "$OUT/convergence" > "$OUT/convergence.log"
python3 ../independent/driven_chain.py chain "$OUT/driven" > "$OUT/driven.log"
for dq in "7 10" "9 16" "11 20"; do set -- $dq; python3 ../independent/walk_classes.py table $1 $2 "$OUT/classes_$1.pkl"; done > "$OUT/walks_tables.log"
python3 ../independent/walk_classes.py figure "$OUT/walks" "$OUT/classes_7.pkl" "$OUT/classes_9.pkl" "$OUT/classes_11.pkl" > "$OUT/walks.log"
cd "$OUT"
S=../../scripts
python3 $S/rows_fixed.py fixed_witness > fixed_rows.log
python3 $S/rows_e0.py witness > rows.log
python3 $S/audit.py > audit.log
python3 $S/check.py
python3 $S/figures.py > figures.log
python3 $S/figures_packet.py > figures_packet.log
echo "all steps completed"
