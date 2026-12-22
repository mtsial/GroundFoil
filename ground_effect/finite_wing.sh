#!/bin/bash
# The Tyrrell 026 wing in 2D at the lower incidence that the centre of the wind-tunnel wing feels
# because of its finite span (finite_wing.py explains and calculates it). Run inside the container:
#     cd /work/ground_effect
#     bash finite_wing.sh
# Then, on Windows: .venv\Scripts\python.exe ground_effect\finite_wing.py
#
# Ten runs, one per ride height, on the fine mesh. Everything is as in validation_zerihan.sh except the
# incidence, which comes from results/finite_wing_estimate.csv (finite_wing.py --estimate). The height
# is again set at 2.45 deg and the wing then turned about its quarter chord, so the ground stays put.
# JOBS runs at a time (default 4), in work/worker600-609: about an hour on a Ryzen 7 7730U laptop.
# Finished runs are kept: start it again after an interruption and it does the missing ones.
set -u
cd "$(dirname "$0")"
JOBS=${JOBS:-4}
AIRFOIL=../data/airfoils/tyrrell026.dat
ESTIMATE=../results/finite_wing_estimate.csv
OUT=data/finite_wing
LOGS=logs/finite_wing
for f in "$AIRFOIL" "$ESTIMATE"; do
    if [ ! -f "$f" ]; then
        echo "missing $f (make_tyrrell026.py makes the wing, finite_wing.py --estimate the incidences)"
        exit 1
    fi
done
mkdir -p "$LOGS"

run_one() {  # name, worker, ride height, incidence
    local name=$1 worker=$2 h=$3 alpha=$4
    python3 groundGen.py --airfoil "$AIRFOIL" --alpha "$alpha" --h "$h" --h-alpha 2.45 --U 4.62 \
        --iterations 2000 --refine 1.4142 --worker "$worker" --out "$OUT/$name" > "$LOGS/$name.log" 2>&1
    echo "[$(date +%H:%M)] finished $name: $(grep -m1 -E 'done in|skipping' "$LOGS/$name.log" | sed 's/^ *//')" \
         "$(grep -m1 -E '^    (converged|NOT converged)' "$LOGS/$name.log" | sed 's/^ *//' | cut -c1-60)"
}

echo "[$(date +%H:%M)] finite-wing test: $(($(wc -l < "$ESTIMATE") - 1)) runs, $JOBS at a time"
worker=600
while IFS=, read -r h alpha _; do
    name=h$(printf '%s' "$h" | tr -d .)
    if [ -n "$(find "$OUT/$name" -name "*.npz" 2>/dev/null)" ]; then
        echo "$name: already done"
    else
        while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do
            wait -n  # wait until one of the running jobs has finished
        done
        echo "[$(date +%H:%M)] start $name (h/c $h, $alpha deg)"
        run_one "$name" "$worker" "$h" "$alpha" &
    fi
    worker=$((worker + 1))
done < <(tail -n +2 "$ESTIMATE" | tr -d '\r')
wait
echo "=== finite-wing test finished ==="
