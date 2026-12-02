#!/bin/bash
# Probes the checkpoints of a finished run_ulearn.sh run (16 ranks) with every
# pattern in $PROJECT_ROOT/data/*.pat, for 120s each, writing into <run>/probe/.
#
# Probe points: the untrained network ("init"), the end of every phase, and every
# whole hour into a phase -> 28 points x (number of .pat files) probes. Each probe
# loads a checkpoint, runs once, and is discarded: the main run never sees it.
#
# Probes differ only in the pattern shown. The on/off schedule (mean T_on 1s,
# T_off 2s, first onset after --settle) comes from StimulusGroup's order generator,
# seeded from --seed and Auryn's fixed master seed, and draws the same values per
# cycle whatever the pattern -- so every probe gets the same onset/offset times.
# Poisson spike realizations still differ once the first pattern is shown.
#
# Plasticity is frozen (--eta 0 disables STDP and consolidation, --noisp the
# inhibitory plasticity that sim_ulearn re-enables otherwise); short-term
# plasticity stays active. The weight monitors (.wee/.see/.wprec/...) are therefore
# constant within a probe; weights over time come from the main run.
#
# --monfile is a combined file of all patterns, so every probe's .pact has one
# column per pattern (in the order of probe/all_patterns.pat). Caveat: those are
# the E neurons with the same ids as the pattern's stimulus neurons, which are not
# that pattern's assembly -- rf_discsR8.mtx gives each E neuron a randomly centred
# receptive field. Compute assembly responses from the .e.spk files instead. The
# same file also drives .see/.wprec/.wpin, where .wpin pairs the presented pattern
# with the combined file's first pattern.
#
# No checkpoints: no --save and --checkpoint_interval 0, so no .netstate is written.
#
# Resumable: finished probes leave <prefix>.done and are skipped on reruns.
# ONLY_POINTS="init consolidate_h01" restricts a run to some points (trial runs).
set -euo pipefail

# ---- Paths (hardcoded; no sourcing) -------------------------------------
PROJECT_ROOT="/run/netsop/u/home-sam/home/ccastold/projects/uLearn"
SRC_DIR="$PROJECT_ROOT/refs/zenke2015/src"
AURYN_ROOT="$PROJECT_ROOT/refs/auryn"
BIN="sim_ulearn"
BIN_PATH="$SRC_DIR/$BIN"
RECFILE="$SRC_DIR/data/rf_discsR8.mtx"
DATA_DIR="$PROJECT_ROOT/data"
# RUN="/workspaces/ccastold/uLearn/out/20260929_1432_ulearn1"
PROBE_DIR="$RUN/probe"
MONFILE="$PROBE_DIR/all_patterns.pat"
NP=16                                     # must equal the rank count of $RUN's checkpoints
PARALLEL=4                                # concurrent probes (NP*PARALLEL cores)
ONLY_POINTS="${ONLY_POINTS:-}"

# ---- probe protocol -------------------------------------------------------
PROBE_SIMTIME=120
PROBE_ONTIME=1.0
PROBE_OFFTIME=2.0
SETTLE=1.0
SEED=42

# ---- network parameters: same values as run_ulearn.sh (params/ulearn1.yml) --
SIZE=4096
EPSILON=0.05
MAIN_ETA=0.001                            # main-run learning rate; only used to derive BETA/DELTA as in run_ulearn.sh
WEE=0.1
WEI=0.6
WIE=0.2
WII=0.2
XI=0.5
TAUD=0.15
TAUF=0.6
TAUH=600.0
UJUMP=0.2
BETA=$(awk -v eta="$MAIN_ETA" 'BEGIN{printf "%.10g", 50*eta}')
DELTA=$(awk -v eta="$MAIN_ETA" 'BEGIN{printf "%.10g", 0.02*eta}')
WEIGHT_A=0.0
WEIGHT_C=0.5
POTSTRENGTH=20
KAPPA=10
ALPHA=4
TAU_H=10.0
WMAXI=5.0
WMINI=0.0
WMAX=5.0
WMIN=0.0
TAU_M=0.02
TAU_A=0.1
DELTA_A=0.1
TAU_THR_I=0.005
U_REST_I=-0.07
U_INH_REV_I=-0.08
TAU_AMPA=0.005
TAU_GABA=0.01
TAU_NMDA=0.1
AMPA_NMDA_RATIO_E=0.2
AMPA_NMDA_RATIO_I=0.3
BGRATE=5
SCALE=15
ADAPT=0.0

PROBE_ARGS=(
    --size "$SIZE" --seed "$SEED" --intsparse "$EPSILON"
    --wee "$WEE" --wei "$WEI" --wie "$WIE" --wii "$WII"
    --taud "$TAUD" --tauf "$TAUF" --tauh "$TAUH" --ujump "$UJUMP"
    --eta 0 --noisp --noconsolidation --beta "$BETA" --delta "$DELTA"
    --weight_a "$WEIGHT_A" --weight_c "$WEIGHT_C" --potstrength "$POTSTRENGTH"
    --kappa "$KAPPA" --alpha "$ALPHA"
    --tauH "$TAU_H" --wmaxi "$WMAXI" --wmini "$WMINI"
    --wmax "$WMAX" --wmin "$WMIN"
    --tau_m "$TAU_M" --tau_a "$TAU_A" --delta_a "$DELTA_A"
    --tau_thr_i "$TAU_THR_I" --u_rest_i "$U_REST_I" --u_inh_rev_i "$U_INH_REV_I"
    --tau_ampa "$TAU_AMPA" --tau_gaba "$TAU_GABA" --tau_nmda "$TAU_NMDA"
    --ampa_nmda_ratio_e "$AMPA_NMDA_RATIO_E" --ampa_nmda_ratio_i "$AMPA_NMDA_RATIO_I"
    --bgrate "$BGRATE" --scale "$SCALE" --adapt "$ADAPT"
    --settle "$SETTLE" --checkpoint_interval 0
    --simtime "$PROBE_SIMTIME" --ontime "$PROBE_ONTIME" --offtime "$PROBE_OFFTIME"
    --monfile "$MONFILE"
)

# ---- probe points: name, checkpoint to load (empty = fresh network), phase,
#      hours into phase, time of the state along the whole protocol (s) ----
# phase start offsets along the protocol: settle 0, learn 120, consolidate 420,
# extinguish 43620, reconsolidate 47220
POINTS=()
add_point() { POINTS+=("$1|$2|$3|$4|$5"); }
add_point init "" init 0 0
add_point settle_end "$RUN/settle" settle 0.0333 120
add_point learn_end "$RUN/learn" learn 0.0833 420
for h in $(seq 1 12); do
    add_point "$(printf 'consolidate_h%02d' "$h")" "$RUN/$(printf 'consolidate_ckpt_%08d' $((h * 3600)))" consolidate "$h" $((420 + h * 3600))
done
add_point extinguish_h01 "$RUN/extinguish_ckpt_00003600" extinguish 1 $((43620 + 3600))
for h in $(seq 1 12); do
    add_point "$(printf 'reconsolidate_h%02d' "$h")" "$RUN/$(printf 'reconsolidate_ckpt_%08d' $((h * 3600)))" reconsolidate "$h" $((47220 + h * 3600))
done

mapfile -t PATTERN_FILES < <(ls "$DATA_DIR"/*.pat | sort)
pattern_name() { basename "$1" .pat | sed 's/^pattern_//'; }

mkdir -p "$PROBE_DIR"

# ---- Build (idempotent no-op if already up to date) ---------------------
OMPI_CXX=/usr/bin/g++ make -C "$SRC_DIR" -j"$(nproc)" AURYNPATH="$AURYN_ROOT" \
  LDFLAGS="$AURYN_ROOT/build/release/src/libauryn.a -L/usr/lib64 -lboost_filesystem -lboost_system -lboost_program_options -lboost_mpi -lboost_serialization" \
  "$BIN"

# ---- check every checkpoint exists on every rank before starting ---------
for point in "${POINTS[@]}"; do
    IFS='|' read -r name load _ _ _ <<< "$point"
    [ -z "$load" ] && continue
    for r in $(seq 0 $((NP - 1))); do
        [ -f "$load.$r.netstate" ] || { echo "missing checkpoint $load.$r.netstate" >&2; exit 1; }
    done
done

# ---- combined monitor file (one blank-line-separated block per pattern) ---
: > "$MONFILE"
for pat in "${PATTERN_FILES[@]}"; do
    awk 'NF' "$pat" >> "$MONFILE"
    echo >> "$MONFILE"
done

# ---- manifest -------------------------------------------------------------
printf "prefix\tpoint\tphase\thours_into_phase\tprotocol_time_s\tcheckpoint\tpattern_file\n" > "$PROBE_DIR/probes.tsv"
for point in "${POINTS[@]}"; do
    IFS='|' read -r name load phase hours t <<< "$point"
    for pat in "${PATTERN_FILES[@]}"; do
        printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "${name}__$(pattern_name "$pat")" "$name" "$phase" "$hours" "$t" "${load:-none}" "$pat" >> "$PROBE_DIR/probes.tsv"
    done
done

run_probe() {
    local prefix="$1" load="$2" pat="$3"
    local args=("${PROBE_ARGS[@]}" --dir "$PROBE_DIR" --prefix "$prefix" --stimfile "$pat")
    if [ -z "$load" ]; then
        args+=(--recfile "$RECFILE" --xi "$XI")
    else
        args+=(--load "$load")
    fi
    if mpirun --bind-to none -n "$NP" "$BIN_PATH" "${args[@]}" > "$PROBE_DIR/$prefix.stdout" 2>&1; then
        touch "$PROBE_DIR/$prefix.done"
        echo "[$(date +%T)] done   $prefix"
    else
        echo "$prefix" >> "$PROBE_DIR/failed.txt"
        echo "[$(date +%T)] FAILED $prefix (see $prefix.stdout)"
    fi
}

rm -f "$PROBE_DIR/failed.txt"
echo "=== [$(date)] probing $RUN: ${#POINTS[@]} points x ${#PATTERN_FILES[@]} patterns, $PARALLEL at a time ==="
for point in "${POINTS[@]}"; do
    IFS='|' read -r name load _ _ _ <<< "$point"
    if [ -n "$ONLY_POINTS" ] && [[ " $ONLY_POINTS " != *" $name "* ]]; then
        continue
    fi
    for pat in "${PATTERN_FILES[@]}"; do
        prefix="${name}__$(pattern_name "$pat")"
        [ -f "$PROBE_DIR/$prefix.done" ] && continue
        while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do
            wait -n || true
        done
        run_probe "$prefix" "$load" "$pat" &
    done
done
wait

if [ -s "$PROBE_DIR/failed.txt" ]; then
    echo "=== [$(date)] finished with $(wc -l < "$PROBE_DIR/failed.txt") failed probes (probe/failed.txt) ==="
    exit 1
fi
echo "=== [$(date)] probe_ulearn.sh complete ==="

# --- Notes for future work ---
# - Network parameters are copied from run_ulearn.sh (it must stay self-contained,
#   so nothing is sourced); keep both in sync if the main protocol changes.
# - --eta must appear once only (boost::program_options rejects repeats), which is
#   why this script has its own argument array instead of reusing run_ulearn.sh's.
# - The schedule-identity argument relies on StimulusGroup::seed() and the
#   order_gen draws in StimulusGroup::evolve() (refs/auryn/src/auryn/StimulusGroup.cpp);
#   it breaks if randomintensities or a multi-pattern stimfile is ever used.
# - Each probe still writes the end-of-run .ee/.ext.wmat dumps (~74MB, identical
#   to its checkpoint since weights are frozen); sim_ulearn has no flag to skip them.
