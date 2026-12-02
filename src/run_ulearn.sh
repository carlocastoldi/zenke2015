#!/bin/bash
# Self-contained runner for sim_ulearn (a fork of sim_rc_p11, see sim_ulearn.cpp)
# using the parameter VALUES from params/ulearn1.yml, converted from Brian2 units
# to Auryn's own (unitless / seconds / Hz) convention. Does NOT source any other
# file -- every parameter below is a literal, hardcoded bash variable.
#
# Unlike sim_rc_p11, sim_ulearn removes three internal value-transformations
# (--wei was silently x3'd, --potstrength was silently divided by a computed
# normalization factor, --delta was silently re-derived from eta) so every
# value below is used as-is by Auryn's internal classes -- no inverse-derivation
# arithmetic needed on this side for those three.
#
# sim_ulearn also adds real in-process periodic checkpointing (--checkpoint_interval,
# 300s here): since the same process keeps running across checkpoints (not a
# restarted mpirun), Auryn's simulation clock and StimulusGroup's on/off pattern
# timing continue seamlessly -- no reset artifacts, unlike checkpointing via
# repeated --save/--load process restarts would have had.
#
# Five chained phases (each --save's state; the next --load's it), covering all
# four params/ulearn1.yml protocol steps plus a genuine leading "settle" phase:
#   settle (120s, no --stimfile => fires at pure --bgrate, no pattern presentation)
#     -> learn (300s, pattern_CS+US.pat)
#     -> consolidate (43200s = 12h, same patterns)
#     -> extinguish (3600s, pattern_CS.pat)
#     -> reconsolidate (43200s = 12h, per explicit user request -- ulearn1.yml
#        itself literally specifies 3600s for this step, but the run is meant to
#        match consolidate's 12h duration instead)
# Total simulated time: 90,420s (~25.1h). Expect a similarly long wall-clock run.
#
# Disk usage: the 8-rank run (20260926_1025_ulearn1) wrote 46GB in total, mostly
# spike files; the volume is set by the simulated activity, not the rank count.
# Check `df -h /workspaces` before/during the run -- it is a shared filesystem.
set -euo pipefail

# ---- Paths (hardcoded; no sourcing) -------------------------------------
PROJECT_ROOT="/run/netsop/u/home-sam/home/ccastold/projects/uLearn"
SRC_DIR="$PROJECT_ROOT/refs/zenke2015/src"
AURYN_ROOT="$PROJECT_ROOT/refs/auryn"
BIN="sim_ulearn"
BIN_PATH="$SRC_DIR/$BIN"
RECFILE="$SRC_DIR/data/rf_discsR8.mtx"
STIMFILE_LEARN="$PROJECT_ROOT/data/pattern_CS+US.pat"
STIMFILE_EXTINCTION="$PROJECT_ROOT/data/pattern_CS.pat"
OUTDIR="/workspaces/ccastold/uLearn/out/$(date +%Y%m%d_%H%M)_ulearn1"
NP=16
CHECKPOINT_INTERVAL=300

mkdir -p "$OUTDIR"

# ---- Build (idempotent no-op if already up to date) ---------------------
OMPI_CXX=/usr/bin/g++ make -C "$SRC_DIR" -j"$(nproc)" AURYNPATH="$AURYN_ROOT" \
  LDFLAGS="$AURYN_ROOT/build/release/src/libauryn.a -L/usr/lib64 -lboost_filesystem -lboost_system -lboost_program_options -lboost_mpi -lboost_serialization" \
  "$BIN"

# ---- global / simulation (params/ulearn1.yml: global, simulation) -------
SIZE=4096
EPSILON=0.05
ETA=0.001
SEED=42
T_BURNIN=120
T_STEP1=300

# ---- connectivity initial weights (params/ulearn1.yml: connectivity.*) --
WEE=0.1                                  # connectivity.EE.initial_state.w
WEI=0.6                                  # connectivity.EI.initial_state.w (used as-is now, no /3)
WIE=0.2                                  # connectivity.IE.initial_state.w
WII=0.2                                  # connectivity.II.initial_state.w
XI=0.5                                   # connectivity.StimE.initial_state.w (rf_discsR8.mtx stores weight=1 everywhere, so final weight = xi)
INTSPARSE="$EPSILON"                     # connectivity.{EE,EI,IE,II}.rule.params.sparseness

# ---- STP traces (params/ulearn1.yml: synapses.OrchestratedConnection.traces) --
TAUD=0.15                                # traces.tau_d = 150ms
TAUF=0.6                                 # traces.tau_f = 600ms
TAUH=600.0                               # traces.tau_hom = 600s (YAML has an unterminated-string typo on this key; 600s is the clearly intended value, matching docs/code_table2_parameters.md's tau^hom=10min)
UJUMP=0.2                                # traces.U0

# ---- plasticity params (params/ulearn1.yml: synapses.OrchestratedConnection.params) --
BETA=$(awk -v eta="$ETA" 'BEGIN{printf "%.10g", 50*eta}')                 # "= 50 * global.eta"
DELTA=$(awk -v eta="$ETA" 'BEGIN{printf "%.10g", 0.02*eta}')              # "= 0.02 * global.eta" -- used as-is now, no inverse-derivation
WEIGHT_A=0.0                              # params.w_a
WEIGHT_C=0.5                              # params.w_c
POTSTRENGTH=20                            # params.P -- used as-is now, no normalization-factor division
KAPPA=10                                  # params.k (EE/StimE metaplastic target rate, Hz)

# ---- inhibitory plasticity (params/ulearn1.yml: synapses.GlobalPFConnection.params) --
ALPHA=4                                   # params.target_rate (Hz) -- distinct from KAPPA above
TAU_H=10.0                                # params.tau_H
WMAXI=5.0                                 # params.w_max
WMINI=0.0                                 # params.w_min

# ---- EE/StimE weight bounds (params/ulearn1.yml: synapses.OrchestratedConnection.params) --
WMAX=5.0                                  # params.w_max
WMIN=0.0                                  # params.w_min

# ---- neuron biophysical constants (params/ulearn1.yml: populations.{exc,inh}.params) --
TAU_M=0.02                                # tau_m (both E and I)
TAU_A=0.1                                 # populations.exc.params.tau_a
DELTA_A=0.1                               # populations.exc.params.Delta_a
TAU_THR_I=0.005                           # populations.inh.params.tau_thr
U_REST_I=-0.07                            # populations.inh.params.U_rest
U_INH_REV_I=-0.08                         # populations.inh.params.U_inh
TAU_AMPA=0.005                            # populations.{exc,inh}.params.tau_ampa
TAU_GABA=0.01                             # populations.{exc,inh}.params.tau_gaba
TAU_NMDA=0.1                              # populations.{exc,inh}.params.tau_nmda
AMPA_NMDA_RATIO_E=0.2                     # populations.exc.params.ampa_nmda_ratio
AMPA_NMDA_RATIO_I=0.3                     # populations.inh.params.ampa_nmda_ratio

# ---- stimulus population (params/ulearn1.yml: populations.stim.params) --
BGRATE=5                                  # params.bgrate
SCALE=15                                  # params.scale
ADAPT=0.0                                 # populations.exc.params.Delta_b

SETTLE=1.0                                # stimulus-free settle time at each phase's start (was hardcoded 10s in sim_rc_p11)

# ---- kwargs-style common args, built once, reused on every mpirun call --
COMMON_ARGS=(
    --size "$SIZE" --seed "$SEED" --intsparse "$INTSPARSE"
    --wee "$WEE" --wei "$WEI" --wie "$WIE" --wii "$WII"
    --taud "$TAUD" --tauf "$TAUF" --tauh "$TAUH" --ujump "$UJUMP"
    --eta "$ETA" --beta "$BETA" --delta "$DELTA"
    --weight_a "$WEIGHT_A" --weight_c "$WEIGHT_C" --potstrength "$POTSTRENGTH"
    --kappa "$KAPPA" --alpha "$ALPHA"
    --tauH "$TAU_H" --wmaxi "$WMAXI" --wmini "$WMINI"
    --wmax "$WMAX" --wmin "$WMIN"
    --tau_m "$TAU_M" --tau_a "$TAU_A" --delta_a "$DELTA_A"
    --tau_thr_i "$TAU_THR_I" --u_rest_i "$U_REST_I" --u_inh_rev_i "$U_INH_REV_I"
    --tau_ampa "$TAU_AMPA" --tau_gaba "$TAU_GABA" --tau_nmda "$TAU_NMDA"
    --ampa_nmda_ratio_e "$AMPA_NMDA_RATIO_E" --ampa_nmda_ratio_i "$AMPA_NMDA_RATIO_I"
    --bgrate "$BGRATE" --scale "$SCALE" --adapt "$ADAPT"
    --settle "$SETTLE" --checkpoint_interval "$CHECKPOINT_INTERVAL"
)

# ---- Phase 1/5: settle (params/ulearn1.yml: populations.stim.params.t_settle) --
echo "=== [$(date)] Phase 1/5: settle (simtime=$T_BURNIN, outdir=$OUTDIR) ==="
mpirun -n "$NP" "$BIN_PATH" \
    --dir "$OUTDIR" --prefix settle --save \
    "${COMMON_ARGS[@]}" \
    --recfile "$RECFILE" --xi "$XI" \
    --simtime "$T_BURNIN"

# ---- Phase 2/5: learn (params/ulearn1.yml: protocol[learn]) -------------
echo "=== [$(date)] Phase 2/5: learn (simtime=$T_STEP1) ==="
mpirun -n "$NP" "$BIN_PATH" \
    --dir "$OUTDIR" --load "$OUTDIR/settle" --prefix learn --save \
    "${COMMON_ARGS[@]}" \
    --stimfile "$STIMFILE_LEARN" \
    --simtime "$T_STEP1" --ontime 1.0 --offtime 2.0

# ---- Phase 3/5: consolidate (params/ulearn1.yml: protocol[consolidate]) --
echo "=== [$(date)] Phase 3/5: consolidate (simtime=43200) ==="
mpirun -n "$NP" "$BIN_PATH" \
    --dir "$OUTDIR" --load "$OUTDIR/learn" --prefix consolidate --save \
    "${COMMON_ARGS[@]}" \
    --stimfile "$STIMFILE_LEARN" \
    --simtime 43200 --ontime 1.0 --offtime 3.0

# ---- Phase 4/5: extinguish (params/ulearn1.yml: protocol[extinguish]) ---
echo "=== [$(date)] Phase 4/5: extinguish (simtime=3600) ==="
mpirun -n "$NP" "$BIN_PATH" \
    --dir "$OUTDIR" --load "$OUTDIR/consolidate" --prefix extinguish --save \
    "${COMMON_ARGS[@]}" \
    --stimfile "$STIMFILE_EXTINCTION" \
    --simtime 3600 --ontime 1.0 --offtime 2.0

# ---- Phase 5/5: reconsolidate (12h per explicit user request; ulearn1.yml's
#      own protocol[reconsolidate].simulation.simtime is 3600s) ------------
echo "=== [$(date)] Phase 5/5: reconsolidate (simtime=43200, user-corrected) ==="
mpirun -n "$NP" "$BIN_PATH" \
    --dir "$OUTDIR" --load "$OUTDIR/extinguish" --prefix reconsolidate --save \
    "${COMMON_ARGS[@]}" \
    --stimfile "$STIMFILE_EXTINCTION" \
    --simtime 43200 --ontime 1.0 --offtime 3.0

echo "=== [$(date)] run_ulearn.sh complete ==="
