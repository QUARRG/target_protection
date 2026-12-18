#!/usr/bin/env bash
# Headless CrazySim run of the complete target-protection experiment:
# 3 defenders (C24-C26), 1 attacker (C23), LIMO ground target.
# Starts `ros2 launch target_protection pipeline_complete_launch.py use_sim:=True`
# with the replication configuration, records it with docker/demo/monitor.py for
# DEMO_DURATION seconds, stops everything and prints "[demo] RESULT: PASS|FAIL".
set -o pipefail
WS=${WS:-/home/demo/ros2_ws}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CFG="$HERE/../config"
export DEMO_OUT=${DEMO_OUT:-$(mktemp -d -t target_protection_XXXXXX)}
mkdir -p "$DEMO_OUT"
SEED=${DEMO_SEED:-42}
EXTRA_ARGS=()
if [ -n "${DEMO_SCHEDULE:-}" ]; then
    EXTRA_ARGS+=(simulation_experiment_file:="$DEMO_SCHEDULE")
fi

# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
# shellcheck disable=SC1091
source "$WS/install/setup.bash"
export PYTHONUNBUFFERED=1 RCUTILS_COLORIZED_OUTPUT=0

echo "[demo] seed=$SEED duration=${DEMO_DURATION:-150}s outputs=$DEMO_OUT"
setsid ros2 launch target_protection pipeline_complete_launch.py \
    use_sim:=True \
    simulation_layout_seed:="$SEED" \
    crazyflies_yaml_file:="$CFG/crazyflies_sim.yaml" \
    crazysim_firmware_path:="$WS/src/CrazySim/crazyflie-firmware" \
    crazysim_coordinates_file:="$DEMO_OUT/crazysim_layout.txt" \
    crazysim_limo_model_path:="$CFG/limo.xml" \
    "${EXTRA_ARGS[@]}" \
    > "$DEMO_OUT/launch.log" 2>&1 &
LAUNCH_PID=$!

cleanup() {
    kill -INT -- -"$LAUNCH_PID" 2>/dev/null
    sleep 5
    kill -TERM -- -"$LAUNCH_PID" 2>/dev/null
    sleep 2
    kill -KILL -- -"$LAUNCH_PID" 2>/dev/null
    pkill -x cf2 2>/dev/null
    wait "$LAUNCH_PID" 2>/dev/null
}
trap cleanup EXIT

python3 "$HERE/monitor.py"
STATUS=$?

echo "[demo] launch log excerpts ($DEMO_OUT/launch.log):"
grep -E "initial layout|CrazySim agent|Starting MuJoCo|\[crazysim\] (Model|LIMO)|Order received|FilterRelative initialized|Published|collapsing radius|Traceback|Error" \
    "$DEMO_OUT/launch.log" | awk '!seen[$0]++' | head -40
echo "[demo] 'collapsing radius' messages: $(grep -c 'collapsing radius' "$DEMO_OUT/launch.log")"
exit $STATUS
