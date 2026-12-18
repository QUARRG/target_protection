#### Headless CrazySim (MuJoCo + Crazyflie SITL firmware) replication of
#### "Decentralized UAV Swarms for Ground Target Protection in GPS- and
#### Communication-Denied Environments" (IROS 2026), CPU only.
####
#### Ubuntu 24.04 + ROS 2 Jazzy workspace with the source dependencies listed in the
#### README, pinned to the commits that were current when this image was made:
####   dimitriasilveria/crazyswarm2 (main), dimitriasilveria/controller_pkg,
####   paaraujo/crazy_encirclement_interfaces, IMRCLab/motion_capture_tracking
####   (interfaces only), dimitriasilveria/CrazySim (+ firmware with LIMO support,
####   SITL build), bitcraze/crazyflie-lib-python in ~/venvs/crazyflie with mujoco.
#### The adapted limo_description/mujoco/limo.xml is not public; docker/config/limo.xml
#### is a minimal mocap body named LIMO used instead. The MuJoCo viewer (--vis) is
#### disabled in the CrazySim launcher so the simulation runs without a display.
####
#### Build (from the repository root):
####   docker build -t osrr/quarrg__target_protection:demo .
####
#### Run the headless demo (full launch with use_sim:=True, seed 42; a monitor node
#### records /poses, checks the protection and attacker phases and prints
#### "[demo] RESULT: PASS|FAIL"; ~4 min):
####   docker run --rm --cpus=3 -e ROS_DOMAIN_ID=88 --name osrr_tp \
####     osrr/quarrg__target_protection:demo
#### Options: -e DEMO_SEED=42 -e DEMO_DURATION=150 -e DEMO_OUT=/path (CSV + summary)
####   -e DEMO_SCHEDULE=/home/demo/ros2_ws/src/target_protection/docker/config/simulation_experiment_long_protection.yaml
####      (attacker released at 80 s instead of 40 s; use DEMO_DURATION=190)
####
#### Interactive shell:
####   docker run --rm -it osrr/quarrg__target_protection:demo bash
FROM ros:jazzy-ros-base

ENV DEBIAN_FRONTEND=noninteractive \
    MAKEFLAGS=-j3

RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential cmake pkg-config libblas-dev liblapack-dev \
        python-is-python3 python3-pip python3-venv python3-numpy python3-scipy python3-yaml \
        python3-colcon-common-extensions python3-transforms3d \
        ros-jazzy-tf2-ros ros-jazzy-tf2-msgs ros-jazzy-nav-msgs ros-jazzy-sensor-msgs \
        ros-jazzy-std-srvs ros-jazzy-xacro ros-jazzy-robot-state-publisher ros-jazzy-rviz2 \
        procps psmisc \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --break-system-packages \
        numpy-quaternion==2024.0.13 icecream==2.3.1

RUN useradd -m -s /bin/bash demo
USER demo
WORKDIR /home/demo
ENV WS=/home/demo/ros2_ws

# Source dependencies (pinned)
RUN mkdir -p $WS/src && cd $WS/src \
    && git clone https://github.com/dimitriasilveria/crazyswarm2.git \
    && git -C crazyswarm2 checkout 7975a6db6a5379f897ebe79aacbd5d9459659d92 \
    && git clone https://github.com/dimitriasilveria/controller_pkg.git \
    && git -C controller_pkg checkout b255a19bf56ce012956475a78abe47c328c9ebac \
    && git clone https://github.com/paaraujo/crazy_encirclement_interfaces.git \
    && git -C crazy_encirclement_interfaces checkout 50a43a4c0305032a54b4cca5e516e852c9f5218a \
    && git clone -b ros2 https://github.com/IMRCLab/motion_capture_tracking.git \
    && git -C motion_capture_tracking checkout 64d3af2456e534cd5e587b98ef2f15dd8ad35e8c \
    && touch motion_capture_tracking/motion_capture_tracking/COLCON_IGNORE \
    && touch crazyswarm2/crazyflie_server_cpp/COLCON_IGNORE \
    && touch crazyswarm2/crazyflie_sim/COLCON_IGNORE \
    && touch crazyswarm2/crazyflie_examples/COLCON_IGNORE \
    && git clone https://github.com/dimitriasilveria/CrazySim.git \
    && cd CrazySim && git checkout 5499ded9fb9da50c5c0bed2d353371a6c706e282 \
    && git submodule update --init crazyflie-firmware \
    && cd crazyflie-firmware && git submodule update --init --recursive --depth 50 \
    && touch $WS/src/CrazySim/COLCON_IGNORE

# CrazySim SITL firmware; headless MuJoCo (drop the passive viewer)
RUN cd $WS/src/CrazySim/crazyflie-firmware \
    && mkdir -p sitl_make/build && cd sitl_make/build \
    && cmake .. && cmake --build . -j3 \
    && sed -i 's/^\t--vis \\$/\t${CRAZYSIM_VIS} \\/' \
        $WS/src/CrazySim/crazyflie-firmware/tools/crazyflie-simulation/simulator_files/mujoco/launch/sitl_multiagent_text.sh

# Python venv used by the CrazySim launcher and the CFLib server
RUN python3 -m venv /home/demo/venvs/crazyflie \
    && /home/demo/venvs/crazyflie/bin/pip install --no-cache-dir \
        "git+https://github.com/bitcraze/crazyflie-lib-python.git@4aa4f7ac47d99d0171fbff775067618f7966a6f9" \
        mujoco==4.2.0 numpy Jinja2

# This package + replication files
COPY --chown=demo:demo . $WS/src/target_protection
RUN cp $WS/src/target_protection/docker/config/limo.xml /home/demo/limo.xml \
    && cd $WS && . /opt/ros/jazzy/setup.sh \
    && colcon build --parallel-workers 3 \
        --cmake-args -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=/usr/bin/python3 \
    && rm -rf build log

ENV DEMO_SEED=42 DEMO_DURATION=150
CMD ["bash", "/home/demo/ros2_ws/src/target_protection/docker/demo/run_demo.bash"]
