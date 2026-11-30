#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/jazzy/setup.bash
. /etc/os-release
echo "$PRETTY_NAME ROS $ROS_DISTRO"
apt-get -qq update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends g++ libzmq3-dev cppzmq-dev nlohmann-json3-dev python3-venv ros-jazzy-rosbag2-storage-mcap >/tmp/jazzy-apt.log
python3 -m venv --system-site-packages /tmp/rosbag-venv
py=/tmp/rosbag-venv/bin/python
"$py" -m pip install --quiet opencv-python-headless pyzmq mcap-ros2-support
mkdir -p /tmp/build
for target in test_logic test_codec; do
  g++ -std=c++17 -O2 -I/automaton/include "/automaton/tests/$target.cpp" -o "/tmp/build/$target"
  "/tmp/build/$target"
done
g++ -std=c++17 -O2 -I/automaton/include /automaton/src/main.cpp -lzmq -o /tmp/build/lda_automaton
"$py" /modelo/run_clips_rosbag.py /clip --automaton /tmp/build/lda_automaton --topics /zed_x_front/right/image_color/compressed --max-frames 1 --draw-lanes --save-bag /salida/derecha
ros2 bag info /salida/derecha/clip_procesado.mcap
