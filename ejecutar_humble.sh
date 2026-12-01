#!/usr/bin/env bash
# Compila el automata C++ (maquina de estados), corre sus pruebas y lanza la percepcion en ROS2 Humble.
#
#   ./ejecutar_humble.sh deps                    instala dependencias (apt + pip), una sola vez
#   ./ejecutar_humble.sh build                   compila automaton/ con CMake y corre test_logic + test_codec
#   ./ejecutar_humble.sh camara [--ros-args ...] nodo ROS2 con la camara en vivo (lda_camera_node.py)
#   ./ejecutar_humble.sh rosbag <clip> [args]    reproduce un clip MCAP con run_clips_rosbag.py
#
# Rutas: por defecto las de esta carpeta. En el contenedor viejo (volumenes /automaton /modelo /clip /salida):
#   AUT=/automaton MOD=/modelo ./ejecutar_humble.sh build
set -eo pipefail
AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUT="${AUT:-$AQUI/automaton}"
MOD="${MOD:-$AQUI/modelo}"
BUILD="${BUILD:-$AUT/build}"

ros_env() {
  if [ -z "$ROS_DISTRO" ]; then
    # setup.bash de ROS usa variables sin definir: se carga sin 'set -u'
    source /opt/ros/humble/setup.bash
  fi
  echo "ROS_DISTRO=$ROS_DISTRO"
}

deps() {
  local SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
  $SUDO apt-get -qq update
  DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq \
    cmake g++ libzmq3-dev cppzmq-dev nlohmann-json3-dev \
    python3-pip python3-opencv python3-zmq python3-numpy ros-humble-rosbag2-storage-mcap
  python3 -m pip install --quiet mcap mcap-ros2-support
  echo "Para --mode yolop instala ademas PyTorch (pip install torch) y baja YOLOPv2 con sus pesos yolopv2.pt."
}

build() {
  cmake -S "$AUT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$BUILD" -j"$(nproc)"
  "$BUILD/test_logic"
  "$BUILD/test_codec"
  echo "OK: $BUILD/lda_automaton"
}

need_binary() {
  if [ ! -x "$BUILD/lda_automaton" ]; then
    echo "No existe $BUILD/lda_automaton: corre primero '$0 build'" >&2
    exit 1
  fi
}

case "${1:-}" in
  deps)   deps ;;
  build)  build ;;
  camara)
    shift; need_binary; ros_env
    [ "${1:-}" = "--ros-args" ] && shift
    exec python3 "$MOD/lda_camera_node.py" --ros-args -p automaton:="$BUILD/lda_automaton" "$@"
    ;;
  rosbag)
    shift; need_binary; ros_env
    CLIP="${1:?falta la carpeta del clip}"; shift
    python3 "$MOD/run_clips_rosbag.py" "$CLIP" --automaton "$BUILD/lda_automaton" \
      --topics /zed_x_front/right/image_color/compressed --draw-lanes "$@"
    ;;
  *)
    sed -n '2,11p' "$0"; exit 1 ;;
esac
