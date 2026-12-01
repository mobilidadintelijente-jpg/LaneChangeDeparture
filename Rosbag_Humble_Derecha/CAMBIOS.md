# Rosbag_Humble_Derecha: sincronizado con Version3

## Por que no salia la validacion del cambio de carril

1. **Automata viejo.** `automaton/` (y el binario compilado) eran de antes de la disponibilidad IZQ/DER.
   Ese `fsm.hpp` solo valida cuando llega `request = LEFT/RIGHT`; con la camara no hay solicitud, asi que
   nunca se calculaba nada. Version3 valida ambos lados en **cada cuadro** (`lc_left_ok`, `lc_right_ok`,
   con su motivo y confirmacion de N cuadros por lado) y los manda en el JSON.
2. **Script viejo.** `run_clips_rosbag.py` no leia ni mostraba `lc_left_ok/lc_right_ok` (consola, HUD, CSV, resumen).
3. **Modo `classic`.** No detecta vehiculos: se envia `objects_valid=false` y el automata responde siempre
   NO ("sin fuente de objetos"). Para validar el cambio de carril hace falta `--mode yolop` (o `--objects bag`).
4. **`--max-frames 1`** en el `ejecutar_humble.sh` anterior: con un solo cuadro la confirmacion de N cuadros nunca llega a SI.

## Archivos

| Archivo | Cambio |
|---|---|
| `automaton/include/types.hpp`, `codec.hpp`, `fsm.hpp` | Copiados de Version3 (disponibilidad IZQ/DER) |
| `automaton/src/main.cpp` | Version3 + salida limpia con Ctrl+C (antes abortaba con `zmq::error_t` EINTR) |
| `automaton/tests/*.cpp`, `automaton/CMakeLists.txt` | Copiados de Version3 (el CMakeLists faltaba) |
| `modelo/run_clips_rosbag.py` | `run_clips.py` de Version3 + lo propio de ROS2: `--topics`, intrinsecos `RIGHT_CAM_FHD1200`, `--save-bag` |
| `modelo/lda_camera_node.py` | Nuevo: nodo rclpy con la camara en vivo |
| `ejecutar_humble.sh` | `deps`, `build` (CMake + pruebas), `camara`, `rosbag` |

## Uso

```bash
./ejecutar_humble.sh deps                 # una vez
./ejecutar_humble.sh build                # compila y corre test_logic + test_codec
./ejecutar_humble.sh camara -p mode:=yolop -p yolop_dir:=/ruta/YOLOPv2 -p cam_height:=1.4
ros2 topic pub --once /lda/lane_change_request std_msgs/String "{data: LEFT}"
ros2 topic echo /lda/lane_change/left_available
```

Clip grabado (offline):

```bash
./ejecutar_humble.sh rosbag /clip --mode yolop --yolop-dir /ruta/YOLOPv2 --lc-confirm 3 --save-bag /salida
```

## Topicos del nodo

Entrada: `image_topic` (CompressedImage o Image, el tipo se detecta solo), `camera_info_topic`,
`speed_topic` (km/h), `yaw_rate_topic` (grados/s, opcional), `/lda/lane_change_request` (String LEFT/RIGHT/NONE).

Salida: `/lda/decision` (JSON completo), `/lda/state`, `/lda/steer_rad`, `/lda/departing`,
`/lda/lane_change/left_available`, `/lda/lane_change/right_available`, `/lda/lane_change/ok`,
`/lda/image_processed/compressed`.

Un parametro de texto vacio se pasa como `-p camera_info_topic:="''"`.

## Comunicacion con la maquina de estados

```
camara --ROS2--> lda_camera_node.py --ZeroMQ 5555--> lda_automaton (C++)
                        ^                                   |
                        +------------ZeroMQ 5556------------+  (lockstep por frame_id)
                        |
                        +--ROS2--> /lda/...
```

El nodo arranca el automata solo (`spawn_automaton:=true`). Si lo quieres en otra terminal:
`automaton/build/lda_automaton -v --lc-confirm 3` y el nodo con `-p spawn_automaton:=false`.
Los puertos 5555/5556 no pueden estar ocupados por otro `run_clips`.
