#!/usr/bin/env python3
"""Nodo ROS2 (Humble) del Lane Departure Avoidance con la camara EN VIVO.

    topico de imagen (CompressedImage o Image) -> misma percepcion que run_clips.py de Version3
        -> Link ZeroMQ (5555 / 5556) -> lda_automaton (C++, maquina de estados) -> decision
        -> topicos /lda/... + imagen procesada

La logica es la de run_clips.py: preproceso 1920x1200 -> 1280x720, YOLOPv2 o umbral clasico, LaneEstimator curvo,
SimpleTracker de objetos de la camara, lockstep con el automata y disponibilidad IZQ/DER en cada cuadro.
Los tipos de los topicos de entrada se detectan solos del grafo de ROS (no hay que saber si son Float32 o Float64).

Entradas (parametros con el mismo nombre):
    image_topic        /zed_x_front/right/image_color/compressed   (CompressedImage o Image)
    camera_info_topic  /zed_x_front/right/camera_info              (opcional: fx, cx, cy si no hay intrinsics_conf)
    speed_topic        /spdg/vehicle_speed                          (km/h en .data; '' = sin velocidad)
    yaw_rate_topic     ''                                           (p. ej. /spdg/yaw_rate, grados/s en .data)
    request_topic      /lda/lane_change_request                     (std_msgs/String: LEFT | RIGHT | NONE)

Salidas:
    /lda/decision                      std_msgs/String   JSON completo del automata + carril + solicitud
    /lda/state                         std_msgs/String   LANE_KEEPING | CORRECTING | DEGRADED (con anti-parpadeo)
    /lda/steer_rad                     std_msgs/Float64  direccion ordenada (izquierda +)
    /lda/departing                     std_msgs/Bool
    /lda/lane_change/left_available    std_msgs/Bool     se puede cambiar a la izquierda (cada cuadro)
    /lda/lane_change/right_available   std_msgs/Bool     se puede cambiar a la derecha (cada cuadro)
    /lda/lane_change/ok                std_msgs/Bool     resultado de la solicitud activa (False si no hay solicitud)
    /lda/image_processed/compressed    sensor_msgs/CompressedImage (publish_image:=true)

Ejemplo:
    source /opt/ros/humble/setup.bash
    python3 lda_camera_node.py --ros-args -p mode:=yolop -p yolop_dir:=/ruta/YOLOPv2 -p device:=cuda
    ros2 topic pub --once /lda/lane_change_request std_msgs/String "{data: LEFT}"
"""
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile
from rosidl_runtime_py.utilities import get_message
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Bool, Float64, String

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clip_vision import StateDebouncer, filter_boxes, hood_mask, lean_side, lean_text, steer_text  # noqa: E402
from lane_model import LaneEstimator, lane_polylines  # noqa: E402
from link import Link, make_msg  # noqa: E402
from perception import SimpleTracker, boxes_to_positions  # noqa: E402
from run_clips_rosbag import (INFER_H, INFER_W, build_preprocess, draw_overlay, lc_word, load_intrinsics,  # noqa: E402
                              make_perceiver, spawn_automaton)

PARAMS = dict(
    # entradas
    image_topic="/zed_x_front/right/image_color/compressed",
    camera_info_topic="/zed_x_front/right/camera_info",
    intrinsics_conf="",                 # .conf del ZED; si esta, manda sobre camera_info
    intrinsics_section="",              # '' = RIGHT_CAM_FHD1200 si el topico es /right/, si no LEFT_CAM_FHD1200
    speed_topic="/spdg/vehicle_speed",
    speed_scale=1.0 / 3.6,              # .data * escala = m/s  (km/h -> m/s)
    yaw_rate_topic="",
    yaw_rate_scale=math.pi / 180.0,     # .data * escala = rad/s (grados/s -> rad/s)
    request_topic="/lda/lane_change_request",
    request="NONE",                     # solicitud fija inicial (el topico la reemplaza)
    # percepcion (mismos defaults que run_clips.py)
    mode="classic",                     # classic | yolop  (classic NO detecta autos => cambio de carril siempre FALSE)
    yolop_dir="",
    weights="",
    device="cuda",
    cam_height=1.4,
    cam_x=0.0,
    cam_y=0.0,
    obj_len=4.5,
    cam_memory_s=4.0,
    hold_s=0.8,
    no_lead=False,
    no_road_shape=False,
    road_center_fallback=False,
    no_hood_mask=False,
    no_clean=False,
    state_min_frames=3,
    lean_deadband=0.10,
    # automata
    spawn_automaton=True,               # False = ya corre en otra terminal
    automaton="",                       # '' = ../automaton/build/lda_automaton
    pub_endpoint="tcp://127.0.0.1:5555",
    sub_endpoint="tcp://127.0.0.1:5556",
    timeout=0.5,                        # s de espera por la decision del cuadro
    hz=50.0,
    max_age_ms=300.0,
    lc_confirm=3,
    min_dist=-1.0, min_ttc=-1.0, headway=-1.0, max_obj_age_ms=-1.0,   # <0 = default del automata
    # salida
    publish_image=True,
    draw_lanes=True,
    image_jpeg_quality=80,
)


def _opt(v):
    return None if isinstance(v, (int, float)) and not isinstance(v, bool) and v < 0 else v


class LdaCameraNode(Node):
    def __init__(self):
        super().__init__("lda_camera_node")
        for k, v in PARAMS.items():
            self.declare_parameter(k, v)
        p = {k: self.get_parameter(k).value for k in PARAMS}
        self.p = SimpleNamespace(**p)

        # mismo "a" que espera el codigo de run_clips (make_perceiver / spawn_automaton)
        a = SimpleNamespace(
            mode=p["mode"], yolop_dir=p["yolop_dir"] or None, weights=p["weights"] or None, device=p["device"],
            automaton=p["automaton"] or None, hz=p["hz"], max_age_ms=p["max_age_ms"],
            kl=None, kh=None, ff=None, min_dist=_opt(p["min_dist"]), min_ttc=_opt(p["min_ttc"]), headway=_opt(p["headway"]),
            lc_confirm=_opt(p["lc_confirm"]), max_obj_age_ms=_opt(p["max_obj_age_ms"]), recover_ey=None, lane_margin=None,
            max_heading_deg=None, side_front=None, side_rear=None, lc_duration=None, steer_margin=None, max_lat_accel=None,
            min_lc_speed=None, oncoming_speed=None, assist_only=False, lane_fallback="off", quiet=False, no_color=True)
        if a.automaton is None:
            here = Path(__file__).resolve().parent
            for c in (here.parent / "automaton" / "build" / "lda_automaton", here.parent / "automaton" / "build" / "lda_automaton.exe"):
                if c.exists():
                    a.automaton = str(c)
                    break

        self.perceive = make_perceiver(a)
        self.proc = spawn_automaton(a) if p["spawn_automaton"] else None
        self.link = Link(p["pub_endpoint"], p["sub_endpoint"])
        if p["mode"] == "classic":
            self.get_logger().warn("modo classic: no detecta vehiculos; se envia objects_valid=false y el cambio de carril "
                                   "IZQ/DER sale siempre NO. Usa mode:=yolop para validarlo.")

        # estado de percepcion (se crea con el primer cuadro, cuando se conoce la resolucion)
        self.prep = self.cam = self.estimator = None
        self.hood = None if p["no_hood_mask"] else hood_mask(INFER_H, INFER_W)
        self.tracker = SimpleTracker(memory_s=p["cam_memory_s"])
        self.deb = StateDebouncer(p["state_min_frames"])
        self.cam_info = None
        self.first_img = None
        self.speed = self.speed_t = None
        self.yaw = self.yaw_t = None
        self.req = p["request"].upper()
        self.fid = 0
        self.t0 = None
        self.lean = None
        self.lc_prev = None
        self.lc_key = None
        self.timeouts = 0

        # salidas
        q = QoSProfile(depth=10)
        self.pub_dec = self.create_publisher(String, "/lda/decision", q)
        self.pub_state = self.create_publisher(String, "/lda/state", q)
        self.pub_steer = self.create_publisher(Float64, "/lda/steer_rad", q)
        self.pub_dep = self.create_publisher(Bool, "/lda/departing", q)
        self.pub_left = self.create_publisher(Bool, "/lda/lane_change/left_available", q)
        self.pub_right = self.create_publisher(Bool, "/lda/lane_change/right_available", q)
        self.pub_ok = self.create_publisher(Bool, "/lda/lane_change/ok", q)
        # RELIABLE: lo reciben tanto rviz/rqt (reliable) como suscriptores best-effort
        self.pub_img = self.create_publisher(CompressedImage, "/lda/image_processed/compressed", QoSProfile(depth=1)) \
            if p["publish_image"] else None

        # entradas: la solicitud es tipo fijo; el resto se suscribe cuando el topico aparece (tipo leido del grafo)
        self.create_subscription(String, p["request_topic"], self.on_request, q)
        self.pending = {}
        for topic, cb in ((p["image_topic"], self.on_image), (p["camera_info_topic"], self.on_camera_info),
                          (p["speed_topic"], self.on_speed), (p["yaw_rate_topic"], self.on_yaw)):
            if topic:
                self.pending[topic] = cb
        self.subs = []
        self.create_timer(1.0, self.discover)
        self.discover()
        self.get_logger().info(f"esperando imagen en {p['image_topic']} | modo={p['mode']} | lc_confirm={p['lc_confirm']}")

    # ------------------------------------------------------------- entradas --
    def discover(self):
        if not self.pending:
            return
        graph = dict(self.get_topic_names_and_types())
        for topic in list(self.pending):
            types = graph.get(topic)
            if not types:
                continue
            msg_type = get_message(types[0])
            self.subs.append(self.create_subscription(msg_type, topic, self.pending.pop(topic), qos_profile_sensor_data))
            self.get_logger().info(f"suscrito a {topic} [{types[0]}]")

    def on_request(self, msg):
        r = msg.data.strip().upper()
        if r not in ("NONE", "LEFT", "RIGHT"):
            self.get_logger().warn(f"solicitud invalida '{msg.data}' (usa LEFT, RIGHT o NONE)")
            return
        if r != self.req:
            self.get_logger().info(f"solicitud de cambio de carril: {r}")
        self.req = r

    def on_camera_info(self, msg):
        k = list(msg.k)
        if k[0] > 0:
            self.cam_info = (float(k[0]), float(k[2]), float(k[5]), int(msg.width), int(msg.height))

    def on_speed(self, msg):
        self.speed, self.speed_t = float(msg.data) * self.p.speed_scale, time.monotonic()

    def on_yaw(self, msg):
        w = float(msg.data)
        if abs(w) < 60.0:                          # mismo filtro de picos que preload_spdg_yaw
            self.yaw, self.yaw_t = w * self.p.yaw_rate_scale, time.monotonic()

    @staticmethod
    def _fresh(v, t, max_s=2.0):
        return v if (v is not None and time.monotonic() - t < max_s) else None

    def decode(self, msg):
        if isinstance(msg, CompressedImage):
            return cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
        enc = msg.encoding.lower()                  # sensor_msgs/Image
        ch = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4, "mono8": 1}.get(enc)
        if ch is None:
            self.get_logger().error(f"encoding de Image no soportado: {msg.encoding}", throttle_duration_sec=5.0)
            return None
        img = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch]
        img = img.reshape(msg.height, msg.width, ch) if ch > 1 else img.reshape(msg.height, msg.width)
        conv = {"rgb8": cv2.COLOR_RGB2BGR, "bgra8": cv2.COLOR_BGRA2BGR, "rgba8": cv2.COLOR_RGBA2BGR, "mono8": cv2.COLOR_GRAY2BGR}
        return cv2.cvtColor(img, conv[enc]) if enc in conv else img

    def setup_camera(self, w, h):
        p = self.p
        intr, src = None, "FOV 90 por defecto"
        if p.intrinsics_conf:
            sec = p.intrinsics_section or ("RIGHT_CAM_FHD1200" if "/right/" in p.image_topic else "LEFT_CAM_FHD1200")
            intr = load_intrinsics(p.intrinsics_conf, sec)
            src = f"{p.intrinsics_conf} [{sec}]"
            if intr and w != 1920:                  # el .conf FHD1200 esta en pixeles de 1920x1200
                s = w / 1920.0
                intr = (intr[0] * s, intr[1] * s, intr[2] * s)
        elif self.cam_info:
            fx, cx, cy, iw, ih = self.cam_info
            s = (w / iw) if iw else 1.0
            intr, src = (fx * s, cx * s, cy * s), p.camera_info_topic
        prep0, self.cam = build_preprocess(intr, p.cam_height, src_w=w, src_h=h)

        def prep(bgr):
            out = prep0(bgr)
            if out.shape[0] < INFER_H:              # imagen mas "ancha" que 16:9: se rellena abajo (cy no cambia)
                out = cv2.copyMakeBorder(out, 0, INFER_H - out.shape[0], 0, 0, cv2.BORDER_CONSTANT)
            return out
        self.prep = prep
        self.estimator = LaneEstimator(self.hood, use_lead=not p.no_lead, use_road=not p.no_road_shape, hold_s=p.hold_s,
                                       road_center_fallback=p.road_center_fallback,
                                       shape_filter=(p.mode == "classic" and not p.no_clean), min_area=1 if p.no_clean else 25)
        self.get_logger().info(f"camara {w}x{h} | intrinsecos: {src} | f={self.cam.f:.1f}px cx={self.cam.cx:.0f} "
                               f"cy={self.cam.cy:.0f} | altura={p.cam_height} m")

    # ------------------------------------------------------------ un cuadro --
    def on_image(self, msg):
        p = self.p
        raw = self.decode(msg)
        if raw is None:
            return
        if self.prep is None:
            # sin .conf: espera hasta 2 s a camera_info para tener fx/cx/cy reales; despues usa FOV 90
            if not p.intrinsics_conf and self.cam_info is None and p.camera_info_topic:
                if self.first_img is None:
                    self.first_img = time.monotonic()
                if time.monotonic() - self.first_img < 2.0:
                    return
            self.setup_camera(raw.shape[1], raw.shape[0])

        st = msg.header.stamp
        stamp = st.sec + st.nanosec * 1e-9
        if stamp <= 0:
            stamp = time.monotonic()
        if self.t0 is None:
            self.t0 = stamp
        t = stamp - self.t0                         # reloj del sensor: el Kalman y el 'hold' se miden con el

        frame = self.prep(raw)
        t_a = time.perf_counter()
        mask, boxes = self.perceive(frame, self.cam)
        boxes = filter_boxes(boxes, self.hood)
        objs = self.tracker.update(boxes_to_positions(boxes, self.cam, p.cam_x, p.cam_y, p.obj_len), t)
        v = self._fresh(self.speed, self.speed_t)
        w = self._fresh(self.yaw, self.yaw_t)
        obj_ok = False if p.mode == "classic" else None
        mask, lane_py = self.estimator.update(frame, mask, objs, self.cam, t, v, w)
        t_inf = (time.perf_counter() - t_a) * 1e3

        fid, self.fid = self.fid, self.fid + 1
        req = self.req
        self.link.publish(make_msg(fid, lane_py, objs, req, v, t_s=t, objects_valid=obj_ok))
        cmd = self.link.wait_cmd(fid, p.timeout)
        if cmd is None:
            self.timeouts += 1
            self.get_logger().error("TIMEOUT: el automata no respondio (¿esta corriendo? ¿puertos 5555/5556 libres?)",
                                    throttle_duration_sec=2.0)
            return
        self.publish(cmd, lane_py, objs, req, v, t, t_inf, frame, mask, boxes, msg.header)

    def publish(self, cmd, lane, objs, req, v, t, t_inf, frame, mask, boxes, header):
        p, log = self.p, self.get_logger()
        changed = self.deb.update(cmd["state"])
        shown = self.deb.shown
        lc_l, lc_r = cmd.get("lc_left_ok"), cmd.get("lc_right_ok")
        if lc_l is None:
            log.error("el automata no manda lc_left_ok/lc_right_ok: es el binario VIEJO. Recompila automaton/ "
                      "(cmake --build automaton/build)", throttle_duration_sec=10.0)
        asked = bool(cmd["lane_change_asked"])
        ok = bool(cmd["lane_change_ok"]) if asked else False

        out = dict(cmd)
        out.update(request=req, state_shown=shown, t_s=round(t, 3), speed_mps=v, n_objects=len(objs),
                   infer_ms=round(t_inf, 1), lane=lane)
        self.pub_dec.publish(String(data=json.dumps(out, ensure_ascii=False, default=float)))
        self.pub_state.publish(String(data=shown))
        self.pub_steer.publish(Float64(data=float(cmd["steer_rad"])))
        self.pub_dep.publish(Bool(data=bool(cmd["departing"])))
        self.pub_left.publish(Bool(data=bool(lc_l)))
        self.pub_right.publish(Bool(data=bool(lc_r)))
        self.pub_ok.publish(Bool(data=ok))

        # consola: solo eventos (como run_clips.py)
        e_y = lane["lateral_error_m"]
        self.lean = lean_side(e_y, self.lean, p.lean_deadband) if lane["valid"] else None
        ltxt = lean_text(self.lean, e_y)
        if changed or self.fid == 1:
            log.info(f"estado {shown} | {ltxt} | {steer_text(cmd['steer_rad'])}" + (f" | motivo: {cmd['reason']}" if cmd["reason"] else ""))
        if (lc_l, lc_r) != self.lc_prev:
            self.lc_prev = (lc_l, lc_r)
            why = lambda ok_, r: "" if ok_ else f" ({r})"
            log.info(f"CAMBIO DE CARRIL disponible: IZQ {lc_word(lc_l)}{why(lc_l, cmd.get('lc_left_reason', ''))} | "
                     f"DER {lc_word(lc_r)}{why(lc_r, cmd.get('lc_right_reason', ''))}")
        if asked:
            key = (req, ok)
            if key != self.lc_key:
                self.lc_key = key
                log.info(f"CAMBIO DE CARRIL {req}: {'TRUE' if ok else 'FALSE'}" + (f" ({cmd['reason']})" if cmd["reason"] else ""))
        else:
            self.lc_key = None

        if self.pub_img is not None and self.pub_img.get_subscription_count() > 0:
            line3 = (f"e_psi {math.degrees(lane['heading_error_rad']):+.1f} deg   ancho {lane['lane_width_m']:.2f} m"
                     if lane["valid"] else "sin carril")
            if asked:
                line3 = f"CAMBIO {req}: {'OK' if ok else 'NO'}   " + line3
            hud = dict(state=shown, line2=ltxt, line3=line3, steer_rad=cmd["steer_rad"], lc=dict(left=lc_l, right=lc_r, req=req))
            polys = lane_polylines(self.estimator, self.cam) if p.draw_lanes else ()
            vis = draw_overlay(frame, mask, boxes, hud, "camara", t, None, polys)
            okj, jpeg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, int(p.image_jpeg_quality)])
            if okj:
                self.pub_img.publish(CompressedImage(header=header, format="jpeg", data=jpeg.tobytes()))

    def close(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2.0)
            except Exception:
                self.proc.kill()


def main():
    rclpy.init()
    node = LdaCameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
