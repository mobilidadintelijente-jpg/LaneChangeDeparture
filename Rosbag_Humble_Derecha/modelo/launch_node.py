"""Procesa y publica imagenes comprimidas de ROS 2 en vivo."""
import argparse
import configparser
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from clip_vision import (LaneTracker, StateDebouncer, classic_lane_mask, filter_boxes, hood_mask,
                         lean_side, lean_text, steer_text)
from lane_model import LaneEstimator, lane_polylines
from link import Link, make_msg
from perception import CameraModel, SimpleTracker, boxes_to_positions, lane_from_mask

import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage

IMG_TOPIC = "/zed_x_front/right/image_color/compressed"
OUTPUT_TOPIC = "/percepcion/imagen_procesada/compressed"
INFER_W, INFER_H = 1280, 720

C = dict(reset="\033[0m", green="\033[92m", yellow="\033[93m", red="\033[91m", dim="\033[2m", cyan="\033[96m")
STATE_COLOR = dict(LANE_KEEPING="green", CORRECTING="yellow", DEGRADED="red")
STATE_BGR = dict(LANE_KEEPING=(80, 220, 80), CORRECTING=(0, 220, 255), DEGRADED=(60, 60, 255))
SRC_TXT = dict(left_only="1 linea (izq) + virtual", right_only="1 linea (der) + virtual",
               held="HOLD ultimo bueno", none="sin carril")


def col(txt, name, on=True):
    return f"{C[name]}{txt}{C['reset']}" if on else txt


LC_BGR = {True: (80, 220, 80), False: (60, 60, 255), None: (150, 150, 150)}


def lc_word(ok):
    """True/False/None -> SI / NO / ?  (None = el automata no informo; binario viejo sin recompilar)."""
    return "?" if ok is None else ("SI" if ok else "NO")


def lc_console(left, right, lreason="", rreason="", use=True):
    """Texto de consola: IZQ SI | DER NO, con el motivo de cada lado que esta bloqueado."""
    def side(name, ok, why):
        c = "dim" if ok is None else ("green" if ok else "red")
        txt = col(f"{name} {lc_word(ok)}", c, use)
        return txt + (f" ({why})" if (ok is False and why) else "")
    return f"{side('IZQ', left, lreason)}  |  {side('DER', right, rreason)}"


# ---------------------------------------------------------------- camara ----
class CalibratedCamera(CameraModel):
    """CameraModel con la focal y el punto principal reales del ZED (ya escalados al cuadro de 1280x720)."""

    def __init__(self, f, cx, cy, height_m):
        super().__init__(INFER_W, INFER_H, 90.0, height_m)
        self._f, self._cx, self._cy = f, cx, cy

    @property
    def f(self):
        return self._f

    @property
    def cx(self):
        return self._cx

    @property
    def cy(self):
        return self._cy


def load_intrinsics(conf_path, section="LEFT_CAM_FHD1200"):
    """Devuelve (fx, cx, cy) en pixeles del cuadro 1920x1200, o None si no se pudo leer."""
    try:
        cp = configparser.ConfigParser()
        cp.read(conf_path)
        s = cp[section]
        return float(s["fx"]), float(s["cx"]), float(s["cy"])
    except Exception as e:
        print(f"[aviso] no pude leer intrinsecos ({conf_path}: {e}); uso FOV 90 por defecto")
        return None


def build_preprocess(intr, cam_height, src_w=1920, src_h=1200):
    """Escala 1920x1200 -> 1280x800 (misma proporcion) y recorta 720 filas alrededor del horizonte,
    para no deformar la imagen antes de YOLOPv2 (que trabaja a 1280x720)."""
    s = INFER_W / src_w
    h_scaled = int(round(src_h * s))
    if intr:
        fx, cx, cy = intr[0] * s, intr[1] * s, intr[2] * s
    else:
        fx, cx, cy = INFER_W / (2 * math.tan(math.radians(45))), INFER_W / 2, h_scaled / 2
    top = int(np.clip(round(cy - INFER_H / 2), 0, max(0, h_scaled - INFER_H)))
    cam = CalibratedCamera(fx, cx, cy - top, cam_height)

    def prep(bgr):
        if bgr.shape[1] != INFER_W:
            bgr = cv2.resize(bgr, (INFER_W, int(round(bgr.shape[0] * INFER_W / bgr.shape[1]))), interpolation=cv2.INTER_AREA)
        return bgr[top:top + INFER_H]
    return prep, cam


# ------------------------------------------------------------ percepcion ----
def _resolve(path, base):
    """Ruta tal cual si existe desde donde corres; si no, relativa a Version3/ (carpeta padre de python/)."""
    p = Path(path)
    if p.exists():
        return p.resolve()
    q = (base / path).resolve()
    return q if q.exists() else p


def make_perceiver(a):
    if a.mode == "yolop":
        from perception import YolopV2
        version3 = Path(__file__).resolve().parent.parent
        ydir = _resolve(a.yolop_dir or "YOLOPv2", version3)
        weights = _resolve(a.weights, ydir) if a.weights else ydir / "data" / "weights" / "yolopv2.pt"
        if not (ydir / "utils" / "utils.py").exists():
            sys.exit(f"No encuentro YOLOPv2/utils/utils.py en: {ydir}\n"
                     f"Pasa --yolop-dir con la ruta a la carpeta YOLOPv2 (la que tiene utils/ y data/).")
        if not weights.exists():
            sys.exit(f"No encuentro los pesos: {weights}\nPasa --weights con la ruta a yolopv2.pt.")
        print(f"YOLOPv2: dir={ydir}\n         pesos={weights}")
        yolo = YolopV2(str(ydir), str(weights), a.device)
        return lambda frame, cam: yolo(frame)
    return classic_lane_mask


def find_automaton(explicit):
    if explicit:
        return Path(explicit)
    here = Path(__file__).resolve().parent
    for p in [here.parent / "automaton" / "build" / n for n in ("lda_automaton.exe", "lda_automaton")] + \
             [here.parent / "automaton" / "build" / "Release" / "lda_automaton.exe"]:
        if p.exists():
            return p
    return None


def spawn_automaton(a):
    exe = find_automaton(a.automaton)
    if exe is None:
        sys.exit("No encontre lda_automaton. Compilalo (cmake -S automaton -B automaton/build && cmake --build automaton/build) "
                 "o pasa --automaton RUTA, o arrancalo tu aparte y usa --no-spawn.")
    cmd = [str(exe), "-v", "--hz", str(a.hz)]
    for flag, val in (("--kl", a.kl), ("--kh", a.kh), ("--ff", a.ff), ("--min-dist", a.min_dist), ("--min-ttc", a.min_ttc),
                      ("--headway", a.headway), ("--lc-confirm", a.lc_confirm), ("--max-obj-age-ms", a.max_obj_age_ms),
                      ("--recover-ey", a.recover_ey), ("--lane-margin", a.lane_margin),
                      ("--max-heading-deg", a.max_heading_deg), ("--side-front", a.side_front), ("--side-rear", a.side_rear),
                      ("--lc-duration", a.lc_duration), ("--steer-margin", a.steer_margin), ("--max-lat-accel", a.max_lat_accel),
                      ("--min-lc-speed", a.min_lc_speed), ("--oncoming-speed", a.oncoming_speed)):
        if val is not None:
            cmd += [flag, str(val)]
    if a.assist_only:
        cmd.append("--assist-only")
    if a.lane_fallback == "on":      # solo la fusion opcional necesita el autómata nuevo; por defecto sirve el original
        cmd += ["--lane-width", str(a.lane_width_prior), "--lane-hold", str(a.lane_hold)]
    # El autómata tiene watchdog de 0.3 s; con inferencia lenta damos margen (lockstep publica justo antes de esperar).
    cmd += ["--max-age-ms", str(a.max_age_ms)]
    proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)

    def pump():
        for line in proc.stderr:
            if not a.quiet:
                print(col("    " + line.rstrip(), "dim", not a.no_color))
    threading.Thread(target=pump, daemon=True).start()
    time.sleep(0.5)
    if proc.poll() is not None:
        time.sleep(0.2)
        sys.exit(f"\nEl automata se cerro al arrancar (codigo {proc.returncode}): {exe}\n"
                 "Si arriba dice 'arg desconocido', ese lda_automaton.exe es una version vieja: recompilalo "
                 "(cmake -S automaton -B automaton/build ... && cmake --build automaton/build) y confirma con test_logic.exe.")
    return proc


# -------------------------------------------------------------- dibujo ------
def draw_overlay(img, mask, boxes, hud, name, t, hood=None, polys=()):
    """El HUD (estado y numeros) viene 'congelado' en `hud`; la mascara y las cajas si cambian en cada cuadro."""
    out = img.copy()
    if hood is not None:                                   # contorno del cofre ignorado (--show-hood)
        cnts, _ = cv2.findContours(hood, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (0, 0, 255), 2)
    if mask is not None and mask.any():
        m = cv2.dilate((mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        out[m] = (0.35 * out[m] + 0.65 * np.array((0, 255, 0))).astype(np.uint8)
    for (x1, y1, x2, y2, c) in boxes:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (255, 160, 0), 2)
    for side, virtual, pts in polys:                       # --draw-lanes: fronteras del carril usado
        p = [(int(u), int(v)) for u, v in pts if 0 <= u < INFER_W and 0 <= v < INFER_H]
        for i in range(len(p) - 1):
            if virtual and i % 2:
                continue
            cv2.line(out, p[i], p[i + 1], (255, 0, 255) if virtual else (0, 230, 255), 3, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (INFER_W, 118), (0, 0, 0), -1)
    if hud:
        bgr = STATE_BGR.get(hud["state"], (200, 200, 200))
        cv2.putText(out, hud["state"], (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, bgr, 2, cv2.LINE_AA)
        cv2.putText(out, hud["line2"], (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(out, hud["line3"][:120], (12, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
        cxb = INFER_W // 2                                 # barra de direccion (izquierda = barra a la izquierda)
        cv2.line(out, (cxb, INFER_H - 30), (cxb, INFER_H - 10), (255, 255, 255), 2)
        frac = float(np.clip(hud["steer_rad"] / math.radians(30), -1, 1))
        cv2.rectangle(out, (cxb, INFER_H - 28), (cxb - int(frac * 250), INFER_H - 12), bgr, -1)
    cv2.putText(out, f"{name} t={t:.1f}s", (INFER_W - 300, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    if hud and hud.get("lc"):                              # ¿se puede cambiar de carril? (siempre visible, haya o no solicitud)
        lc = hud["lc"]
        for i, (lbl, key, side) in enumerate((("IZQ", "left", "LEFT"), ("DER", "right", "RIGHT"))):
            ok = lc.get(key)
            y = 68 + 30 * i
            cv2.circle(out, (INFER_W - 300, y - 6), 9, LC_BGR[ok], -1, cv2.LINE_AA)
            cv2.putText(out, f"CAMBIO {lbl}: {lc_word(ok)}", (INFER_W - 282, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, LC_BGR[ok], 2, cv2.LINE_AA)
            if lc.get("req") == side:                      # la capa superior pidio este lado
                cv2.putText(out, "(pedido)", (INFER_W - 110, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# ------------------------------------------------------------ un clip -------
def run_live(a, node, link, perceive):
    latest = None

    def receive(message):
        nonlocal latest
        latest = message

    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    publisher = node.create_publisher(CompressedImage, OUTPUT_TOPIC, 1)
    node.create_subscription(CompressedImage, a.topics, receive, qos)
    node.get_logger().info(f"Entrada: {a.topics} | Salida: {OUTPUT_TOPIC}")
    tracker = SimpleTracker(memory_s=a.cam_memory_s)
    hood = None if a.no_hood_mask else hood_mask(INFER_H, INFER_W)
    ltrack = LaneTracker(hood, smooth=a.smooth, gate=not a.no_gate, road_check=not a.no_road_check,
                         shape_filter=(a.mode == "classic" and not a.no_clean), min_area=1 if a.no_clean else 25)
    estimator = None
    if a.lane_model == "curved":
        estimator = LaneEstimator(hood, use_lead=not a.no_lead, use_road=not a.no_road_shape, hold_s=a.hold_s,
                                  road_center_fallback=a.road_center_fallback,
                                  shape_filter=(a.mode == "classic" and not a.no_clean), min_area=1 if a.no_clean else 25)
    deb = StateDebouncer(a.state_min_frames)
    use = not a.no_color
    if a.lane_fallback == "on":
        from lane_obs import boundary_polylines, lane_observations    # opcional (fusion de una linea en el C++)
    elif a.draw_lanes and estimator is None:
        from lane_obs import boundary_polylines

    first_stamp = None
    size = None
    sent = 0
    published = 0
    seen = 0
    lean = hud = None
    last_hud_t = float("-inf")
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.5)
        if latest is None:
            continue
        dec, latest = latest, None
        seen += 1
        if (seen - 1) % a.stride or not len(dec.data):
            continue
        raw = cv2.imdecode(np.frombuffer(dec.data, np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            continue
        height, width = raw.shape[:2]
        if size != (width, height):
            prep, cam = build_preprocess(None, a.cam_height, width, height)
            size = (width, height)
        frame = prep(raw)
        if frame.shape[:2] != (INFER_H, INFER_W):
            node.get_logger().warning("Formato de imagen incompatible", throttle_duration_sec=5)
            continue
        stamp = dec.header.stamp
        ns = stamp.sec * 10**9 + stamp.nanosec or node.get_clock().now().nanoseconds
        if first_stamp is None:
            first_stamp = ns
        t = (ns - first_stamp) * 1e-9
        mask, boxes = perceive(frame, cam)
        boxes = filter_boxes(boxes, hood)
        objs = tracker.update(boxes_to_positions(boxes, cam, a.cam_x, a.cam_y, a.obj_len), t)
        if estimator is not None:
            mask, lane_py = estimator.update(frame, mask, objs, cam, t, None, None)
        else:
            mask, lane_py = ltrack.update(frame, mask, cam)
        obs = lane_observations(mask, cam) if a.lane_fallback == "on" else None
        req = a.request if t >= a.request_at else "NONE"
        fid = sent
        sent += 1
        link.publish(make_msg(fid, lane_py, objs, req, None, lane_obs=obs, t_s=t,
                              objects_valid=False if a.mode == "classic" else None))
        cmd = link.wait_cmd(fid, a.timeout)
        if cmd is None or cmd.get("frame_id") != fid:
            node.get_logger().warning("Sin respuesta del automata para este cuadro", throttle_duration_sec=2)
            continue
        lane = cmd.get("lane_used") or lane_py
        src = cmd.get("lane_source", "input")
        changed = deb.update(cmd["state"])
        shown = deb.shown
        lean = lean_side(lane["lateral_error_m"], lean, a.lean_deadband) if lane["valid"] else None
        ltxt = lean_text(lean, lane["lateral_error_m"])
        stxt = steer_text(cmd["steer_rad"])
        lc_l, lc_r = cmd.get("lc_left_ok"), cmd.get("lc_right_ok")
        if changed or published == 0:
            node.get_logger().info(f"Estado: {shown}")
        if a.json:
            print(json.dumps(cmd, ensure_ascii=False))
        lc_now = dict(left=lc_l, right=lc_r, req=req)
        if hud is None or changed or (hud.get("lc") or {}).get("left") != lc_l or (hud.get("lc") or {}).get("right") != lc_r \
                or (hud.get("lc") or {}).get("req") != req or a.hud_hz <= 0 or (t - last_hud_t) >= 1.0 / a.hud_hz:
            line3 = f"{stxt}   e_psi {math.degrees(lane['heading_error_rad']):+.1f} deg   ancho {lane['lane_width_m']:.2f} m" \
                if lane["valid"] else "sin carril"
            if cmd["lane_change_asked"]:
                line3 = f"CAMBIO {req}: {'OK' if cmd['lane_change_ok'] else 'NO'}   " + line3
            hud = dict(state=shown, line2=ltxt, line3=line3.replace("°", " deg"), steer_rad=cmd["steer_rad"], lc=lc_now)   # cv2.putText no dibuja "°"
            last_hud_t = t
        polys = (lane_polylines(estimator, cam) if estimator is not None else
                 boundary_polylines(cam, src, lane)) if a.draw_lanes else ()
        vis = draw_overlay(frame, mask, boxes, hud, "Camara", t, hood if a.show_hood else None, polys)
        ok, jpeg = cv2.imencode(".jpg", vis)
        if ok:
            publisher.publish(CompressedImage(header=dec.header, format="jpeg", data=jpeg.tobytes()))
            published += 1
            if a.max_frames and published >= a.max_frames:
                break


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topics", metavar="TOPICO", default=IMG_TOPIC, help="topico de imagen comprimida de entrada")
    ap.add_argument("--mode", choices=["classic", "yolop"], default="classic",
                    help="classic = umbral blanco/amarillo sin red (solo carril); yolop = YOLOPv2 (carril + vehiculos)")
    ap.add_argument("--yolop-dir", default=None, help="carpeta YOLOPv2 (por defecto Version3/YOLOPv2)")
    ap.add_argument("--weights", default=None, help="yolopv2.pt (por defecto <yolop-dir>/data/weights/yolopv2.pt)")
    ap.add_argument("--device", default="cuda")
    for nm, hp in (("side-front", "m: la zona lateral llega hasta aqui delante de la defensa delantera (def. 1.5)"),
                   ("side-rear", "m: ... y hasta aqui detras de la defensa trasera, punto ciego (def. 3.0)"),
                   ("lc-duration", "s: duracion tipica del cambio de carril para la factibilidad (def. 4.0)"),
                   ("steer-margin", "fraccion del volante maximo permitida en el cambio (def. 0.8)"),
                   ("max-lat-accel", "m/s2: aceleracion lateral maxima, curva + maniobra (def. 3.0)"),
                   ("min-lc-speed", "m/s: por debajo no se cambia de carril (def. 1.0)"),
                   ("oncoming-speed", "m/s: velocidad absoluta del objeto menor que -esto = contraflujo (def. 1.0)")):
        ap.add_argument("--" + nm, type=float, help="(automata) " + hp)
    ap.add_argument("--cam-x", type=float, default=0.0, help="(--objects camera) m: la camara esta ADELANTE del centro del auto "
                    "(= x de la camara en base_footprint - --ego-center-x; con tu bag ~ 1.639 - ego-center-x)")
    ap.add_argument("--cam-y", type=float, default=0.0, help="(--objects camera) m: la camara esta a la IZQUIERDA del eje del auto")
    ap.add_argument("--obj-len", type=float, default=4.5, help="(--objects camera) m: largo supuesto del auto detectado; la base del bbox es su TRASERA, se suma la mitad para llegar a su centro (0 = como antes)")
    ap.add_argument("--cam-memory-s", type=float, default=4.0, help="(--objects camera) s que un auto confirmado sigue en la lista tras salir de la vista de la camara "
                    "(al costado o bajo el cofre), extrapolado con su velocidad relativa; 0 = apagada")
    ap.add_argument("--cam-height", type=float, default=1.4, help="altura de la camara sobre el piso (m). AJUSTALA a tu montaje")
    # filtros de percepcion
    ap.add_argument("--no-hood-mask", action="store_true", help="NO ignorar el cofre del auto")
    ap.add_argument("--show-hood", action="store_true", help="dibujar el contorno del cofre ignorado (para ajustarlo)")
    ap.add_argument("--no-clean", action="store_true", help="sin limpieza de manchas/formas en la mascara")
    ap.add_argument("--no-gate", action="store_true",
                    help="NO limitar la mascara a las 2 fronteras del carril propio (guardarrail, camellon, vehiculos y maleza pasan)")
    ap.add_argument("--no-road-check", action="store_true", help="NO exigir que las marcas esten rodeadas de asfalto")
    ap.add_argument("--smooth", type=float, default=0.5, help="peso de la medicion nueva en el suavizado del carril (0 = sin suavizar)")
    # presentacion
    ap.add_argument("--state-min-frames", type=int, default=3,
                    help="un estado nuevo se muestra solo tras N cuadros seguidos (anti-parpadeo; 1 = sin filtro)")
    ap.add_argument("--hud-hz", type=float, default=2.0, help="refresco de los numeros del HUD (0 = cada cuadro)")
    ap.add_argument("--lean-deadband", type=float, default=0.10, help="m: dentro de este margen se dice 'centrado'")
    ap.add_argument("--draw-lanes", action="store_true", help="dibujar las fronteras del carril usado (requiere cam-height calibrada)")
    # modelo de carril (curvas + extrapolacion + autos de adelante)
    ap.add_argument("--lane-model", choices=["curved", "legacy"], default="curved",
                    help="curved = parabola en el piso + autos de adelante + calle + Kalman (curvas, cambio de carril); legacy = el anterior")
    ap.add_argument("--no-lead", action="store_true", help="(curved) NO usar el rastro de los autos de adelante")
    ap.add_argument("--no-road-shape", action="store_true", help="(curved) NO usar la forma de la calle (asfalto)")
    ap.add_argument("--hold-s", type=float, default=0.8, help="(curved) s que se sigue prediciendo el carril sin medicion nueva")
    ap.add_argument("--road-center-fallback", action="store_true",
                    help="(curved) sin marcas ni autos y calle angosta, usar el centro de la calle como carril (poco confiable)")
    # fusion opcional de una linea (decide el automata C++ nuevo; apagada = comportamiento original)
    ap.add_argument("--lane-fallback", choices=["on", "off"], default="off",
                    help="on = si falta una linea, el automata (C++ nuevo) crea una frontera virtual; off = original")
    ap.add_argument("--lane-width-prior", type=float, default=3.5, help="(fallback on) ancho de carril previo, m")
    ap.add_argument("--lane-hold", type=float, default=0.6, help="(fallback on) s que se retiene el ultimo carril bueno")
    ap.add_argument("--stride", type=int, default=1, help="procesar 1 de cada N cuadros (10 Hz nativos)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--request", choices=["NONE", "LEFT", "RIGHT"], default="NONE", help="pedir cambio de carril")
    ap.add_argument("--request-at", type=float, default=0.0, help="s del clip desde los que se pide el cambio")
    ap.add_argument("--json", action="store_true", help="imprimir tambien el JSON crudo de cada decision")
    ap.add_argument("--quiet", action="store_true", help="no mostrar el log -v del automata")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--timeout", type=float, default=2.0, help="s de espera por decision")
    # automata
    ap.add_argument("--automaton", help="ruta a lda_automaton(.exe); por defecto automaton/build/")
    ap.add_argument("--no-spawn", action="store_true", help="el automata ya esta corriendo en otra terminal")
    ap.add_argument("--hz", type=float, default=50.0)
    ap.add_argument("--max-age-ms", type=float, default=300.0)
    ap.add_argument("--kl", type=float); ap.add_argument("--kh", type=float); ap.add_argument("--ff", type=float)
    ap.add_argument("--min-dist", type=float); ap.add_argument("--min-ttc", type=float)
    ap.add_argument("--assist-only", action="store_true")
    ap.add_argument("--headway", type=float, help="s de distancia segura por velocidad del ego (por defecto 1.0 del automata)")
    ap.add_argument("--lc-confirm", type=int, help="cuadros seguidos de TRUE para anunciar TRUE (por defecto 1 = sin confirmar)")
    ap.add_argument("--max-obj-age-ms", type=float, help="edad maxima de la lista de objetos (por defecto 500 ms)")
    ap.add_argument("--recover-ey", type=float, help="m: |e_y| bajo el cual CORRECTING vuelve a LANE_KEEPING (por defecto 0.15)")
    ap.add_argument("--lane-margin", type=float, help="m: margen de seguridad de salida de carril (por defecto 0.30)")
    ap.add_argument("--max-heading-deg", type=float, help="grados: |e_psi| mayor => carril implausible => DEGRADED (por defecto 20; 0 = desactivado)")
    a = ap.parse_args()
    if a.stride < 1 or a.topics == OUTPUT_TOPIC:
        ap.error("Usa un stride positivo y un topico de entrada distinto al de salida.")
    perceive = make_perceiver(a)
    rclpy.init(args=[])
    node = rclpy.create_node("percepcion_camara_en_vivo")
    proc = None
    try:
        link = Link()
        if not a.no_spawn:
            proc = spawn_automaton(a)
        run_live(a, node, link, perceive)
    except KeyboardInterrupt:
        pass
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
