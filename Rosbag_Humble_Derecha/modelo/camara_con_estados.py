"""Procesa imagenes de la camara derecha en vivo con ROS 2 Humble."""
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage

from clip_vision import classic_lane_mask, hood_mask
from link import Link, make_msg
from lane_model import LaneEstimator, lane_polylines
try:
    from run_clips import build_preprocess, draw_overlay
except ModuleNotFoundError as error:
    if error.name != "run_clips":
        raise
    from run_clips_rosbag import build_preprocess, draw_overlay


class CamaraDerecha(Node):
    def __init__(self):
        super().__init__("percepcion_camara_derecha")
        entrada = "/zed_x_front/right/image_color/compressed"
        salida = "/percepcion/imagen_procesada/compressed"
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.publisher = self.create_publisher(CompressedImage, salida, 1)
        self.create_subscription(CompressedImage, entrada, self.procesar, qos)
        self.link = Link()
        self.frame_id = 0
        self.estado = None
        self.size = None
        self.get_logger().info(f"Entrada: {entrada} | Salida: {salida}")

    def procesar(self, msg):
        if not len(msg.data):
            return
        raw = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            return
        h, w = raw.shape[:2]
        if self.size != (w, h):
            self.prep, self.cam = build_preprocess(None, 1.4, w, h)
            self.size = (w, h)
            self.estimator = LaneEstimator(hood_mask(720, 1280))
        frame = self.prep(raw)
        if frame.shape[:2] != (720, 1280):
            self.get_logger().warning("Resolucion incompatible con el modelo", throttle_duration_sec=10)
            return
        stamp = msg.header.stamp
        t = stamp.sec + stamp.nanosec * 1e-9
        mask, boxes = classic_lane_mask(frame, self.cam)
        mask, lane = self.estimator.update(frame, mask, [], self.cam, t)
        self.frame_id += 1
        self.link.publish(make_msg(self.frame_id, lane, [], t_s=t, objects_valid=False))
        respuesta = self.link.poll_cmd()
        if respuesta and respuesta.get("state") != self.estado:
            self.estado = respuesta.get("state")
            self.get_logger().info(f"Estado del automata: {self.estado}")
        imagen = draw_overlay(frame, mask, boxes, None, "Derecha", t,
                              polys=lane_polylines(self.estimator, self.cam))
        ok, jpeg = cv2.imencode(".jpg", imagen)
        if ok:
            salida = CompressedImage(header=msg.header, format="jpeg", data=jpeg.tobytes())
            self.publisher.publish(salida)


if __name__ == "__main__":
    rclpy.init()
    node = CamaraDerecha()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
