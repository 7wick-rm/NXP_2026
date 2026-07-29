# Copyright 2024-2026 NXP
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
import cv2
import numpy as np
import os

from ultralytics import YOLO

CONFIDENCE_THRESHOLD = 0.5


class ObjectRecognizer(Node):
    """
    ROS 2 Node that processes raw camera images to recognize traffic sign boards.
    It publishes the detected sign type/labels on the `/sign_board_detection` topic.
    """
    def __init__(self):
        super().__init__('object_recognizer')

        # Subscription for camera images. 
        self.subscription_camera = self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self.camera_image_callback,
            10)

        # Publisher for sign board detection results.
        self.publisher_sign = self.create_publisher(
            String,
            '/sign_board_detection',
            10)
        
        model_path = "/home/sathwik/best.pt"

        self.model = YOLO(model_path)
        self.get_logger().info(f"Loaded YOLO model from {model_path}")
        self.get_logger().info(f"Class names: {self.model.names}")  # NEW sanity check

        self.last_published_label = None

        self.get_logger().info("Object Recognizer Node started. Waiting for images...")

    def camera_image_callback(self, message):
        """Processes incoming camera frames to classify traffic signs."""
        # Convert compressed image message to OpenCV format -- UNCHANGED from original.
        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is None:  # NEW: small safety check, original didn't guard against a bad decode
            return

        sign_detected = self.classify_sign(image)

        
        if sign_detected is not None and sign_detected != self.last_published_label:
            msg = String()
            msg.data = sign_detected
            self.publisher_sign.publish(msg)
            self.get_logger().info(f"Detected Sign Board: {sign_detected}")
            self.last_published_label = sign_detected
        elif sign_detected is None:
            # NEW: reset tracking so the next real detection (even if it's
            # the same label as before) gets published again.
            self.last_published_label = None

    def classify_sign(self, image):
        """
        Runs YOLO inference, detects ALL visible letter and direction
        boxes, and pairs each letter with its physically closest
        direction box (nearest-neighbor by box-center distance) -- since
        each panel shows one letter directly above its arrow, the nearest
        direction box to a letter should be its actual pair, even if
        other panels are noisy/missing that frame.
        """

        try:
            results = self.model.predict(source=image, conf=CONFIDENCE_THRESHOLD, verbose=False)
        except Exception as e:
            self.get_logger().debug(f"Inference failed: {e}")
            return None

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return None

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()   # [N, 4] -> x1,y1,x2,y2 per box
        classes = boxes.cls.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()

        letter_boxes = []     # list of dicts: {center: (x,y), label, conf}
        direction_boxes = []

        for i in range(len(classes)):
            label = self.model.names[int(classes[i])]
            cx = (xyxy[i][0] + xyxy[i][2]) / 2.0
            cy = (xyxy[i][1] + xyxy[i][3]) / 2.0
            entry = {"center": (cx, cy), "label": label, "conf": float(confidences[i])}
            if label.lower() in ("left", "right", "straight", "up"):
                direction_boxes.append(entry)
            else:
                letter_boxes.append(entry)

        if not letter_boxes or not direction_boxes:
            return None

        
        letter_boxes.sort(key=lambda b: -b["conf"])
        used_direction_indices = set()
        pairs = []

        for letter_entry in letter_boxes:
            lx, ly = letter_entry["center"]
            best_dist = None
            best_j = None
            for j, dir_entry in enumerate(direction_boxes):
                if j in used_direction_indices:
                    continue
                dx, dy = dir_entry["center"]
                dist = ((lx - dx) ** 2 + (ly - dy) ** 2) ** 0.5
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_j = j
            if best_j is not None:
                used_direction_indices.add(best_j)
                direction_label = direction_boxes[best_j]["label"].lower()
                pairs.append(f"{letter_entry['label']}_{direction_label}")

        if not pairs:
            return None

        combined = ",".join(pairs)
        self.get_logger().debug(f"Paired detections (nearest-neighbor): {combined}")
        return combined

    # def get_direction_for_destination(self, combined_detections, target_letter):
    #     """
    #     Given the combined string from classify_sign() (e.g.
    #     "A_left,B_up,C_left") and your target destination letter (e.g.
    #     "A" from the server), returns just the matching direction
    #     ("left"), or None if that letter wasn't seen this frame.
    #     """
    #     if combined_detections is None or target_letter is None:
    #         return None
    #     for pair in combined_detections.split(","):
    #         parts = pair.split("_", 1)
    #         if len(parts) != 2:
    #             continue
    #         letter, direction = parts
    #         if letter.upper() == target_letter.upper():
    #             return direction.lower()
    #     return None


def main(args=None):
    rclpy.init(args=args)
    node = ObjectRecognizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()