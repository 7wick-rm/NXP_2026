# # Copyright 2024-2026 NXP
# #
# # Licensed under the Apache License, Version 2.0 (the "License");
# # you may not use this file except in compliance with the License.
# # You may obtain a copy of the License at
# #
# #     http://www.apache.org/licenses/LICENSE-2.0
# #
# # Unless required by applicable law or agreed to in writing, software
# # distributed under the License is distributed on an "AS IS" BASIS,
# # WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# # See the License for the specific language governing permissions and
# # limitations under the License.

# """
# b3rb_ros_qr_detection V2
# =============================================================================
# - Grayscale + histogram equalization preprocessing
# - pyzbar (ZBar) detection -- more robust than OpenCV's QRCodeDetector against
#   motion blur, off-angle signs, and marginal image quality
# - Minimum QR pixel-size gate, computed from pyzbar's own polygon corners
#   (avoids publishing far-away, unreliable reads)
# - Debounce (only publishes when the decoded payload changes)
# """

# import rclpy
# from rclpy.node import Node
# from sensor_msgs.msg import CompressedImage
# from std_msgs.msg import String
# import cv2
# import numpy as np

# try:
#     from pyzbar import pyzbar
# except ImportError:
#     pyzbar = None

# # Minimum QR bounding-box side length (in pixels) to trust a detection.
# MIN_QR_SIDE_PX = 30


# class QRDetector(Node):
#     """
#     ROS 2 Node that processes raw camera images to scan for QR codes.
#     It publishes the detected QR code payload on the `/qr_detection` topic.
#     """
#     def __init__(self):
#         super().__init__('qr_detector')

#         self._last_published = None  # for debounce
#         self._miss_count = 0
#         self.MISS_RESET_THRESHOLD = 1   # consecutive missed frames before forgetting (for 0.5 and above speed = 12)


#         # Subscription for camera images.
#         self.subscription_camera = self.create_subscription(
#             CompressedImage,
#             '/camera/image_raw/compressed',
#             self.camera_image_callback,
#             10)

#         # Publisher for QR code detection results.
#         self.publisher_qr = self.create_publisher(
#             String,
#             '/qr_detection',
#             10)

#         if pyzbar is None:
#             self.get_logger().error(
#                 "pyzbar is not installed -- QR detection will not work. "
#                 "Run: pip install pyzbar")

#         self.get_logger().info("QR Detector Node started. Waiting for images...")

#     def camera_image_callback(self, message):
#         """Processes incoming camera frames to detect QR codes."""
#         np_arr = np.frombuffer(message.data, np.uint8)
#         image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

#         qr_data = self.detect_qr_code(image)

#         if qr_data is not None:
#             self._miss_count = 0
#             if qr_data != self._last_published:
#                 msg = String()
#                 msg.data = qr_data
#                 self.publisher_qr.publish(msg)
#                 self.get_logger().info(f"Published QR Data: {qr_data}")
#                 self._last_published = qr_data
#         else:
#             self._miss_count += 1
#             if self._miss_count >= self.MISS_RESET_THRESHOLD:
#                 self._last_published = None

#     def detect_qr_code(self, image):
#         """
#         Detect and decode QR code in the image using pyzbar exclusively.
#         """
#         if pyzbar is None:
#             return None  # already warned once at startup

#         gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
#         gray = cv2.equalizeHist(gray)

#         decoded_objects = pyzbar.decode(gray)
#         for obj in decoded_objects:
#             if obj.type != 'QRCODE':
#                 continue  # ignore other barcode types pyzbar can also read

#             polygon = obj.polygon
#             if len(polygon) >= 2:
#                 p0 = np.array([polygon[0].x, polygon[0].y])
#                 p1 = np.array([polygon[1].x, polygon[1].y])
#                 side = np.linalg.norm(p0 - p1)
#             else:
#                 # Fallback if pyzbar didn't give us a polygon for some reason:
#                 # axis-aligned bounding box width as an approximate side length.
#                 side = obj.rect.width

#             if side >= MIN_QR_SIDE_PX:
#                 return obj.data.decode('utf-8')
#             else:
#                 self.get_logger().info(
#                     f"QR too small ({side:.0f}px < {MIN_QR_SIDE_PX}px), ignoring")

#         return None


# def main(args=None):
#     rclpy.init(args=args)
#     node = QRDetector()
#     try:
#         rclpy.spin(node)
#     except KeyboardInterrupt:
#         pass
#     finally:
#         node.destroy_node()
#         rclpy.shutdown()


# if __name__ == '__main__':
#     main()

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

"""
b3rb_ros_qr_detection V2
=============================================================================
- Grayscale + histogram equalization preprocessing
- pyzbar (ZBar) detection -- more robust than OpenCV's QRCodeDetector against
  motion blur, off-angle signs, and marginal image quality
- Minimum QR pixel-size gate, computed from pyzbar's own polygon corners
  (avoids publishing far-away, unreliable reads)
- Debounce (only publishes when the decoded payload changes)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
import cv2
import numpy as np

try:
    from pyzbar import pyzbar
except ImportError:
    pyzbar = None

# Minimum QR bounding-box side length (in pixels) to trust a detection.
MIN_QR_SIDE_PX = 30


class QRDetector(Node):
    """
    ROS 2 Node that processes raw camera images to scan for QR codes.
    It publishes the detected QR code payload on the `/qr_detection` topic.
    """
    def __init__(self):
        super().__init__('qr_detector')

        self._last_published = None  # for debounce
        self._miss_count = 0
        self.MISS_RESET_THRESHOLD = 1   # consecutive missed frames before forgetting (for 0.5 and above speed = 12)


        # Subscription for camera images.
        self.subscription_camera = self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self.camera_image_callback,
            10)

        # Publisher for QR code detection results.
        self.publisher_qr = self.create_publisher(
            String,
            '/qr_detection',
            10)

        if pyzbar is None:
            self.get_logger().error(
                "pyzbar is not installed -- QR detection will not work. "
                "Run: pip install pyzbar")

        self.get_logger().info("QR Detector Node started. Waiting for images...")

    def camera_image_callback(self, message):
        """Processes incoming camera frames to detect QR codes."""
        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        qr_data = self.detect_qr_code(image)

        if qr_data is not None:
            self._miss_count = 0
            if qr_data != self._last_published:
                msg = String()
                msg.data = qr_data
                self.publisher_qr.publish(msg)
                self.get_logger().info(f"Published QR Data: {qr_data}")
                self._last_published = qr_data
        else:
            self._miss_count += 1
            if self._miss_count >= self.MISS_RESET_THRESHOLD:
                self._last_published = None

    def detect_qr_code(self, image):
        """
        Detect and decode QR code in the image using pyzbar exclusively.
        """
        if pyzbar is None:
            return None  # already warned once at startup

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        decoded_objects = pyzbar.decode(gray)
        for obj in decoded_objects:
            if obj.type != 'QRCODE':
                continue  # ignore other barcode types pyzbar can also read

            polygon = obj.polygon
            if len(polygon) >= 2:
                p0 = np.array([polygon[0].x, polygon[0].y])
                p1 = np.array([polygon[1].x, polygon[1].y])
                side = np.linalg.norm(p0 - p1)
            else:
                # Fallback if pyzbar didn't give us a polygon for some reason:
                # axis-aligned bounding box width as an approximate side length.
                side = obj.rect.width

            if side >= MIN_QR_SIDE_PX:
                return obj.data.decode('utf-8')
            else:
                self.get_logger().info(
                    f"QR too small ({side:.0f}px < {MIN_QR_SIDE_PX}px), ignoring")

        return None


def main(args=None):
    rclpy.init(args=args)
    node = QRDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()