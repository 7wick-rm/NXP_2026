# Copyright 2024-2026 NXP
# Copyright 2016 Open Source Robotics Foundation, Inc.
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
from sensor_msgs.msg import CompressedImage,Image
import numpy as np
import cv2
import math
from cv_bridge import CvBridge
from synapse_msgs.msg import EdgeVectors

QOS_PROFILE_DEFAULT = 10
PI = math.pi

RED_COLOR = (0, 0, 255)
BLUE_COLOR = (255, 0, 0)
GREEN_COLOR = (0, 255, 0)
ORANGE_COLOR = (0, 140, 255)   # BGR -- debug draw color for raw cone contours
MAGENTA_COLOR = (255, 0, 255)  # BGR -- debug draw color for the two selected cone clusters

lower_bound = np.array([0, 0, 0])

# Lower it further if shadow patches still show up as white blobs; 
# raise it if the real line starts developing holes when it passes through a shaded area.
BLACK_V_MAX = 10
upper_bound = np.array([179, 255, BLACK_V_MAX])

# HINT: You can adjust what percentage of the image from the bottom is analyzed.
# Lower portions are closer to the buggy, while upper portions see further ahead.
VECTOR_IMAGE_HEIGHT_PERCENTAGE = 0.33
VECTOR_MAGNITUDE_MINIMUM = 2.0

# Raise it if real (slightly thicker, close-up) line segments
# are getting rejected; lower it if wide shadow patches still leak through.
# MAX_CONTOUR_WIDTH_PX = 500

# ------------------ Orange Cone Detection (parking bay) ------------------
# Runs as a completely separate pass alongside the black lane-line detection
# above -- same underlying algorithm (HSV threshold -> ROI mask -> contour
# vectors), just different color bounds/ROI, published on its own topic. The
# black-line pipeline above is untouched by any of this.
#
# HSV bounds for the parking-bay cones' orange. This is a starting point --
# tune against your actual sim by watching /debug_images/cone_thresh_image
# live: widen the Hue range if real cone pixels are getting missed, narrow
# it (or tighten S/V mins) if background clutter (skin-tone-ish colors,
# orange-tinted shadows, etc.) shows up as false cone detections.
ORANGE_LOWER_BOUND = np.array([5, 120, 120])
ORANGE_UPPER_BOUND = np.array([25, 255, 255])

# Separate ROI from the black-line detection's VECTOR_IMAGE_HEIGHT_PERCENTAGE
# -- cones are upright 3D objects near the ground, not flat markings, so they
# may need a different (often taller) analysis window than the lane lines do.
CONE_ROI_HEIGHT_PERCENTAGE = 0.8

# Minimum contour area (pixels^2) for an orange blob to count as a real cone
# cluster rather than noise/a stray orange-ish pixel patch. This is the
# "minimum size" gate for triggering the parking maneuver -- tune by
# watching /debug_images/cone_vector_image: raise it if noise is still
# triggering false detections, lower it if a real (distant, small-looking)
# cone isn't being picked up.
MIN_CONE_CLUSTER_AREA_PX = 0

class EdgeVectorsPublisher(Node):
    """
    ROS 2 Node that processes raw camera images to detect the lane edges (left/right bounds).
    It publishes the detected boundaries as synapse_msgs/EdgeVectors.
    """
    def __init__(self):
        super().__init__('edge_vectors_publisher')

        # Subscription for camera images.
        self.subscription_camera = self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self.camera_image_callback,
            QOS_PROFILE_DEFAULT)

        # Publisher for edge vectors.
        self.publisher_edge_vectors = self.create_publisher(
            EdgeVectors,
            '/edge_vectors',
            QOS_PROFILE_DEFAULT)

        # Publisher for thresh image (for debugging thresholding/segmentation).
        self.publisher_thresh_image = self.create_publisher(
            Image,
            "/debug_images/thresh_image",
            QOS_PROFILE_DEFAULT)

        # Publisher for vector image (for debugging vector drawing).
        self.publisher_vector_image = self.create_publisher(
            Image,
            "/debug_images/vector_image",
            QOS_PROFILE_DEFAULT)

        # ------------------ Orange Cone Detection ------------------
        # Reuses the EdgeVectors message type (it's just "up to two spatial
        # vectors" -- exactly what two cone clusters are) on its own topic,
        # so line_follower can subscribe to lane lines and cone clusters
        # independently without needing a new .msg definition.
        self.publisher_cone_vectors = self.create_publisher(
            EdgeVectors,
            '/cone_vectors',
            QOS_PROFILE_DEFAULT)

        self.publisher_cone_thresh_image = self.create_publisher(
            Image,
            "/debug_images/cone_thresh_image",
            QOS_PROFILE_DEFAULT)

        self.publisher_cone_vector_image = self.create_publisher(
            Image,
            "/debug_images/cone_vector_image",
            QOS_PROFILE_DEFAULT)

        self.bridge = CvBridge()

        self.image_height = 0
        self.image_width = 0
        self.lower_image_height = 0
        self.upper_image_height = 0

    def publish_debug_image(self, publisher, image):
        try:
        # thresh_image is single-channel (mono8), vector_image is BGR (bgr8)
            encoding = 'mono8' if len(image.shape) == 2 else 'bgr8'
            message = self.bridge.cv2_to_imgmsg(image, encoding=encoding)
            publisher.publish(message)
        except Exception as e:
            self.get_logger().error(f"Failed to publish debug image: {e}")

    def get_vector_angle_in_radians(self, vector):
        """Calculates the slope angle of a vector in radians."""
        if ((vector[0][0] - vector[1][0]) == 0):  # Prevent division by zero
            theta = PI / 2
        else:
            slope = (vector[1][1] - vector[0][1]) / (vector[0][0] - vector[1][0])
            theta = math.atan(slope)
        return theta

    def compute_vectors_from_image(self, image, thresh, raw_color=BLUE_COLOR, min_area=0):
        """
        Analyzes the binary threshold image and extracts left and right lane edge vectors.
        This uses basic contour finding and coordinates calculations.

        raw_color is just the debug-draw color for the unfiltered contours --
        defaults to BLUE_COLOR so the existing black-line call site (and its
        debug image) is completely unchanged; the cone-detection pass below
        passes ORANGE_COLOR instead so the two detection passes are visually
        distinguishable if ever drawn on the same image.

        min_area (pixels^2) drops any contour smaller than this before it's
        even considered -- defaults to 0, a no-op, so the black-line call
        site's behavior is unchanged. The cone-detection pass uses this as
        its tunable "minimum cluster size" (MIN_CONE_CLUSTER_AREA_PX) so a
        stray orange speck can't trigger a false cone detection.

        You can optimize this algorithm or implement alternative methods here.
        """
        # Find contours around black edge stripes detected in the binary threshold image.
        contours = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]

        vectors = []
        for i in range(len(contours)):
            # Size check FIRST -- skip small contours entirely (no vector
            # computed, nothing drawn) before spending any more work on them.
            if cv2.contourArea(contours[i]) < min_area:
                continue

            # Shape check
            _, _, contour_w, _ = cv2.boundingRect(contours[i])
            # if contour_w > MAX_CONTOUR_WIDTH_PX:
            #     continue

            coordinates = contours[i][:, 0, :]

            # Get coordinates representing the boundaries of the contour
            min_y_value = np.min(coordinates[:, 1])
            max_y_value = np.max(coordinates[:, 1])

            min_y_coords = np.array(coordinates[coordinates[:, 1] == min_y_value])
            max_y_coords = np.array(coordinates[coordinates[:, 1] == max_y_value])

            min_y_coord = min_y_coords[0]
            max_y_coord = max_y_coords[0]

            # Calculate contour vector magnitude
            magnitude = np.linalg.norm(min_y_coord - max_y_coord)
            if (magnitude > VECTOR_MAGNITUDE_MINIMUM):
                # Calculate distance from the camera center at the bottom of the frame.
                
                rover_point = [self.image_width / 2, self.image_height]
                middle_point = (min_y_coord + max_y_coord) / 2
                distance = np.linalg.norm(middle_point - rover_point)

                # Correct point coordinates based on vector slope angle
                angle = self.get_vector_angle_in_radians([min_y_coord, max_y_coord])
                if angle > 0:
                    min_y_coord[0] = np.max(min_y_coords[:, 0])
                else:
                    max_y_coord[0] = np.max(max_y_coords[:, 0])

                # Store vectors with distance metadata for sorting
                vectors.append([list(min_y_coord), list(max_y_coord), distance])

            # Draw all detected raw vectors on the debug image
            cv2.line(image, tuple(min_y_coord), tuple(max_y_coord), raw_color, 2)

        return vectors, image

    def process_image_for_edge_vectors(self, image):
        """
        Applies basic preprocessing (Grayscale + Thresholding) and extracts lane vectors.
        
        OPTIMIZATION HINTS:
        - White road with 2 black boundaries: Gray-level thresholding is highly sensitive to lighting.
          You can try converting the image to HSV or LAB color space to isolate the black lane boundaries
          more reliably under different lighting conditions.
        - Inverse Perspective Mapping (IPM) / Perspective Warp: Transforming the image into a 
          "birds-eye view" before processing makes steering math linear and much easier to calculate.
        - Regions of Interest (ROI): Make sure to filter out the sky, horizon, or the buggy's own chassis
          to avoid spurious noise.
        - Sliding Windows / Polynomial Fitting: Instead of simple lines, you could fit a quadratic curve
          (y = Ax^2 + Bx + C) to handle bends, curves, and intersections more smoothly.
        """
        self.image_height, self.image_width, _ = image.shape
        self.lower_image_height = int(self.image_height * VECTOR_IMAGE_HEIGHT_PERCENTAGE)
        self.upper_image_height = int(self.image_height - self.lower_image_height)

        # 1. Convert to Grayscale
        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # 2. Binary Thresholding (aiming to isolate the black stripes of the track)
        # Note: In the simulation, black stripes will result in low intensity values (close to 0).
        thresh = cv2.inRange(hsv_image, lower_bound, upper_bound)

        # 3. Restrict to a region of interest near the buggy, WITHOUT cropping the
        # array.
        roi_mask = np.zeros_like(thresh)
        roi_corners = np.array([[
            (0, self.image_height),
            (self.image_width, self.image_height),
            (self.image_width, self.upper_image_height),
            (0, self.upper_image_height),
        ]], dtype=np.int32)
        cv2.fillPoly(roi_mask, roi_corners, 255)
        thresh_roi = cv2.bitwise_and(thresh, roi_mask)
        debug_img = image.copy()

        # 4. Compute vectors from the binary image contours
        vectors, debug_img = self.compute_vectors_from_image(debug_img, thresh_roi)

        # 5. Sort vectors based on distance from buggy (we prioritize vectors closer to us)
        vectors = sorted(vectors, key=lambda x: x[2])

        # 6. Split vectors based on left/right halves of the image
        half_width = self.image_width / 2
        vectors_left = [v for v in vectors if ((v[0][0] + v[1][0]) / 2) < half_width]
        vectors_right = [v for v in vectors if ((v[0][0] + v[1][0]) / 2) >= half_width]

        final_vectors = []
        # Select the closest vector from each side (left/right)
        for side_vectors in [vectors_left, vectors_right]:
            if len(side_vectors) > 0:
                best_vector = side_vectors[0]
                # Draw the selected key lane vector in green on the debug image
                cv2.line(debug_img, tuple(best_vector[0]), tuple(best_vector[1]), GREEN_COLOR, 2)
                # ROI masking
                final_vectors.append(best_vector[:2])

        # Publish visual debugging images (viewable in tools like Foxglove)
        self.publish_debug_image(self.publisher_thresh_image, thresh_roi)
        self.publish_debug_image(self.publisher_vector_image, debug_img)

        return final_vectors

    def process_image_for_cone_vectors(self, image):
        """
        Orange-cone equivalent of process_image_for_edge_vectors above, run as
        a completely separate pass on the same frame -- see the "Orange Cone
        Detection" constants near the top of the file. Deliberately
        self-contained (recomputes height/width and uses local ROI variables
        instead of self.lower_image_height/self.upper_image_height) so it
        can't interfere with the black-line pass's state either way round.
        """
        height, width, _ = image.shape
        cone_lower_h = int(height * CONE_ROI_HEIGHT_PERCENTAGE)
        cone_upper_h = int(height - cone_lower_h)

        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        thresh = cv2.inRange(hsv_image, ORANGE_LOWER_BOUND, ORANGE_UPPER_BOUND)

        roi_mask = np.zeros_like(thresh)
        roi_corners = np.array([[
            (0, height),
            (width, height),
            (width, cone_upper_h),
            (0, cone_upper_h),
        ]], dtype=np.int32)
        cv2.fillPoly(roi_mask, roi_corners, 255)
        thresh_roi = cv2.bitwise_and(thresh, roi_mask)
        debug_img = image.copy()

        vectors, debug_img = self.compute_vectors_from_image(
            debug_img, thresh_roi, raw_color=ORANGE_COLOR, min_area=MIN_CONE_CLUSTER_AREA_PX)

        vectors = sorted(vectors, key=lambda v: v[2])

        half_width = width / 2
        vectors_left = [v for v in vectors if ((v[0][0] + v[1][0]) / 2) < half_width]
        vectors_right = [v for v in vectors if ((v[0][0] + v[1][0]) / 2) >= half_width]

        final_vectors = []
        # Select the closest cone cluster from each side (left/right) --
        # exactly the "up to two spatial vectors" shape line_follower expects
        # to check for a valid entrance gap.
        for side_vectors in [vectors_left, vectors_right]:
            if len(side_vectors) > 0:
                best_vector = side_vectors[0]
                cv2.line(debug_img, tuple(best_vector[0]), tuple(best_vector[1]), MAGENTA_COLOR, 2)
                final_vectors.append(best_vector[:2])

        self.publish_debug_image(self.publisher_cone_thresh_image, thresh_roi)
        self.publish_debug_image(self.publisher_cone_vector_image, debug_img)

        return final_vectors

    def camera_image_callback(self, message):
        """Processes incoming camera frames and publishes detected EdgeVectors."""
        # Convert compressed image message to OpenCV format
        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        vectors = self.process_image_for_edge_vectors(image)
        cone_vectors = self.process_image_for_cone_vectors(image)

        # Construct and publish the ROS 2 EdgeVectors message
        vectors_message = EdgeVectors()
        vectors_message.image_height = image.shape[0]
        vectors_message.image_width = image.shape[1]
        vectors_message.vector_count = 0

        # Vector 1 (usually representing Left boundary)
        if len(vectors) > 0:
            vectors_message.vector_1[0].x = float(vectors[0][0][0])
            vectors_message.vector_1[0].y = float(vectors[0][0][1])
            vectors_message.vector_1[1].x = float(vectors[0][1][0])
            vectors_message.vector_1[1].y = float(vectors[0][1][1])
            vectors_message.vector_count += 1

        # Vector 2 (usually representing Right boundary)
        if len(vectors) > 1:
            vectors_message.vector_2[0].x = float(vectors[1][0][0])
            vectors_message.vector_2[0].y = float(vectors[1][0][1])
            vectors_message.vector_2[1].x = float(vectors[1][1][0])
            vectors_message.vector_2[1].y = float(vectors[1][1][1])
            vectors_message.vector_count += 1

        self.publisher_edge_vectors.publish(vectors_message)

        # Construct and publish the cone_vectors message -- same EdgeVectors
        # shape, reused for "up to two orange cone clusters" instead of lane
        # boundaries.
        cone_message = EdgeVectors()
        cone_message.image_height = image.shape[0]
        cone_message.image_width = image.shape[1]
        cone_message.vector_count = 0

        if len(cone_vectors) > 0:
            cone_message.vector_1[0].x = float(cone_vectors[0][0][0])
            cone_message.vector_1[0].y = float(cone_vectors[0][0][1])
            cone_message.vector_1[1].x = float(cone_vectors[0][1][0])
            cone_message.vector_1[1].y = float(cone_vectors[0][1][1])
            cone_message.vector_count += 1

        if len(cone_vectors) > 1:
            cone_message.vector_2[0].x = float(cone_vectors[1][0][0])
            cone_message.vector_2[0].y = float(cone_vectors[1][0][1])
            cone_message.vector_2[1].x = float(cone_vectors[1][1][0])
            cone_message.vector_2[1].y = float(cone_vectors[1][1][1])
            cone_message.vector_count += 1

        self.publisher_cone_vectors.publish(cone_message)

def main(args=None):
    rclpy.init(args=args)
    node = EdgeVectorsPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()