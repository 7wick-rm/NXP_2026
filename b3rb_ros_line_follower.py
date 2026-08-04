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
from rclpy.qos import qos_profile_sensor_data
import time
import re
import math
from collections import deque
from sensor_msgs.msg import Joy, LaserScan
from std_msgs.msg import String, Bool
from nav_msgs.msg import Odometry
from synapse_msgs.msg import EdgeVectors, ServerCommunication

QOS_PROFILE_DEFAULT = 10
PI = math.pi

# Control bounds
SPEED_MIN = 0.0
SPEED_MAX = 1.0
TURN_MIN = -1.0
TURN_MAX = 1.0

# ------------------ Mission Constants ------------------
# Sign board letter <-> building ID, straight from the README's "Sign to Building Map" table.
LETTER_TO_BUILDING = {
    'A': 'PATIENT_1', 'B': 'PATIENT_2', 'C': 'PATIENT_3',
    'X': 'HOSPITAL_1', 'Y': 'HOSPITAL_2', 'Z': 'HOSPITAL_3',
}
BUILDING_TO_LETTER = {v: k for k, v in LETTER_TO_BUILDING.items()}

# Regex to pull a known building ID out of a raw QR/server string, in case it
# arrives wrapped like "{LOC: PATIENT_1}" instead of a bare "PATIENT_1".
BUILDING_ID_PATTERN = re.compile(r'(FAKE_HOSPITAL_\d|HOSPITAL_\d|PATIENT_\d)')

# ------------------ Bonus Parking Maneuver (vision-based) ------------------
# Driven by /cone_vectors (see edge_vectors_publisher's parallel orange-
# detection pass, which does its own min-cluster-size filtering via
# MIN_CONE_CLUSTER_AREA_PX -- see that file). As soon as a SINGLE cone
# cluster is seen, the buggy commits to a sharp turn toward whichever side
# of the frame it's on, holds that turn for a fixed duration, then drives
# straight until LIDAR says the cone ahead is close enough to stop.
#
# How long (s) to hold the sharp turn toward the cone's side.
# ------------------ Bonus Parking Maneuver ------------------
# How close the "wall" side must read to count as a solid building, not an
# opening.
PARKING_BUILDING_MIN_DIST = 0.5                                  
# How close each individual cone must read to count as part of the gap
# pattern (not just background clutter).
PARKING_CONE_MAX_DIST = 5.0
# Minimum angular width (radians) of the gap between the two cone clusters --
# filters out a single missing/noisy ray from looking like a real opening.
PARKING_CONE_GAP_MIN_ANGLE = math.radians(5)
# How long (s) to hold a committed turn while swinging into the bay, before
# switching to slot-centering. Same fixed-duration-turn idea as the existing
# obstacle-avoidance state machine below, for consistency.
PARKING_TURN_DURATION_SEC = 5.0                                              # CHANGED FROM-1.05 
# Speed while turning into and centering within the slot -- deliberately
# slow, this is a precision maneuver, not a cruise.
PARKING_CENTER_SPEED = 0.2

# How many pixels to offset target_center_x by, in edge_vectors_callback,
# while a sign-directed turn window is open.
TURN_NUDGE_PIXELS = 130.0

# CHANGED---------------------------------------

# Narrow forward band used ONLY during the parking turn-in, to react to a
# cone getting close mid-turn -- deliberately tighter than FRONT_HALF_ANGLE
# (used for general obstacle avoidance elsewhere) since this just needs to
# catch "about to clip something directly ahead", not general path planning.
PARKING_NUDGE_HALF_ANGLE = math.radians(15)
PARKING_NUDGE_TRIGGER_DIST = 0.45   # start nudging once something's this close, dead ahead
PARKING_NUDGE_STRENGTH = 150        # how hard to push turn away from it (added on top of the base turn)
#------------------------------------------------
PRE_TURN_ADVANCE_SEC = 0.5

# ------------------ Lane-Width Estimation ------------------
# We keep a short rolling history of measurements and
# use whichever value the width has actually SAT AT for the longest --
# a brief blip stays a small minority in the window and gets outvoted.

# How far back (in seconds) to remember width measurements.
LANE_WIDTH_HISTORY_WINDOW_SEC = 4.0
# Smaller = stricter grouping (more sensitive to small genuine changes); larger = more tolerant
# of noise, but slower to notice a real width change (e.g. perspective shift).
LANE_WIDTH_BIN_PX = 8.0

LANE_WIDTH_HISTORY_MAXLEN = 400


# Also doubles as the parking CENTERING stop condition: once min_front drops
# below this, the front cone-pair marking the back of the slot is considered
# "aligned right in front of us" and the buggy stops for good.
DESIRED_WALL_DIST = 0.4
KP_WALL = 1.0
MAX_CORRECTION = 0.6

FRONT_HALF_ANGLE = math.radians(20)
SIDE_HALF_ANGLE = math.radians(70)
OBSTACLE_TRIGGER_DIST = 0.6
CLEAR_DIST = 1.0

AVOIDANCE_ANGULAR_SPEED_MAX = 3.0 #0.9
AVOIDANCE_ANGULAR_SPEED_MIN = 0.35

AVOIDANCE_MAX_DURATION_SEC = 1.5
AVOIDANCE_OVERTIME_ANGULAR_SPEED = 0.2

RECOVERY_RAMP_TICKS = 5

# Floyd-Warshall junction graph: how close (in odom meters) a newly locked
# junction position must be to an already-known one to be treated as the
# SAME junction, rather than minting a new node. Tune based on your typical
# odom drift per lap -- too small and revisits create duplicate nodes; too
# large and two real, distinct junctions could get merged into one.
JUNCTION_MATCH_RADIUS_M = 1.5

AVOIDANCE_CAMERA_BLEND_WEIGHT = 0.2


# ------------------ QR Arrival Detection (side-facing, duration-gated) ------------------
# Angular band (radians from straight ahead) considered "extreme side" --
# distinct from SIDE_HALF_ANGLE above, which is used for general obstacle
# avoidance. This is deliberately close to perpendicular (near 90 degrees),
# since that's where something directly beside the buggy registers.
EXTREME_SIDE_ANGLE_MIN = math.radians(80)
EXTREME_SIDE_ANGLE_MAX = math.radians(100)

# Distance (m) on the extreme side sector below which we consider "there's a
# building right beside us". Tune based on how far your QR boards sit from
# the road centerline.
QR_SIDE_TRIGGER_DIST = 0.8 #0.4
# How long (s) that closeness has to hold CONTINUOUSLY before we trust it and
# actually stop+report -- filters out a single noisy/glancing reading.
QR_SIDE_TRIGGER_DURATION_SEC = 0.6
JUNCTION_MATCH_RADIUS_M = 0.35
# If a newly detected junction's (x, y) is within this radius of an
# already-known junction, treat it as the SAME node instead of creating a
# new one. Tune this against your odom's actual drift/noise -- too small
# and you'll fail to recognize revisits; too large and you'll wrongly
# merge two genuinely different nearby junctions.
 
INTERSECTION_BLIND_CONFIRM_SEC = 0.4


# ------------------ Protocol-Driven Stopping ------------------
# Mission states where the buggy sits completely still because it's waiting
# on a specific message from the server.
STOPPED_MISSION_STATES = {
    'AWAIT_HOSPITAL_ASSIGNMENT',  # just reported a patient -- waiting for the hospital name
    'AWAIT_NEXT_PATIENT',         # just confirmed a hospital -- waiting for the next patient name
    'AWAIT_PARKING_GO',           # just confirmed the 3rd/final hospital -- waiting for its ack before parking
    'PARKED',                     # server confirmed we're parked correctly -- mission over
}

# CONFIGURATION:
# The buggy is driven in manual mode by publishing standard controller Joy messages to /cerebri/in/joy.
# The layout is: msg.axes = [0.0, speed, 0.0, turn]
# - speed: positive for forward, negative for reverse. Range: [-1.0, 1.0]
# - turn: positive for left steer, negative for right steer. Range: [-1.0, 1.0]
# msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1] (Keep buttons set to this pattern for manual override mode)

class LineFollower(Node):
    """
    Core controller Node for the B3RB buggy.
    By default, it publishes a safe drive-straight command on a timer loop.
    Implement logic inside the callbacks to steer, dodge obstacles, detect destinations,
    communicate with the server, and park.
    """
    def __init__(self):
        super().__init__('line_follower')

        # ------------------ Subscriptions ------------------
        
        # 1. Lane Edge Vectors (from edge_vectors_publisher)
        self.subscription_vectors = self.create_subscription(
            EdgeVectors,
            '/edge_vectors',
            self.edge_vectors_callback,
            QOS_PROFILE_DEFAULT)

        # 1b. Orange Cone Vectors (from edge_vectors_publisher's parallel
        # cone-detection pass) -- only acted on once MISSION_COMPLETE, see
        # cone_vectors_callback.
        self.subscription_cone_vectors = self.create_subscription(
            EdgeVectors,
            '/cone_vectors',
            self.cone_vectors_callback,
            QOS_PROFILE_DEFAULT)

        self.subscription_cone_vectors = self.create_subscription(
                    Odometry,
                    '/cerebri/out/odometry',
                    self.odom_callback,
                    QOS_PROFILE_DEFAULT)

        # 2. LIDAR Obstacle Scanner
        self.subscription_lidar = self.create_subscription(
            LaserScan,
            '/scan',
            self.lidar_callback,
            QOS_PROFILE_DEFAULT)

        # 3. Server Communication Feedback Loop
        self.subscription_server = self.create_subscription(
            ServerCommunication,
            '/ServerCommunication',
            self.server_communication_callback,
            QOS_PROFILE_DEFAULT)

        # 4. QR Code Detections (from qr_detector)
        self.subscription_qr = self.create_subscription(
            String,
            '/qr_detection',
            self.qr_detection_callback,
            QOS_PROFILE_DEFAULT)

        # 5. Sign Board Detections (from object_recognizer)
        self.subscription_signs = self.create_subscription(
            String,
            '/sign_board_detection',
            self.sign_board_callback,
            QOS_PROFILE_DEFAULT)
        
        # ------------------ Publishers ------------------
        
        # Publisher to drive/steer the buggy
        self.publisher_joy = self.create_publisher(
            Joy,
            '/cerebri/in/joy',
            QOS_PROFILE_DEFAULT)

        # Publisher to send messages to the Server
        self.publisher_server = self.create_publisher(
            ServerCommunication,
            '/ServerCommunication',
            QOS_PROFILE_DEFAULT)

        # ------------------ State Variables & Timer ------------------
        
        # Default controls: drive straight slowly
        self.target_speed = 1.0
        self.target_turn = 0.0
        self.destination_directions={}
        self.junction_direction=0.0
        self.avoidance_started_at = 0.0
        self.recovery_ticks_left = 0
        self.recovery_start_turn = 0.0 


        # State variables
        self.obstacle_detected = False
        self.avoidance_turn = 0.0

        # Lidar avoidance state machine
        self.lidar_state = 'FORWARD'
        self.turn_direction = 1     # +1 = steer left, -1 = steer right
        self.follow_side = -1       # which side (+1 left / -1 right) to wall-follow

        # ------------------ PID Lane-Centering State ------------------
        self.last_time = None       # WAIT to start the clock until the first vector message arrives
        self.prev_error = 0.0
        self.integral_error = 0.0
        self.assumed_lane_width = 400.0
        self.lane_width_history = deque(maxlen=LANE_WIDTH_HISTORY_MAXLEN)  # (timestamp, width) samples
        self.no_vector_since = None  # timestamp of when vector_count last dropped to 0

        self.camera_turn = 0.0
        self.camera_turn_reliable = False  # False while blind/guessing (vector_count == 0)

        # PID constants
        self.Kp = 0.005
        self.Ki = 0.0
        self.Kd = 0.001

        # ------------------ Mission State Machine ------------------
        self.mission_state = 'SEARCH_PATIENT'

        self.delivered_patients = set()
        
        self.current_patient_letter = 'A'
        self.current_patient_id = 'PATIENT_1'  

        self.current_hospital_letter = None
        self.assigned_hospital_id = None

        # Rolling message-ID counter for OUR side of the protocol (0-255, wraps).
        # The server keeps its own independent counter
        self.own_uid_counter = 0

        # Set the instant a matching QR is decoded, cleared once we've
        # actually arrived and reported it.
        self.pending_building_id = None
        # Timestamp of when the extreme-side closeness condition started
        # continuously holding true; None whenever it isn't currently true.
        # See QR_SIDE_TRIGGER_DIST / QR_SIDE_TRIGGER_DURATION_SEC.
        self.qr_side_trigger_since = None

        # Same idea as pending_building_id/qr_side_trigger_since above,
        # but for buildings seen that are NOT the current mission target.
        # The bot never stops for these -- this just tracks "have we
        # gotten physically close to the incidental building we spotted"
        # so it can be logged to the graph at the right moment instead of
        # at the far-away instant the QR was first read.
        self.pending_graph_only_building_id = None
        self.graph_only_trigger_since = None


        # ------------------ Sign-Directed Turning State ------------------
        self.state_direction = 0.0  # +1.0 = swing left, -1.0 = swing right, 0.0 = go straight

        # Bonus parking task.
        self.parked_message_sent = False
        self.parking_phase = None          # None -> 'TURNING' -> 'ENTERING' -> 'DONE'
        self.parking_turn_direction = 1.0  # +1.0 = turn left, -1.0 = turn right; decided by cone_vectors_callback
        self.parking_phase_started_at = 0.0
        # Cached every lidar_callback tick regardless of what else happens
        # that tick -- _handle_parking (called from publish_drive_commands)
        # reads this for its distance-based stop condition.
        self.latest_min_front = float('inf')
        # Same idea for the other four readings _handle_parking now needs --
        # publish_drive_commands runs on its own 0.1s timer and has no LIDAR
        # data of its own, so it must read whatever lidar_callback last saw.
        self.latest_min_left = float('inf')
        self.latest_min_right = float('inf')
        self.latest_min_narrow_left = float('inf')
        self.latest_min_narrow_right = float('inf')

        # Timer to publish drive commands at 10Hz
        self.control_timer = self.create_timer(0.1, self.publish_drive_commands)

        self.get_logger().info("Line Follower controller initialized")


        #floyd warshall algorithm
        self.node_counter = 0 #count the number of unique jucntion it comes across
        self.nodes = set() #full list of every node in graph
        self.junction_positions = {} # {'I1': (x, y)}
        self.edges = {} #from_node to_node = cost {I{I2 : 3.2}} - what did i directly observe, direct adjacency
        self.dist = {} #cheapest known cost to get from one node to another - the actual shortest path 
        self.next_node = {}#which node to go to next
        self.current_node = None #where the graph think the buggy currently is
        self.graph_dirty = False #has anything new been added or changed since the last time the shortest path was recomputed
        self.last_node_departure_time = None #when did the nuggy leave the current node
        self.locked_junction_xy = None # captured ONCE per blind-window
        self.latest_odom_xy = None#the most recent odom reading
        self.active_path = None#the actual list of node being followed
        self.active_path_index = 0


    def odom_callback(self, message):
        x=message.pose.pose.position.x
        y=message.pose.pose.position.y
        self.get_logger().info(str(x))
        self.get_logger().info(str(y))
        self.latest_odom_xy=(x,y)


    def publish_drive_commands(self): # Timer callback for joystick commands
        msg = Joy() # Initialize Joy message
        msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1] # Set manual override array

        # Highest priority: the parking maneuver, once triggered, drives itself
        # entirely from here (time-based -- see _handle_parking) rather than
        # from any particular sensor callback, since it needs to keep running
        # every control tick regardless of whether a new cone_vectors message
        # has arrived.
        if self.parking_phase is not None:
            self._handle_parking(
                self.latest_min_front, self.latest_min_left, self.latest_min_right,
                self.latest_min_narrow_left, self.latest_min_narrow_right
            )
            clamped_turn = max(min(self.target_turn, TURN_MAX), TURN_MIN)
            msg.axes = [0.0, self.target_speed, 0.0, clamped_turn]
            self.publisher_joy.publish(msg)
            return

        # Next priority: while parked, or while sitting still waiting on the server's next message, stay put
        if self.mission_state in STOPPED_MISSION_STATES:
            msg.axes = [0.0, 0.0, 0.0, 0.0]
            self.publisher_joy.publish(msg)
            return

        clamped_turn = max(min(self.target_turn, TURN_MAX), TURN_MIN)
        msg.axes = [0.0, self.target_speed, 0.0, clamped_turn]

        self.publisher_joy.publish(msg) # Publish to Cerebri



    def rover_move_manual_mode(self, speed, turn):
        """Helper to immediately set control speed and steering angle."""
        self.target_speed = float(max(min(speed, SPEED_MAX), -SPEED_MAX))
        self.target_turn = float(max(min(turn, TURN_MAX), -TURN_MAX))

    # ------------------ Callback Implementations ------------------

    def _open_turn_window(self, direction, target_letter):
        """
        Called the moment a sign board matching our current target is seen.
        Sets state_direction
        """
        if direction == 'UP':
            direction = 'STRAIGHT'

        if direction == 'LEFT':
            self.state_direction = 1.0
        elif direction == 'RIGHT':
            self.state_direction = -1.0
        elif direction == 'STRAIGHT':
            self.state_direction = 0.0
        else:
            return

        if target_letter is not None:
            self.destination_directions[target_letter] = self.state_direction

        self.get_logger().info(f"{self.destination_directions}")


    def _direction_for_letter(self, combined_detections, target_letter):
        """
        Picks the direction for one letter out of object_recognizer's
        comma-joined multi-panel string (e.g. "A_left,B_up,C_left" ->
        "LEFT" for target_letter='A')
        """
        if not combined_detections or not target_letter:
            return None
        for pair in combined_detections.split(','):
            parts = pair.split('_', 1)
            if len(parts) != 2:
                continue
            letter, direction = parts
            if letter.strip().upper() == target_letter.upper():
                return direction.strip().upper()
        return None

    def _update_assumed_lane_width(self, measured_width):
        """
        Updates self.assumed_lane_width from a fresh two-line measurement,
        using recent history instead of trusting the single new sample
        outright
        Method: bucket every measurement from the last
        LANE_WIDTH_HISTORY_WINDOW_SEC seconds into bins LANE_WIDTH_BIN_PX
        pixels wide, find the bin with the most samples (the width the
        buggy has actually been reading for the longest -- a brief
        obstacle-caused blip stays a small minority and loses), then average
        the raw (unbucketed) values inside just that winning bin. The mode
        picks out the stable plateau; averaging within it smooths ordinary
        frame-to-frame jitter without being dragged by the blip.
        """
        now = time.time()
        self.lane_width_history.append((now, measured_width))

        # Drop anything older than the history window.
        cutoff = now - LANE_WIDTH_HISTORY_WINDOW_SEC
        while self.lane_width_history and self.lane_width_history[0][0] < cutoff:
            self.lane_width_history.popleft()

        # Group recent samples into bins and track the raw values in each.
        bins = {}
        for _, width in self.lane_width_history:
            bin_key = round(width / LANE_WIDTH_BIN_PX)
            bins.setdefault(bin_key, []).append(width)

        # Pick the most-populated bin (the longest-held width) and average
        # just its raw values for a precise, de-jittered estimate.
        mode_bin_values = max(bins.values(), key=len)
        self.assumed_lane_width = sum(mode_bin_values) / len(mode_bin_values)

    def edge_vectors_callback(self, message):
        """
        Receives lane boundary vectors and computes steering via a PID
        controller
        """
        self.camera_turn_reliable = message.vector_count > 0

        image_center_x = message.image_width / 2.0
        target_center_x = image_center_x
        if message.vector_count == 2:
            center_left = (message.vector_1[0].x + message.vector_1[1].x) / 2.0
            center_right = (message.vector_2[0].x + message.vector_2[1].x) / 2.0

            target_center_x = (center_left + center_right) / 2.0

            self._update_assumed_lane_width(abs(center_right - center_left))
            if self.no_vector_since is not None : # lines visible again -- next loss gets a fresh advance phase
                self._confirm_intersection_passage()
            self.no_vector_since =None

        elif message.vector_count == 1:
            # 1. Figure out which point is top and which is bottom
            if message.vector_1[0].y > message.vector_1[1].y:
                bottom_x = message.vector_1[0].x
                top_x = message.vector_1[1].x
            else:
                bottom_x = message.vector_1[1].x
                top_x = message.vector_1[0].x

            # Use the middle of the line for "lookahead" centering
            center_x = (bottom_x + top_x) / 2.0

            # 2. Check the lean of the line to perfectly identify it
            if top_x > bottom_x:
                # The line leans right, so it MUST be the LEFT boundary
                target_center_x = center_x + (self.assumed_lane_width / 2.0)
            else:
                # The line leans left, so it MUST be the RIGHT boundary
                target_center_x = center_x - (self.assumed_lane_width / 2.0)

            if self.no_vector_since is not None:
                self._confirm_intersection_passage()
            self.no_vector_since=None # at least one line visible -- not blind

        else:
            # ------------------ Sign-directed turn window ------------------
            current_time = time.time()
            # if self.no_vector_since is None:
            #     self.no_vector_since = current_time  # just went blind -- start the advance clock
            #     if self.latest_odom_xy is not None :
            #         self.locked_junction_xy = self.latest_odom_xy
            #         self.get_logger().info(f"Graph junction locked {self.locked_junction_xy}")
            # time_blind = current_time - self.no_vector_since

            if self.no_vector_since is None:
                self.no_vector_since = current_time
            if self.locked_junction_xy is None and self.latest_odom_xy is not None:
                self.locked_junction_xy = self.latest_odom_xy
                self.get_logger().info(f"Graph: locked junction coords {self.locked_junction_xy}")
            time_blind = current_time - self.no_vector_since

            target_letter = self._current_target_letter()
            junction_direction = self.destination_directions.get(target_letter)

            if junction_direction is not None and time_blind >= PRE_TURN_ADVANCE_SEC:
                self.junction_direction = junction_direction
                target_center_x = image_center_x - (junction_direction * TURN_NUDGE_PIXELS) # Yank the target point sideways in your prioritized turn direction to force a hard swing

        error = image_center_x - target_center_x

        # 2. Calculate Time Delta (dt)
        current_time = self.get_clock().now()

        # Prevent huge time delta on the very first frame
        if self.last_time is None:
            dt = 0.1  # Assume 0.1 seconds passed for the first frame
        else:
            dt_duration = current_time - self.last_time
            dt = dt_duration.nanoseconds / 1e9  # Convert nanoseconds to seconds

        if dt <= 0.0:
            dt = 0.01  # Prevent division by zero on the very first frame

        p_term = self.Kp * error

        self.integral_error += (error * dt)

        max_integral = 5000.0
        self.integral_error = max(min(self.integral_error, max_integral), -max_integral)

        i_term = self.Ki * self.integral_error

        derivative = (error - self.prev_error) / dt
        d_term = self.Kd * derivative

        raw_steering = p_term + i_term + d_term

        # --- UPDATE STATES AND APPLY ---
        # Save current state for the next frame
        self.prev_error = error
        self.last_time = current_time

        # Apply limits bounds [-1.0, 1.0] and store the PID's own opinion.
        self.camera_turn = float(max(min(raw_steering, TURN_MAX), TURN_MIN))

        if self.parking_phase is None and self.lidar_state == 'FORWARD':
            self.target_turn = self.camera_turn


    def lidar_callback(self, message):
        min_front = float('inf')
        min_left = float('inf')
        min_right = float('inf')
        min_extreme_left = float('inf')
        min_extreme_right = float('inf')
        min_narrow_left=float('inf')
        min_narrow_right=float('inf')
        angle = message.angle_min

        for r in message.ranges:
            if message.range_min < r < message.range_max:
                if -FRONT_HALF_ANGLE <= angle <= FRONT_HALF_ANGLE:
                    min_front = min(min_front, r)
                elif FRONT_HALF_ANGLE < angle <= SIDE_HALF_ANGLE:
                    min_left = min(min_left, r)
                elif -SIDE_HALF_ANGLE <= angle < -FRONT_HALF_ANGLE:
                    min_right = min(min_right, r)

                if EXTREME_SIDE_ANGLE_MIN <= angle <= EXTREME_SIDE_ANGLE_MAX:
                    min_extreme_left = min(min_extreme_left, r)
                elif -EXTREME_SIDE_ANGLE_MAX <= angle <= -EXTREME_SIDE_ANGLE_MIN:
                    min_extreme_right = min(min_extreme_right, r)

                # CHANGED---------------------------
                if 0.0 <= angle <= PARKING_NUDGE_HALF_ANGLE:
                    min_narrow_right = min(min_narrow_right, r)  # dead ahead, slightly right
                elif -PARKING_NUDGE_HALF_ANGLE <= angle < 0.0:
                    min_narrow_left = min(min_narrow_left, r)    # dead ahead, slightly left
                #---------------------------------------
            angle += message.angle_increment

        # Cached unconditionally, before any of the branches below might
        # return early -- _handle_parking's ENTERING stop condition needs a
        # live reading even while everything else here is bypassed during
        # the parking maneuver. All five are cached together so
        # publish_drive_commands' timer-driven call to _handle_parking always
        # has a full, consistent set of readings to pass in.
        self.latest_min_front = min_front
        self.latest_min_left = min_left
        self.latest_min_right = min_right
        self.latest_min_narrow_left = min_narrow_left
        self.latest_min_narrow_right = min_narrow_right

        # ------------------ Bonus Parking Maneuver ------------------
        if self.mission_state == 'MISSION_COMPLETE':
            if self.parking_phase is None:
                # Entrance signature: one extreme side reads as a solid wall
                # (the hospital), the OTHER reads as two cones with a real
                # gap between them (the bay opening) -- see _detect_cone_gap.
                # Turn direction is decided by whichever side has the gap.
                left_is_wall = min_extreme_left > PARKING_BUILDING_MIN_DIST
                right_is_wall = min_extreme_right > PARKING_BUILDING_MIN_DIST

                self.get_logger().info(
                    f"front={min_front:.2f}, "
                    f"left={min_left:.2f}, "
                    f"right={min_right:.2f}, "
                    f"ext_left={min_extreme_left:.2f}, "
                    f"ext_right={min_extreme_right:.2f}"
                )
                self.get_logger().info(
                    f"left_wall={left_is_wall}, "
                    f"right_wall={right_is_wall}"
                )
                
                left_has_gap = self._detect_cone_gap(message, EXTREME_SIDE_ANGLE_MIN, EXTREME_SIDE_ANGLE_MAX)
                right_has_gap = self._detect_cone_gap(message, -EXTREME_SIDE_ANGLE_MAX, -EXTREME_SIDE_ANGLE_MIN)

                self.get_logger().info(
                    f"left_gap={left_has_gap}, right_gap={right_has_gap}"
                )

                entrance_side = None
                if right_is_wall and left_has_gap:
                    entrance_side = 'left'
                    self.get_logger().info("Parking entrance side is left.")        # CHANGED
                    self.parking_turn_direction = 1

                elif left_is_wall and right_has_gap:
                    entrance_side = 'right'
                    self.parking_turn_direction = -1
                    self.get_logger().info("Parking entrance side is right.")        # CHANGED

                if entrance_side is not None:
                    self.parking_phase = 'TURNING'
                    self.parking_phase_started_at = time.time()

                    self.get_logger().info(
                        f"Parking bay entrance detected -- cone gap on the {entrance_side}, "
                        f"wall on the opposite side. Turning {entrance_side} into the bay.")

                    self.get_logger(). info(
                        f"\n---------Timer Started \n"
                    )

            if self.parking_phase is not None:
                self._handle_parking(min_front, min_left, min_right, min_narrow_left, min_narrow_right)             # CHANGED                
                return  # the parking maneuver owns the buggy completely from here

            
        # ------------------ QR-Read, Not-Yet-Arrived Buildings ------------------
        if self.pending_building_id is not None:
            side_close = min(min_extreme_left, min_extreme_right) < QR_SIDE_TRIGGER_DIST
            if side_close:
                if self.qr_side_trigger_since is None:
                    self.qr_side_trigger_since = time.time()
                elif time.time() - self.qr_side_trigger_since >= QR_SIDE_TRIGGER_DURATION_SEC:
                    self._report_pending_building()
                    self.qr_side_trigger_since = None
                    return
            else:
                self.qr_side_trigger_since = None  # lost the reading -- must hold steady again from scratch

        # ------------------ QR-Read, Incidental (Non-Target) Buildings ------------------
        # Same proximity+dwell logic as above, but for buildings that are
        # NOT the current mission target. The bot does NOT stop for these
        # (no return, no _report_pending_building, no server message) --
        # it just gets close enough to count as "reached the zone," and
        # only THEN gets logged to the graph, matching real drive-past
        # timing instead of the far-away moment the QR was first read.
        if self.pending_graph_only_building_id is not None:
            side_close_graph = min(min_extreme_left, min_extreme_right) < QR_SIDE_TRIGGER_DIST
            if side_close_graph:
                if self.graph_only_trigger_since is None:
                    self.graph_only_trigger_since = time.time()
                elif time.time() - self.graph_only_trigger_since >= QR_SIDE_TRIGGER_DURATION_SEC:
                    self._confirm_building_arrival(self.pending_graph_only_building_id)
                    self.pending_graph_only_building_id = None
                    self.graph_only_trigger_since = None
            else:
                self.graph_only_trigger_since = None

        # ------------------ Obstacle Avoidance ------------------
        if self.pending_building_id is None:
            if min_front < OBSTACLE_TRIGGER_DIST:
                if self.lidar_state != 'AVOIDING':
                    self.turn_direction = 1 if min_left > min_right else -1
                    self.follow_side = -self.turn_direction
                    self.avoidance_started_at = time.time()
                    self.get_logger().info(
                        f"Obstacle at {min_front:.2f}m, steering "
                        f"{'left' if self.turn_direction > 0 else 'right'}")

                self.lidar_state = 'AVOIDING'
                self.obstacle_detected = True

                elapsed = time.time() - self.avoidance_started_at
                if elapsed > AVOIDANCE_MAX_DURATION_SEC:

                    turn_mag = AVOIDANCE_OVERTIME_ANGULAR_SPEED
                else:
                    turn_mag = self._avoidance_turn_magnitude(min_front)

                camera_bias = self.camera_turn if self.camera_turn_reliable else 0.0
                blended_turn = (self.turn_direction * turn_mag) + (AVOIDANCE_CAMERA_BLEND_WEIGHT * camera_bias)
                self.target_turn = max(min(blended_turn, TURN_MAX), TURN_MIN)
                self.target_speed = SPEED_MAX * 0.5
                return


            if self.lidar_state == 'AVOIDING':
                if min_front > CLEAR_DIST:
                    self.lidar_state = 'RECOVERING'
                    self.recovery_ticks_left = RECOVERY_RAMP_TICKS
                    self.recovery_start_turn = self.turn_direction * self._avoidance_turn_magnitude(min_front)
                    self.get_logger().info("Front clear -- ramping turn back to camera control.")
                else:
                    elapsed = time.time() - self.avoidance_started_at
                    turn_mag = (AVOIDANCE_OVERTIME_ANGULAR_SPEED
                                if elapsed > AVOIDANCE_MAX_DURATION_SEC
                                else self._avoidance_turn_magnitude(min_front))
                    camera_bias = self.camera_turn if self.camera_turn_reliable else 0.0
                    blended_turn = (self.turn_direction * turn_mag) + (AVOIDANCE_CAMERA_BLEND_WEIGHT * camera_bias)
                    self.target_turn = max(min(blended_turn, TURN_MAX), TURN_MIN)
                    self.target_speed = SPEED_MAX * 0.5


            elif self.lidar_state == 'RECOVERING':
                frac = self.recovery_ticks_left / RECOVERY_RAMP_TICKS
                camera_bias = self.camera_turn if self.camera_turn_reliable else 0.0
                blended_turn = (self.recovery_start_turn * frac) + (camera_bias * (1.0 - frac))
                self.target_turn = max(min(blended_turn, TURN_MAX), TURN_MIN)
                self.target_speed = SPEED_MAX * 0.5
                self.recovery_ticks_left -= 1

                if self.recovery_ticks_left <= 0:
                    self.lidar_state = 'FORWARD'
                    self.obstacle_detected = False
                    self.avoidance_turn = 0.0
                    self.target_speed = SPEED_MAX
                    self.get_logger().info("Recovery ramp complete -- handing control back to camera (FORWARD).")

    def _avoidance_turn_magnitude(self, min_front):
        """
        Scales the avoidance turn between AVOIDANCE_ANGULAR_SPEED_MIN and
        AVOIDANCE_ANGULAR_SPEED_MAX based on how close the obstacle still is.
        min_front near OBSTACLE_TRIGGER_DIST (just triggered, most urgent) ->
        near MAX. min_front near CLEAR_DIST (about to exit) -> near MIN.
        This is what stops the buggy from holding a near-max turn for the
        entire time it's skirting a wide obstacle.
        """
        span = CLEAR_DIST - OBSTACLE_TRIGGER_DIST
        if span <= 0:
            return AVOIDANCE_ANGULAR_SPEED_MAX
        frac = (CLEAR_DIST - min_front) / span
        frac = max(0.0, min(1.0, frac))
        return AVOIDANCE_ANGULAR_SPEED_MIN + frac * (AVOIDANCE_ANGULAR_SPEED_MAX - AVOIDANCE_ANGULAR_SPEED_MIN)

    def cone_vectors_callback(self, message):
        """
        Receives detected orange cone clusters from edge_vectors_publisher's
        parallel cone-detection pass (see that file's Orange Cone Detection
        section, including its own MIN_CONE_CLUSTER_AREA_PX size filter).
        This is the sole trigger for the parking maneuver.

        Only acts once we've actually reached the point of needing to park
        (MISSION_COMPLETE) and aren't already mid-maneuver. Triggers off a
        SINGLE cone cluster -- no separation/gap requirement -- as soon as
        one is visible.
        """
        if self.mission_state != 'MISSION_COMPLETE' or self.parking_phase is not None:
            return
        if message.vector_count < 1:
            return

        # Whichever cluster was reported (vector_1 is always the one filled
        # first regardless of which side of frame it's on -- see
        # edge_vectors_publisher's process_image_for_cone_vectors).
        cx = (message.vector_1[0].x + message.vector_1[1].x) / 2.0
        image_center_x = message.image_width / 2.0
        self.parking_turn_direction = 1.0 if cx < image_center_x else -1.0

        self.parking_phase = 'TURNING'
        self.parking_phase_started_at = time.time()
        self.get_logger().info(
            f"Orange cone cluster detected (x={cx:.0f}px, frame center={image_center_x:.0f}px) -- "
            f"sharp turn {'left' if self.parking_turn_direction > 0 else 'right'} toward it.")

    def _handle_parking(self, min_front, min_left, min_right, min_narrow_left, min_narrow_right):
        """
        Bonus parking maneuver -- called from publish_drive_commands every
        control tick while self.parking_phase is not None (see
        cone_vectors_callback for the trigger).

        TURNING: hold a firm, fixed-duration turn toward the cone's side.
        ENTERING: drive straight until LIDAR says the cone ahead is close
          (self.latest_min_front, kept fresh by lidar_callback every tick
          regardless of what else it's doing -- see that method).
        DONE: stop for good and report PARKED (once).
        """
        if self.parking_phase == 'TURNING':
            self.target_speed = 0.2
            if time.time() - self.parking_phase_started_at > 0.7:
                base_turn = self.parking_turn_direction * 320.0                 # was 1 | 390
                nudge = 0.0
                closest_narrow = min(min_narrow_left, min_narrow_right)

                if closest_narrow < PARKING_NUDGE_TRIGGER_DIST:
                    # Something's close dead-ahead -- push steering AWAY from whichever
                    # side it's on, on top of the base turn-in direction.

                    self.get_logger().info(f"=====Something close dead ahead=====")


                    nudge_direction = 1 if min_narrow_right < min_narrow_left else -1
                    # Scale harder the closer it gets, same shape as your existing
                    # _avoidance_turn_magnitude scaling -- not just an on/off nudge.
                    urgency = 1.0 - (closest_narrow / PARKING_NUDGE_TRIGGER_DIST)        # instead of 100 it was 1
                    nudge = nudge_direction * PARKING_NUDGE_STRENGTH * urgency

                self.target_turn = base_turn + nudge    #             self.target_turn = max(min(base_turn + nudge, TURN_MAX), TURN_MIN)
                # Slow down too when something's close, not just steer -- gives the
                # correction more time to actually take effect before contact.
                if closest_narrow < PARKING_NUDGE_TRIGGER_DIST: 
                    self.target_speed = 0.15 
                #else 0.23         # 0.6 

                self.get_logger().info(f"==Target turn {self.target_turn},  ==Target_speed = {self.target_speed}  ==Nudge = {nudge}")

            if time.time() - self.parking_phase_started_at > PARKING_TURN_DURATION_SEC:
                self.parking_phase = 'CENTERING'
                self.get_logger().info("Turn into bay complete -- centering in the nearest slot.")


            # self.target_speed = 0.63                                 #0.63
            # self.target_turn = self.parking_turn_direction *730     #720

            # if time.time() - self.parking_phase_started_at > PARKING_TURN_DURATION_SEC:
            #     self.get_logger().info(f"\n----------current time {self.parking_phase_started_at}")           # CHANGED 
            #     self.parking_phase = 'CENTERING'
            #     self.get_logger().info("Turn into bay complete -- centering in the nearest slot.")

        elif self.parking_phase == 'CENTERING':
            correction = KP_WALL * (min_right - min_left)
            correction = max(-MAX_CORRECTION, min(MAX_CORRECTION, correction))
            self.target_turn = correction
            self.target_speed = PARKING_CENTER_SPEED
            # self.target_turn = 0.0

            if min_front < DESIRED_WALL_DIST:
                self.parking_phase = 'DONE'
                self.rover_move_manual_mode(0.0, 0.0)
                self.get_logger().info(f"Pulled in and centered (front={min_front:.2f}m) -- stopping.")

        elif self.parking_phase == 'DONE':
            # self.rover_move_manual_mode(0.0, 0.0)
            if not self.parked_message_sent:
                self.send_server_message("PARKED")
                self.parked_message_sent = True
                self.get_logger().info("Sent PARKED to server.")
    # ------------------ Server Communication Helpers ------------------

    def _next_uid(self):
        """Advances our own rolling message-ID counter (wraps at 256, matching uint8)."""
        uid = self.own_uid_counter
        self.own_uid_counter = (self.own_uid_counter + 1) % 256
        return uid

    def extract_building_id(self, raw_text):
        """
        Pulls a known building ID (PATIENT_n / HOSPITAL_n / FAKE_HOSPITAL_n) out of
        a raw string. Handles both a bare "PATIENT_1" and a wrapped "{LOC: PATIENT_1}" style payload.
        Returns None if nothing recognizable is found.
        """
        if not raw_text:
            return None
        match = BUILDING_ID_PATTERN.search(raw_text)
        return match.group(1) if match else None

    def send_server_message(self, text_msg, ack=0, uid=None):
        """
        Sends a message to the Server.
        - For NEW outgoing data (QR results, PARKED, etc.), leave uid=None: we'll
          stamp it with our own rolling counter and ack=0.
        - For an ACK reply to something the server just sent us, pass ack=1 and
          uid=<the uid we received>, so the server can match it to the right packet.
        """
        server_msg = ServerCommunication()
        server_msg.src = 1                                  # Buggy
        server_msg.dest = 2                                 # Server
        server_msg.uid = uid if uid is not None else self._next_uid()
        server_msg.ack = ack
        server_msg.msg = text_msg
        self.publisher_server.publish(server_msg)
        self.get_logger().info(
            f"Sent to Server: uid={server_msg.uid} ack={server_msg.ack} msg='{text_msg}'")

    # ------------------ Callback Implementations ------------------

    def server_communication_callback(self, message):
        """
        Receives coordination commands from the server.

        Every packet is either:
        - an ACK from the server (message.ack == 1) confirming something WE sent
          earlier -- no reply needed, just note it. The one exception is
          AWAIT_PARKING_GO: after the 3rd/final hospital, the server has no
          further patient to assign, so its ack IS the signal to go park.
        - a fresh data packet from the server (message.ack == 0) -- we MUST send
          back an ack=1 packet with the SAME uid immediately, or after 5 retries
          the server gives up and ends the run as "Connection Lost". This is
          also the actual "next destination" message the guide describes --
          the buggy stays stopped (see STOPPED_MISSION_STATES) until this
          arrives, then resumes driving toward whatever it names.
        """
        if message.dest != 1:
            return  # If not addressed to the Buggy, then just ignore

        if message.ack == 1:
            # This just confirms the server received something we sent.
            self.get_logger().info(f"Server ACKed our uid={message.uid}")
            if self.mission_state == 'AWAIT_PARKING_GO':
                # Final hospital confirmed and acked -- no more patients left
                # for the server to assign, so this ack is what releases us.
                self.mission_state = 'MISSION_COMPLETE'
                self.get_logger().info("Final delivery acknowledged -- heading for bonus parking.")
            return

        # Fresh data from the server: ack it right away, then act on the payload.
        self.send_server_message("", ack=1, uid=message.uid)
        self.get_logger().info(f"Received Server Message: '{message.msg}' (mission_state={self.mission_state})")

        if self.mission_state == 'AWAIT_HOSPITAL_ASSIGNMENT':
            hospital_id = self.extract_building_id(message.msg)
            if hospital_id and hospital_id.startswith('HOSPITAL_'):
                self.assigned_hospital_id = hospital_id
                self.current_hospital_letter = BUILDING_TO_LETTER.get(hospital_id)
                self.mission_state = 'SEARCH_HOSPITAL'
                self.last_node_departure_time = time.time()   # discard time spent waiting on the server
                self.active_path = self._query_shortest_path(hospital_id)
                self.get_logger().info(
                    f"Assigned hospital: {hospital_id} -- resuming, following sign '{self.current_hospital_letter}'")
                self.get_logger().info(f"Graph: path to {hospital_id}: {self.active_path}")
            else:
                self.get_logger().warn(
                    f"Got a destination message while waiting for a hospital assignment, but couldn't "
                    f"parse a HOSPITAL_id out of it: raw msg='{message.msg}' -> extracted={hospital_id!r}. "
                    f"Staying in AWAIT_HOSPITAL_ASSIGNMENT.")

        elif self.mission_state == 'AWAIT_NEXT_PATIENT':
            patient_id = self.extract_building_id(message.msg)
            if patient_id and patient_id.startswith('PATIENT_'):
                self.current_patient_id = patient_id
                self.current_patient_letter = BUILDING_TO_LETTER.get(patient_id)
                self.mission_state = 'SEARCH_PATIENT'
                self.last_node_departure_time = time.time()   # discard time spent waiting on the server
                self.active_path = self._query_shortest_path(patient_id)
                self.get_logger().info(
                    f"Assigned next patient: {patient_id} -- resuming, following sign '{self.current_patient_letter}'")
                self.get_logger().info(f"Graph: path to {patient_id}: {self.active_path}")
            else:
                self.get_logger().warn(
                    f"Got a destination message while waiting for the next patient, but couldn't parse a "
                    f"PATIENT_id out of it: raw msg='{message.msg}' -> extracted={patient_id!r}. "
                    f"Staying in AWAIT_NEXT_PATIENT.")

        elif self.mission_state == 'MISSION_COMPLETE':
            # Server's reply to our "PARKED" message is either "OK" or "INVALID"
            if message.msg == "OK":
                self.mission_state = 'PARKED'
                self.get_logger().info("Server confirmed parking. Mission fully complete!")
            elif message.msg == "INVALID":
                self.parked_message_sent = False  # allow another PARKED attempt
                self.get_logger().warn("Server rejected parking position -- retrying.")

        else:
            self.get_logger().warn(
                f"Received a destination message but mission_state='{self.mission_state}' wasn't "
                f"expecting one -- acked it but ignored the payload '{message.msg}'.")

    def _current_target_letter(self):
        """Which lettered sign (A/B/C or X/Y/Z) we care about right now, or None."""
        if self.mission_state == 'SEARCH_PATIENT':
            return self.current_patient_letter
        elif self.mission_state == 'SEARCH_HOSPITAL':
            return self.current_hospital_letter
        return None

    def _handle_building_detection(self, building_id):
        """
        Called the instant a QR is decoded
        """
        # Graph logging moved to _report_pending_building -- that's the
        # actual physical stop, confirmed by lidar side-proximity dwell.
        # This function fires the moment a QR is first SEEN, which can be
        # from far away, so logging the node here would corrupt edge-cost
        # timing (elapsed time would include drive time still remaining
        # after "arrival").
        if self.pending_building_id is not None:
            return

        if self.mission_state == 'SEARCH_PATIENT':
            if building_id == self.current_patient_id and building_id not in self.delivered_patients:
                self.get_logger().info(
                    f"Read QR for patient {building_id} -- continuing toward the building before reporting.")
                self.pending_building_id = building_id
                self.qr_side_trigger_since = None
            else:
                # Not our current target -- the bot will NOT stop here,
                # but log it only once we've actually REACHED the zone
                # (same proximity+dwell trigger as a real stop), not at
                # this far-away first sighting. See lidar_callback.
                self.pending_graph_only_building_id = building_id
                self.graph_only_trigger_since = None

        elif self.mission_state == 'SEARCH_HOSPITAL':
            if building_id == self.assigned_hospital_id:
                self.get_logger().info(
                    f"Read QR for hospital {building_id} -- continuing toward the building before reporting.")
                self.pending_building_id = building_id
                self.qr_side_trigger_since = None
            elif building_id.startswith('FAKE_HOSPITAL'):
                self.get_logger().warn(f"Ignoring fake hospital {building_id} -- not reporting it.")
                # Deliberately NOT logged to the graph -- a decoy, never a
                # real routing target, so it shouldn't become a node.
            else:
                self.get_logger().warn(
                    f"Saw {building_id}, but target is {self.assigned_hospital_id} -- continuing.")
                # Not our current target -- log only once we've actually
                # reached the zone, same as the incidental-patient case.
                self.pending_graph_only_building_id = building_id
                self.graph_only_trigger_since = None

    def _report_pending_building(self):
        """
        Actually stops and reports to the server, now that lidar_callback has
        confirmed we're beside the building (extreme left/right sector close
        for QR_SIDE_TRIGGER_DURATION_SEC
        """
        building_id = self.pending_building_id
        self.pending_building_id = None
        self._confirm_building_arrival(building_id)   # log the node NOW -- real physical stop, correct timing
        self._floyd_warshall_recompute()               # free recompute -- about to wait on the server anyway

        if self.mission_state == 'SEARCH_PATIENT':
            self.get_logger().info(f"Arrived at the building -- reporting patient {building_id} to server.")
            self.send_server_message(building_id)
            self.mission_state = 'AWAIT_HOSPITAL_ASSIGNMENT'

        elif self.mission_state == 'SEARCH_HOSPITAL':
            self.get_logger().info(f"Arrived at the building -- confirming hospital {building_id} to server.")
            self.send_server_message(building_id)
            self.delivered_patients.add(self.current_patient_id)
            self.current_patient_id = None
            self.assigned_hospital_id = None
            self.current_hospital_letter = None

            if len(self.delivered_patients) >= 1:
                self.mission_state = 'AWAIT_PARKING_GO'
                self.get_logger().info("All 3 patients delivered! Waiting for final acknowledgement before parking.")
            else:
                self.mission_state = 'AWAIT_NEXT_PATIENT'

    def qr_detection_callback(self, message):
        """
        Parses the raw QR string and hands it to the shared handler above.
        """
        raw = message.data
        self.get_logger().info(f"Heard QR code: {raw}")
        building_id = self.extract_building_id(raw)
        if building_id is None:
            return
        self._handle_building_detection(building_id)

    def sign_board_callback(self, message):
        """
        We cache the raw frame regardless, then immediately check whether it contains our
        current target letter -- if so, open the turn window right away via
        _open_turn_window().
        """

        target_letter = self._current_target_letter()
        if target_letter is None:
            return  # not currently navigating toward any specific building

        direction = self._direction_for_letter(message.data, target_letter)
        if direction is None:
            return  # this frame didn't include a panel for our target letter

        self._open_turn_window(direction, target_letter)











    # all functions for floyd warshall algorithm
    def _distance (self,p1,p2):
        """calculate distance between points"""
        return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)**0.5

    def _get_or_create_node (self,node_id):
        """
        Generic registration: adds node_id to every table if not already
        known, returns it unchanged either way. Used identically for both
        junction IDs (e.g. 'I3') and building IDs (e.g. 'PATIENT_1') -- once
        registered, the rest of the graph treats them the same.
        """
        if node_id in self.nodes:
            return node_id
        self.nodes.add(node_id)
        self.dist.setdefault(node_id,{})[node_id]=0.0 #distance of node with itself
        self.next_node.setdefault(node_id,{})[node_id]=node_id
        for other in self.nodes:
            if other==node_id:
                continue
            self.dist[node_id].setdefault(other, float('inf')) #distance of node with all the other nodes not explore
            self.dist.setdefault(other, {}).setdefault(node_id, float('inf'))#revrse
            self.next_node[node_id].setdefault(other, None)
            self.next_node.setdefault(other, {}).setdefault(node_id, None)#reverse
        self.get_logger().info(f"Graph: registered new node '{node_id}'")
        return node_id



    def _get_or_create_junction_node(self, xy):  #Identifies which junction robot is at
        """
        Looks through every already-known junction's stored position; if any
        is within JUNCTION_MATCH_RADIUS_M of xy, reuses that node -- this is
        what lets a junction be recognized on a revisit REGARDLESS of which
        direction you approach it from, since position doesn't care about
        facing direction the way a signboard did. 
        If no existing junction is close enough, mints a new 'I#' node and
        remembers its position for future matching.
        """
        for node_id, stored_xy in self.junction_positions.items():
            if self._distance(xy, stored_xy) <= JUNCTION_MATCH_RADIUS_M:
                return node_id

        self.node_counter += 1
        node_id = f"I{self.node_counter}" #update - add I5, I6 automatically
        self.junction_positions[node_id] = xy
        return self._get_or_create_node(node_id)#create, add entries in dist and next_point table



    def _record_edge(self, from_node, to_node, cost): #recording cost
        """Logs a direct, physically-traveled connection, bidirectionally (roads
        are drivable both ways). Newest measurement overwrites any previous
        one for the same edge -- simplest reasonable choice given competition
        time pressure."""

        if from_node is None or to_node is None or from_node == to_node:
            return

        self.edges.setdefault(from_node, {})[to_node] = cost
        self.edges.setdefault(to_node, {})[from_node] = cost #reverse - bidirectionality

        if cost < self.dist.get(from_node, {}).get(to_node, float('inf')):
            self.dist[from_node][to_node] = cost
            self.next_node[from_node][to_node] = to_node
        if cost < self.dist.get(to_node, {}).get(from_node, float('inf')): #reverse-bidirectionality
            self.dist[to_node][from_node] = cost
            self.next_node[to_node][from_node] = from_node

        self.graph_dirty = True #new paths have been added, run floyd-warshall again, then graph_direty=False
        self.get_logger().info(f"Graph: edge {from_node} <-> {to_node} = {cost:.2f}s")



    def _confirm_node_transition(self, new_node): #measures whether the robot moved and how measures the travel time
        """
        Shared logic for both junction crossings and building arrivals: given
        the node just arrived at, log an edge from wherever we were, update
        position tracking.
        """
        now = time.time()

        if self.current_node is None:
            self.current_node = new_node
            self.last_node_departure_time = now
            self.get_logger().info(f"Graph: seeded starting node {self.current_node}")
            return

        if new_node == self.current_node: #flickering condition, maybe camera flickers
            self.last_node_departure_time = now #refresh the clock
            return

        if self.last_node_departure_time: #after reaching new destination
            elapsed = now - self.last_node_departure_time
        else:
            elapsed = 0.0
        self._record_edge(self.current_node, new_node, elapsed)
        self.current_node = new_node
        self.last_node_departure_time = now



    # def _confirm_intersection_passage(self): #intersection event
    #     """Call once per debounced blind-window crossing (HOOK 2). Identifies
    #     the junction by current odometry position instead of a signboard --
    #     works regardless of approach direction."""

    #     if self.latest_odom_xy is None:
    #         self.get_logger().warn("Graph: intersection detected but no odom yet -- skipping log.")
    #         return
    #     node_id = self._get_or_create_junction_node(self.latest_odom_xy)
    #     self._confirm_node_transition(node_id)


    def _confirm_intersection_passage(self):
        if self.locked_junction_xy is None:
            self.get_logger().warn("Graph: intersection detected but no locked coords -- skipping log.")
            return
        node_id = self._get_or_create_junction_node(self.locked_junction_xy)
        self._confirm_node_transition(node_id)
        self.locked_junction_xy = None  # consumed -- next blind window locks a fresh one


    # def parse_qr_location(qr_text):
    #     qr_text = qr_text.strip()
    #     if not (qr_text.startswith("{") and qr_text.endswith("}")):
    #         return None

    #     content = qr_text[1:-1].strip()
    #     if ":" not in content:
    #         return None

    #     key, value = content.split(":", 1)
    #     if key.strip().upper() != "LOC":
    #         return None

    #     return value.strip()


    def _confirm_building_arrival(self, building_id):
        """Call the moment ANY QR is decoded not just your current
        mission target -- so buildings passed incidentally still become
        usable graph nodes/shortcuts later. building_id is used directly as
        the node ID since QR payloads are exact, unambiguous, and readable
        from either side."""
        node_id = self._get_or_create_node(building_id)
        self._confirm_node_transition(node_id)



    def _floyd_warshall_recompute(self):
        """ Full all-pairs shortest-path recompute. Only runs if graph_dirty.
        Trigger at your two forced-wait mission states -- free computation
        since the buggy is already stationary there. """

        if not self.graph_dirty:
            return

        node_list = list(self.nodes)
        dist = {i: {j: float('inf') for j in node_list} for i in node_list}
        next_node = {i: {j: None for j in node_list} for i in node_list}
        for i in node_list:
            dist[i][i] = 0.0
            next_node[i][i] = i
        for i, neighbors in self.edges.items():
            for j, cost in neighbors.items():
                if cost < dist[i][j]:
                    dist[i][j] = cost
                    next_node[i][j] = j

        for k in node_list:
            for i in node_list:
                if dist[i][k] == float('inf'):
                    continue
                for j in node_list:
                    through_k = dist[i][k] + dist[k][j]
                    if through_k < dist[i][j]:
                        dist[i][j] = through_k
                        next_node[i][j] = next_node[i][k]

        self.dist = dist
        self.next_node = next_node
        self.graph_dirty = False
        self.get_logger().info(f"Graph: Floyd-Warshall recompute done ({len(node_list)} nodes).")




    def _query_shortest_path(self, target_building_id):
        """
        Returns [current_node, ..., target_building_id] if known, else None
        (caller falls back to reactive sign-following).
        """
        if target_building_id not in self.nodes or self.current_node is None:
            return None
        if self.dist.get(self.current_node, {}).get(target_building_id, float('inf')) == float('inf'):
            return None
    
        path = [self.current_node]
        node = self.current_node
        while node != target_building_id:
            node = self.next_node[node][target_building_id]
            if node is None:
                return None
            path.append(node)
        return path

 











def main(args=None):
    rclpy.init(args=args)
    node = LineFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()





# # # Copyright 2024-2026 NXP
# # # Copyright 2016 Open Source Robotics Foundation, Inc.
# # #
# # # Licensed under the Apache License, Version 2.0 (the "License");
# # # you may not use this file except in compliance with the License.
# # # You may obtain a copy of the License at
# # #
# # #     http://www.apache.org/licenses/LICENSE-2.0
# # #
# # # Unless required by applicable law or agreed to in writing, software
# # # distributed under the License is distributed on an "AS IS" BASIS,
# # # WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# # # See the License for the specific language governing permissions and
# # # limitations under the License.

# # import rclpy
# # from rclpy.node import Node
# # from rclpy.qos import qos_profile_sensor_data
# # import time
# # import re
# # import math
# # from collections import deque
# # from sensor_msgs.msg import Joy, LaserScan
# # from std_msgs.msg import String, Bool
# # from nav_msgs.msg import Odometry
# # from synapse_msgs.msg import EdgeVectors, ServerCommunication

# # QOS_PROFILE_DEFAULT = 10
# # PI = math.pi

# # # Control bounds
# # SPEED_MIN = 0.0
# # SPEED_MAX = 1.0
# # TURN_MIN = -1.0
# # TURN_MAX = 1.0

# # # ------------------ Mission Constants ------------------
# # # Sign board letter <-> building ID, straight from the README's "Sign to Building Map" table.
# # LETTER_TO_BUILDING = {
# #     'A': 'PATIENT_1', 'B': 'PATIENT_2', 'C': 'PATIENT_3',
# #     'X': 'HOSPITAL_1', 'Y': 'HOSPITAL_2', 'Z': 'HOSPITAL_3',
# # }
# # BUILDING_TO_LETTER = {v: k for k, v in LETTER_TO_BUILDING.items()}

# # # Regex to pull a known building ID out of a raw QR/server string, in case it
# # # arrives wrapped like "{LOC: PATIENT_1}" instead of a bare "PATIENT_1".
# # BUILDING_ID_PATTERN = re.compile(r'(FAKE_HOSPITAL_\d|HOSPITAL_\d|PATIENT_\d)')

# # # ------------------ Bonus Parking Maneuver (vision-based) ------------------
# # # Replaces the earlier LIDAR cone-gap-detection design entirely. Now driven
# # # by /cone_vectors (see edge_vectors_publisher's parallel orange-detection
# # # pass) -- once two cone clusters are seen with enough separation between
# # # them, the buggy commits to a smooth turn into that gap, drives forward a
# # # fixed distance, and stops.
# # #
# # # Minimum pixel distance between the two detected cone clusters' centroids to
# # # trust this as a real entrance gap (not one cone's contour split in two, or
# # # stray orange noise). Tune by watching /debug_images/cone_vector_image --
# # # check the on-screen pixel gap between the two magenta cluster lines right
# # # when you want the maneuver to trigger.
# # MIN_CONE_SEPARATION_PX = 60.0
# # # How long (s) to hold the turn into the bay. Same fixed-duration-turn idea
# # # as the obstacle-avoidance state machine below, just aimed at the gap
# # # instead of around an obstacle. ~1 second at PARKING_TURN_MAGNITUDE should
# # # be in the neighborhood of a 90 degree turn -- tune both together.
# # PARKING_TURN_DURATION_SEC = 1.05
# # # Steering magnitude while turning in -- deliberately firm/decisive, this is
# # # a committed maneuver, not a gentle correction.
# # PARKING_TURN_MAGNITUDE = 0.7
# # # Speed while turning into and driving through the bay entrance --
# # # deliberately slow, this is a precision maneuver, not a cruise.
# # PARKING_CENTER_SPEED = 0.2
# # # How long (s) to keep driving straight after completing the turn, before
# # # stopping for good and reporting PARKED.
# # PARKING_FORWARD_DURATION_SEC = 1.0

# # # How many pixels to offset target_center_x by, in edge_vectors_callback,
# # # while a sign-directed turn window is open.
# # TURN_NUDGE_PIXELS = 130.0

# # PRE_TURN_ADVANCE_SEC = 0.0

# # # ------------------ Lane-Width Estimation ------------------
# # # We keep a short rolling history of measurements and
# # # use whichever value the width has actually SAT AT for the longest --
# # # a brief blip stays a small minority in the window and gets outvoted.

# # # How far back (in seconds) to remember width measurements.
# # LANE_WIDTH_HISTORY_WINDOW_SEC = 4.0
# # # Smaller = stricter grouping (more sensitive to small genuine changes); larger = more tolerant
# # # of noise, but slower to notice a real width change (e.g. perspective shift).
# # LANE_WIDTH_BIN_PX = 8.0

# # LANE_WIDTH_HISTORY_MAXLEN = 400


# # FRONT_HALF_ANGLE = math.radians(20)
# # SIDE_HALF_ANGLE = math.radians(70)
# # OBSTACLE_TRIGGER_DIST = 0.6
# # CLEAR_DIST = 1.0

# # AVOIDANCE_ANGULAR_SPEED_MAX = 0.9
# # AVOIDANCE_ANGULAR_SPEED_MIN = 0.35

# # AVOIDANCE_MAX_DURATION_SEC = 1.5
# # AVOIDANCE_OVERTIME_ANGULAR_SPEED = 0.2

# # RECOVERY_RAMP_TICKS = 5

# # # How much of the camera's own lane-centering signal to blend into the LIDAR
# # # avoidance turn. Previously, avoidance ran fully open-loop -- pure LIDAR
# # # gap-direction, completely blind to where the actual track edges were --
# # # which risks driving off a narrow path while dodging something in the
# # # middle of it. 0.0 = pure LIDAR avoidance (old behavior); higher pulls
# # # harder back toward track center while still avoiding.
# # AVOIDANCE_CAMERA_BLEND_WEIGHT = 0.2

# # # ------------------ QR Arrival Detection (side-facing, duration-gated) ------------------
# # # Angular band (radians from straight ahead) considered "extreme side" --
# # # distinct from SIDE_HALF_ANGLE above, which is used for general obstacle
# # # avoidance. This is deliberately close to perpendicular (near 90 degrees),
# # # since that's where something directly beside the buggy registers.
# # EXTREME_SIDE_ANGLE_MIN = math.radians(80)
# # EXTREME_SIDE_ANGLE_MAX = math.radians(100)

# # # Distance (m) on the extreme side sector below which we consider "there's a
# # # building right beside us". Tune based on how far your QR boards sit from
# # # the road centerline.
# # QR_SIDE_TRIGGER_DIST = 2.5
# # # How long (s) that closeness has to hold CONTINUOUSLY before we trust it and
# # # actually stop+report -- filters out a single noisy/glancing reading.
# # QR_SIDE_TRIGGER_DURATION_SEC = 2.4



# # # ------------------ Protocol-Driven Stopping ------------------
# # # Mission states where the buggy sits completely still because it's waiting
# # # on a specific message from the server.
# # STOPPED_MISSION_STATES = {
# #     'AWAIT_HOSPITAL_ASSIGNMENT',  # just reported a patient -- waiting for the hospital name
# #     'AWAIT_NEXT_PATIENT',         # just confirmed a hospital -- waiting for the next patient name
# #     'AWAIT_PARKING_GO',           # just confirmed the 3rd/final hospital -- waiting for its ack before parking
# #     'PARKED',                     # server confirmed we're parked correctly -- mission over
# # }

# # # CONFIGURATION:
# # # The buggy is driven in manual mode by publishing standard controller Joy messages to /cerebri/in/joy.
# # # The layout is: msg.axes = [0.0, speed, 0.0, turn]
# # # - speed: positive for forward, negative for reverse. Range: [-1.0, 1.0]
# # # - turn: positive for left steer, negative for right steer. Range: [-1.0, 1.0]
# # # msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1] (Keep buttons set to this pattern for manual override mode)

# # class LineFollower(Node):
# #     """
# #     Core controller Node for the B3RB buggy.
# #     By default, it publishes a safe drive-straight command on a timer loop.
# #     Implement logic inside the callbacks to steer, dodge obstacles, detect destinations,
# #     communicate with the server, and park.
# #     """
# #     def __init__(self):
# #         super().__init__('line_follower')

# #         # ------------------ Subscriptions ------------------
        
# #         # 1. Lane Edge Vectors (from edge_vectors_publisher)
# #         self.subscription_vectors = self.create_subscription(
# #             EdgeVectors,
# #             '/edge_vectors',
# #             self.edge_vectors_callback,
# #             QOS_PROFILE_DEFAULT)



# #         self.subscription_vectors = self.create_subscription(
# #                     Odometry,
# #                      '/cerebri/out/odometry',
# #                     self.odom_callback,
# #                     QOS_PROFILE_DEFAULT)

# #         # 1b. Orange Cone Vectors (from edge_vectors_publisher's parallel
# #         # cone-detection pass) -- only acted on once MISSION_COMPLETE, see
# #         # cone_vectors_callback.
# #         self.subscription_cone_vectors = self.create_subscription(
# #             EdgeVectors,
# #             '/cone_vectors',
# #             self.cone_vectors_callback,
# #             QOS_PROFILE_DEFAULT)

# #         # 2. LIDAR Obstacle Scanner
# #         self.subscription_lidar = self.create_subscription(
# #             LaserScan,
# #             '/scan',
# #             self.lidar_callback,
# #             QOS_PROFILE_DEFAULT)

# #         # 3. Server Communication Feedback Loop
# #         self.subscription_server = self.create_subscription(
# #             ServerCommunication,
# #             '/ServerCommunication',
# #             self.server_communication_callback,
# #             QOS_PROFILE_DEFAULT)

# #         # 4. QR Code Detections (from qr_detector)
# #         self.subscription_qr = self.create_subscription(
# #             String,
# #             '/qr_detection',
# #             self.qr_detection_callback,
# #             QOS_PROFILE_DEFAULT)

# #         # 5. Sign Board Detections (from object_recognizer)
# #         self.subscription_signs = self.create_subscription(
# #             String,
# #             '/sign_board_detection',
# #             self.sign_board_callback,
# #             QOS_PROFILE_DEFAULT)
        
# #         # ------------------ Publishers ------------------
        
# #         # Publisher to drive/steer the buggy
# #         self.publisher_joy = self.create_publisher(
# #             Joy,
# #             '/cerebri/in/joy',
# #             QOS_PROFILE_DEFAULT)

# #         # Publisher to send messages to the Server
# #         self.publisher_server = self.create_publisher(
# #             ServerCommunication,
# #             '/ServerCommunication',
# #             QOS_PROFILE_DEFAULT)

# #         # ------------------ State Variables & Timer ------------------
        
# #         # Default controls: drive straight slowly
# #         self.target_speed = 1.0
# #         self.target_turn = 0.0
# #         self.destination_directions={}
# #         self.junction_direction=0.0
# #         self.avoidance_started_at = 0.0
# #         self.recovery_ticks_left = 0
# #         self.recovery_start_turn = 0.0 


# #         # State variables
# #         self.obstacle_detected = False
# #         self.avoidance_turn = 0.0

# #         # Lidar avoidance state machine
# #         self.lidar_state = 'FORWARD'
# #         self.turn_direction = 1     # +1 = steer left, -1 = steer right
# #         self.follow_side = -1       # which side (+1 left / -1 right) to wall-follow

# #         # ------------------ PID Lane-Centering State ------------------
# #         self.last_time = None       # WAIT to start the clock until the first vector message arrives
# #         self.prev_error = 0.0
# #         self.integral_error = 0.0
# #         self.assumed_lane_width = 400.0
# #         self.lane_width_history = deque(maxlen=LANE_WIDTH_HISTORY_MAXLEN)  # (timestamp, width) samples
# #         self.no_vector_since = None  # timestamp of when vector_count last dropped to 0

# #         self.camera_turn = 0.0
# #         self.camera_turn_reliable = False  # False while blind/guessing (vector_count == 0)



   
# #         # PID constants
# #         self.Kp = 0.005
# #         self.Ki = 0.0
# #         self.Kd = 0.001

# #         # ------------------ Mission State Machine ------------------
# #         self.mission_state = 'SEARCH_PATIENT'

# #         self.delivered_patients = set()
        
# #         self.current_patient_letter = 'A'
# #         self.current_patient_id = 'PATIENT_1'  

# #         self.current_hospital_letter = None
# #         self.assigned_hospital_id = None

# #         # Rolling message-ID counter for OUR side of the protocol (0-255, wraps).
# #         # The server keeps its own independent counter
# #         self.own_uid_counter = 0

# #         # Set the instant a matching QR is decoded, cleared once we've
# #         # actually arrived and reported it.
# #         self.pending_building_id = None
# #         # Timestamp of when the extreme-side closeness condition started
# #         # continuously holding true; None whenever it isn't currently true.
# #         # See QR_SIDE_TRIGGER_DIST / QR_SIDE_TRIGGER_DURATION_SEC.
# #         self.qr_side_trigger_since = None

# #         # ------------------ Sign-Directed Turning State ------------------
# #         self.state_direction = 0.0  # +1.0 = swing left, -1.0 = swing right, 0.0 = go straight

# #         # Bonus parking task.
# #         self.parked_message_sent = False
# #         self.parking_phase = None          # None -> 'TURNING' -> 'ENTERING' -> 'DONE'
# #         self.parking_turn_direction = 1.0  # +1.0 = turn left, -1.0 = turn right; decided by cone_vectors_callback
# #         self.parking_phase_started_at = 0.0

# #         # Timer to publish drive commands at 10Hz
# #         self.control_timer = self.create_timer(0.1, self.publish_drive_commands)



# #         #for floyd warshall algorithm
# #         self.node_counter = 0 #counter for unique junction names
# #         self.nodes = set() 
# #         self.junction_positions = {}        # {'I1': (x, y)}
# #         self.edges = {}
# #         self.dist = {}
# #         self.next_node = {}
# #         self.current_node = None
# #         self.graph_dirty = False
# #         self.last_node_departure_time = None
# #         self.locked_junction_xy = None      # captured ONCE per blind-window, see hook below
# #         self.latest_odom_xy = None
# #         self.active_path = None
# #         self.active_path_index = 0

# #         self.get_logger().info("Line Follower controller initialized")

# #     def odom_callback(self, message):
# #         x = message.pose.pose.position.x
# #         y = message.pose.pose.position.y
# #         # do whatever you need with position here
# #         self.get_logger().info(str(x))
# #         self.get_logger().info(str(y))

# #     def publish_drive_commands(self): # Timer callback for joystick commands
# #         msg = Joy() # Initialize Joy message
# #         msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1] # Set manual override array

# #         # Highest priority: the parking maneuver, once triggered, drives itself
# #         # entirely from here (time-based -- see _handle_parking) rather than
# #         # from any particular sensor callback, since it needs to keep running
# #         # every control tick regardless of whether a new cone_vectors message
# #         # has arrived.
# #         if self.parking_phase is not None:
# #             self._handle_parking()
# #             clamped_turn = max(min(self.target_turn, TURN_MAX), TURN_MIN)
# #             msg.axes = [0.0, self.target_speed, 0.0, clamped_turn]
# #             self.publisher_joy.publish(msg)
# #             return

# #         # Next priority: while parked, or while sitting still waiting on the server's next message, stay put
# #         if self.mission_state in STOPPED_MISSION_STATES:
# #             msg.axes = [0.0, 0.0, 0.0, 0.0]
# #             self.publisher_joy.publish(msg)
# #             return

# #         clamped_turn = max(min(self.target_turn, TURN_MAX), TURN_MIN)
# #         msg.axes = [0.0, self.target_speed, 0.0, clamped_turn]

# #         self.publisher_joy.publish(msg) # Publish to Cerebri

# #     def rover_move_manual_mode(self, speed, turn):
# #         """Helper to immediately set control speed and steering angle."""
# #         self.target_speed = float(max(min(speed, SPEED_MAX), -SPEED_MAX))
# #         self.target_turn = float(max(min(turn, TURN_MAX), -TURN_MAX))

# #     # ------------------ Callback Implementations ------------------

# #     def _open_turn_window(self, direction, target_letter):
# #         """
# #         Called the moment a sign board matching our current target is seen.
# #         Sets state_direction
# #         """
# #         if direction == 'UP':
# #             direction = 'STRAIGHT'

# #         if direction == 'LEFT':
# #             self.state_direction = 1.0
# #         elif direction == 'RIGHT':
# #             self.state_direction = -1.0
# #         elif direction == 'STRAIGHT':
# #             self.state_direction = 0.0
# #         else:
# #             return

# #         if target_letter is not None:
# #             self.destination_directions[target_letter] = self.state_direction

# #         self.get_logger().info(f"{self.destination_directions}")


# #     def _direction_for_letter(self, combined_detections, target_letter):
# #         """
# #         Picks the direction for one letter out of object_recognizer's
# #         comma-joined multi-panel string (e.g. "A_left,B_up,C_left" ->
# #         "LEFT" for target_letter='A')
# #         """
# #         if not combined_detections or not target_letter:
# #             return None
# #         for pair in combined_detections.split(','):
# #             parts = pair.split('_', 1)
# #             if len(parts) != 2:
# #                 continue
# #             letter, direction = parts
# #             if letter.strip().upper() == target_letter.upper():
# #                 return direction.strip().upper()
# #         return None

# #     def _update_assumed_lane_width(self, measured_width):
# #         """
# #         Updates self.assumed_lane_width from a fresh two-line measurement,
# #         using recent history instead of trusting the single new sample
# #         outright
# #         Method: bucket every measurement from the last
# #         LANE_WIDTH_HISTORY_WINDOW_SEC seconds into bins LANE_WIDTH_BIN_PX
# #         pixels wide, find the bin with the most samples (the width the
# #         buggy has actually been reading for the longest -- a brief
# #         obstacle-caused blip stays a small minority and loses), then average
# #         the raw (unbucketed) values inside just that winning bin. The mode
# #         picks out the stable plateau; averaging within it smooths ordinary
# #         frame-to-frame jitter without being dragged by the blip.
# #         """
# #         now = time.time()
# #         self.lane_width_history.append((now, measured_width))

# #         # Drop anything older than the history window.
# #         cutoff = now - LANE_WIDTH_HISTORY_WINDOW_SEC
# #         while self.lane_width_history and self.lane_width_history[0][0] < cutoff:
# #             self.lane_width_history.popleft()

# #         # Group recent samples into bins and track the raw values in each.
# #         bins = {}
# #         for _, width in self.lane_width_history:
# #             bin_key = round(width / LANE_WIDTH_BIN_PX)
# #             bins.setdefault(bin_key, []).append(width)

# #         # Pick the most-populated bin (the longest-held width) and average
# #         # just its raw values for a precise, de-jittered estimate.
# #         mode_bin_values = max(bins.values(), key=len)
# #         self.assumed_lane_width = sum(mode_bin_values) / len(mode_bin_values)

# #     def edge_vectors_callback(self, message):
# #         """
# #         Receives lane boundary vectors and computes steering via a PID
# #         controller
# #         """
# #         self.camera_turn_reliable = message.vector_count > 0

# #         image_center_x = message.image_width / 2.0
# #         target_center_x = image_center_x
# #         if message.vector_count == 2:
# #             center_left = (message.vector_1[0].x + message.vector_1[1].x) / 2.0
# #             center_right = (message.vector_2[0].x + message.vector_2[1].x) / 2.0

# #             target_center_x = (center_left + center_right) / 2.0

# #             self._update_assumed_lane_width(abs(center_right - center_left))
# #             self.no_vector_since = None  # lines visible again -- next loss gets a fresh advance phase

# #         elif message.vector_count == 1:
# #             # 1. Figure out which point is top and which is bottom
# #             if message.vector_1[0].y > message.vector_1[1].y:
# #                 bottom_x = message.vector_1[0].x
# #                 top_x = message.vector_1[1].x
# #             else:
# #                 bottom_x = message.vector_1[1].x
# #                 top_x = message.vector_1[0].x

# #             # Use the middle of the line for "lookahead" centering
# #             center_x = (bottom_x + top_x) / 2.0

# #             # 2. Check the lean of the line to perfectly identify it
# #             if top_x > bottom_x:
# #                 # The line leans right, so it MUST be the LEFT boundary
# #                 target_center_x = center_x + (self.assumed_lane_width / 2.0)
# #             else:
# #                 # The line leans left, so it MUST be the RIGHT boundary
# #                 target_center_x = center_x - (self.assumed_lane_width / 2.0)

# #             self.no_vector_since = None  # at least one line visible -- not blind

# #         else:
# #             # ------------------ Sign-directed turn window ------------------
# #             current_time = time.time()
# #             if self.no_vector_since is None:
# #                 self.no_vector_since = current_time  # just went blind -- start the advance clock
# #             time_blind = current_time - self.no_vector_since

# #             target_letter = self._current_target_letter()
# #             junction_direction = self.destination_directions.get(target_letter)

# #             if junction_direction is not None and time_blind >= PRE_TURN_ADVANCE_SEC:
# #                 self.junction_direction = junction_direction
# #                 target_center_x = image_center_x - (junction_direction * TURN_NUDGE_PIXELS) # Yank the target point sideways in your prioritized turn direction to force a hard swing

# #         error = image_center_x - target_center_x

# #         # 2. Calculate Time Delta (dt)
# #         current_time = self.get_clock().now()

# #         # Prevent huge time delta on the very first frame
# #         if self.last_time is None:
# #             dt = 0.1  # Assume 0.1 seconds passed for the first frame
# #         else:
# #             dt_duration = current_time - self.last_time
# #             dt = dt_duration.nanoseconds / 1e9  # Convert nanoseconds to seconds

# #         if dt <= 0.0:
# #             dt = 0.01  # Prevent division by zero on the very first frame

# #         p_term = self.Kp * error

# #         self.integral_error += (error * dt)

# #         max_integral = 5000.0
# #         self.integral_error = max(min(self.integral_error, max_integral), -max_integral)

# #         i_term = self.Ki * self.integral_error

# #         derivative = (error - self.prev_error) / dt
# #         d_term = self.Kd * derivative

# #         raw_steering = p_term + i_term + d_term

# #         # --- UPDATE STATES AND APPLY ---
# #         # Save current state for the next frame
# #         self.prev_error = error
# #         self.last_time = current_time

# #         # Apply limits bounds [-1.0, 1.0] and store the PID's own opinion.
# #         self.camera_turn = float(max(min(raw_steering, TURN_MAX), TURN_MIN))

# #         if self.lidar_state == 'FORWARD':
# #             self.target_turn = self.camera_turn


# #     def lidar_callback(self, message):
# #         min_front = float('inf')
# #         min_left = float('inf')
# #         min_right = float('inf')
# #         min_extreme_left = float('inf')
# #         min_extreme_right = float('inf')
# #         angle = message.angle_min

# #         for r in message.ranges:
# #             if message.range_min < r < message.range_max:
# #                 if -FRONT_HALF_ANGLE <= angle <= FRONT_HALF_ANGLE:
# #                     min_front = min(min_front, r)
# #                 elif FRONT_HALF_ANGLE < angle <= SIDE_HALF_ANGLE:
# #                     min_left = min(min_left, r)
# #                 elif -SIDE_HALF_ANGLE <= angle < -FRONT_HALF_ANGLE:
# #                     min_right = min(min_right, r)

# #                 if EXTREME_SIDE_ANGLE_MIN <= angle <= EXTREME_SIDE_ANGLE_MAX:
# #                     min_extreme_left = min(min_extreme_left, r)
# #                 elif -EXTREME_SIDE_ANGLE_MAX <= angle <= -EXTREME_SIDE_ANGLE_MIN:
# #                     min_extreme_right = min(min_extreme_right, r)
# #             angle += message.angle_increment

# #         # ------------------ Bonus Parking Maneuver ------------------
# #         # Triggering is now vision-based (see cone_vectors_callback) --
# #         # lidar_callback's only job here is to get out of the way once the
# #         # maneuver is underway, so its obstacle-avoidance logic below can't
# #         # mistake the entrance cones for something to dodge and fight the
# #         # turn _handle_parking() is executing (driven from
# #         # publish_drive_commands, not from here).
# #         if self.parking_phase is not None:
# #             return

# #         # ------------------ QR-Read, Not-Yet-Arrived Buildings ------------------
# #         if self.pending_building_id is not None:
# #             side_close = min(min_extreme_left, min_extreme_right) < QR_SIDE_TRIGGER_DIST
# #             if side_close:
# #                 if self.qr_side_trigger_since is None:
# #                     self.qr_side_trigger_since = time.time()
# #                 elif time.time() - self.qr_side_trigger_since >= QR_SIDE_TRIGGER_DURATION_SEC:
# #                     self._report_pending_building()
# #                     self.qr_side_trigger_since = None
# #                     return
# #             else:
# #                 self.qr_side_trigger_since = None  # lost the reading -- must hold steady again from scratch

# #         # ------------------ Obstacle Avoidance (front/side sectors) ------------------
# #         # Uses FRONT_HALF_ANGLE/SIDE_HALF_ANGLE (the (20,70) sectors) and runs
# #         # throughout the path -- EXCEPT while we're actively approaching a
# #         # building whose QR we've already read (pending_building_id set). In
# #         # that window, only the extreme (80,100) side sectors above are
# #         # "active" (via the QR-Read check just above), since the building
# #         # itself would otherwise trip this front-sector logic and the buggy
# #         # would try to swerve away from its own destination. This block does
# #         # nothing while pending_building_id is set; it picks back up exactly
# #         # where it left off (lidar_state is untouched, not reset) the moment
# #         # pending_building_id clears -- i.e. once the buggy reports and the
# #         # server sends it on its way again.
# #         if self.pending_building_id is None:
# #             if min_front < OBSTACLE_TRIGGER_DIST:
# #                 if self.lidar_state != 'AVOIDING':
# #                     self.turn_direction = 1 if min_left > min_right else -1
# #                     self.follow_side = -self.turn_direction
# #                     self.avoidance_started_at = time.time()
# #                     self.get_logger().info(
# #                         f"Obstacle at {min_front:.2f}m, steering "
# #                         f"{'left' if self.turn_direction > 0 else 'right'}")

# #                 self.lidar_state = 'AVOIDING'
# #                 self.obstacle_detected = True

# #                 elapsed = time.time() - self.avoidance_started_at
# #                 if elapsed > AVOIDANCE_MAX_DURATION_SEC:

# #                     turn_mag = AVOIDANCE_OVERTIME_ANGULAR_SPEED
# #                 else:
# #                     turn_mag = self._avoidance_turn_magnitude(min_front)

# #                 camera_bias = self.camera_turn if self.camera_turn_reliable else 0.0
# #                 blended_turn = (self.turn_direction * turn_mag) + (AVOIDANCE_CAMERA_BLEND_WEIGHT * camera_bias)
# #                 self.target_turn = max(min(blended_turn, TURN_MAX), TURN_MIN)
# #                 self.target_speed = SPEED_MAX * 0.5
# #                 return


# #             if self.lidar_state == 'AVOIDING':
# #                 if min_front > CLEAR_DIST:
# #                     self.lidar_state = 'RECOVERING'
# #                     self.recovery_ticks_left = RECOVERY_RAMP_TICKS
# #                     self.recovery_start_turn = self.turn_direction * self._avoidance_turn_magnitude(min_front)
# #                     self.get_logger().info("Front clear -- ramping turn back to camera control.")
# #                 else:
# #                     elapsed = time.time() - self.avoidance_started_at
# #                     turn_mag = (AVOIDANCE_OVERTIME_ANGULAR_SPEED
# #                                 if elapsed > AVOIDANCE_MAX_DURATION_SEC
# #                                 else self._avoidance_turn_magnitude(min_front))
# #                     camera_bias = self.camera_turn if self.camera_turn_reliable else 0.0
# #                     blended_turn = (self.turn_direction * turn_mag) + (AVOIDANCE_CAMERA_BLEND_WEIGHT * camera_bias)
# #                     self.target_turn = max(min(blended_turn, TURN_MAX), TURN_MIN)
# #                     self.target_speed = SPEED_MAX * 0.5


# #             elif self.lidar_state == 'RECOVERING':
# #                 frac = self.recovery_ticks_left / RECOVERY_RAMP_TICKS
# #                 camera_bias = self.camera_turn if self.camera_turn_reliable else 0.0
# #                 # Cross-fade from the avoidance turn toward full camera control,
# #                 # rather than decaying toward zero and then snapping to the
# #                 # camera the instant FORWARD resumes -- zero turn isn't
# #                 # necessarily "safe" if the lane is curving right as we exit.
# #                 blended_turn = (self.recovery_start_turn * frac) + (camera_bias * (1.0 - frac))
# #                 self.target_turn = max(min(blended_turn, TURN_MAX), TURN_MIN)
# #                 self.target_speed = SPEED_MAX * 0.5
# #                 self.recovery_ticks_left -= 1

# #                 if self.recovery_ticks_left <= 0:
# #                     self.lidar_state = 'FORWARD'
# #                     self.obstacle_detected = False
# #                     self.avoidance_turn = 0.0
# #                     self.target_speed = SPEED_MAX
# #                     self.get_logger().info("Recovery ramp complete -- handing control back to camera (FORWARD).")

# #     def _avoidance_turn_magnitude(self, min_front):
# #         """
# #         Scales the avoidance turn between AVOIDANCE_ANGULAR_SPEED_MIN and
# #         AVOIDANCE_ANGULAR_SPEED_MAX based on how close the obstacle still is.
# #         min_front near OBSTACLE_TRIGGER_DIST (just triggered, most urgent) ->
# #         near MAX. min_front near CLEAR_DIST (about to exit) -> near MIN.
# #         This is what stops the buggy from holding a near-max turn for the
# #         entire time it's skirting a wide obstacle.
# #         """
# #         span = CLEAR_DIST - OBSTACLE_TRIGGER_DIST
# #         if span <= 0:
# #             return AVOIDANCE_ANGULAR_SPEED_MAX
# #         frac = (CLEAR_DIST - min_front) / span
# #         frac = max(0.0, min(1.0, frac))
# #         return AVOIDANCE_ANGULAR_SPEED_MIN + frac * (AVOIDANCE_ANGULAR_SPEED_MAX - AVOIDANCE_ANGULAR_SPEED_MIN)

# #     def cone_vectors_callback(self, message):
# #         """
# #         Receives detected orange cone clusters from edge_vectors_publisher's
# #         parallel cone-detection pass (see that file's Orange Cone Detection
# #         section). This is the sole trigger for the parking maneuver now --
# #         replaces the earlier LIDAR-based entrance detection entirely.

# #         Only acts once we've actually reached the point of needing to park
# #         (MISSION_COMPLETE) and aren't already mid-maneuver. Requires BOTH
# #         cone clusters to be visible (vector_count == 2) with enough
# #         separation between their centroids to trust it as a real gap, not
# #         one cone's contour fragmented into two pieces.
# #         """
# #         if self.mission_state != 'MISSION_COMPLETE' or self.parking_phase is not None:
# #             return
# #         if message.vector_count < 2:
# #             return

# #         cx1 = (message.vector_1[0].x + message.vector_1[1].x) / 2.0
# #         cx2 = (message.vector_2[0].x + message.vector_2[1].x) / 2.0
# #         separation = abs(cx2 - cx1)

# #         if separation < MIN_CONE_SEPARATION_PX:
# #             return  # too close together to trust as a real gap

# #         # Turn toward whichever side the gap's center actually sits on in
# #         # the frame, so the turn carries the buggy into the middle of the
# #         # two cones rather than a fixed blind direction.
# #         gap_center_x = (cx1 + cx2) / 2.0
# #         image_center_x = message.image_width / 2.0
# #         self.parking_turn_direction = 1.0 if gap_center_x < image_center_x else -1.0

# #         self.parking_phase = 'TURNING'
# #         self.parking_phase_started_at = time.time()
# #         self.get_logger().info(
# #             f"Parking bay cone gap detected (separation={separation:.0f}px) -- turning "
# #             f"{'left' if self.parking_turn_direction > 0 else 'right'} into it.")

# #     def _handle_parking(self):
# #         """
# #         Bonus parking maneuver -- called from publish_drive_commands every
# #         control tick while self.parking_phase is not None (see
# #         cone_vectors_callback for the trigger). Purely time-based from here
# #         on; no further sensor input needed once committed.

# #         TURNING: hold a firm, fixed-duration turn toward the gap.
# #         ENTERING: drive straight forward for a fixed duration to clear the
# #           entrance and get inside the bay.
# #         DONE: stop for good and report PARKED (once).
# #         """
# #         if self.parking_phase == 'TURNING':
# #             self.target_speed = PARKING_CENTER_SPEED
# #             self.target_turn = self.parking_turn_direction * PARKING_TURN_MAGNITUDE

# #             if time.time() - self.parking_phase_started_at > PARKING_TURN_DURATION_SEC:
# #                 self.parking_phase = 'ENTERING'
# #                 self.parking_phase_started_at = time.time()
# #                 self.get_logger().info("Turn into bay complete -- entering.")

# #         elif self.parking_phase == 'ENTERING':
# #             self.target_speed = PARKING_CENTER_SPEED
# #             self.target_turn = 0.0

# #             if time.time() - self.parking_phase_started_at > PARKING_FORWARD_DURATION_SEC:
# #                 self.parking_phase = 'DONE'
# #                 self.rover_move_manual_mode(0.0, 0.0)
# #                 self.get_logger().info("Forward entry complete -- stopping to park.")

# #         elif self.parking_phase == 'DONE':
# #             self.rover_move_manual_mode(0.0, 0.0)
# #             if not self.parked_message_sent:
# #                 self.send_server_message("PARKED")
# #                 self.parked_message_sent = True
# #                 self.get_logger().info("Sent PARKED to server.")

# #     # ------------------ Server Communication Helpers ------------------

# #     def _next_uid(self):
# #         """Advances our own rolling message-ID counter (wraps at 256, matching uint8)."""
# #         uid = self.own_uid_counter
# #         self.own_uid_counter = (self.own_uid_counter + 1) % 256
# #         return uid

# #     def extract_building_id(self, raw_text):
# #         """
# #         Pulls a known building ID (PATIENT_n / HOSPITAL_n / FAKE_HOSPITAL_n) out of
# #         a raw string. Handles both a bare "PATIENT_1" and a wrapped "{LOC: PATIENT_1}" style payload.
# #         Returns None if nothing recognizable is found.
# #         """
# #         if not raw_text:
# #             return None
# #         match = BUILDING_ID_PATTERN.search(raw_text)
# #         return match.group(1) if match else None

# #     def send_server_message(self, text_msg, ack=0, uid=None):
# #         """
# #         Sends a message to the Server.
# #         - For NEW outgoing data (QR results, PARKED, etc.), leave uid=None: we'll
# #           stamp it with our own rolling counter and ack=0.
# #         - For an ACK reply to something the server just sent us, pass ack=1 and
# #           uid=<the uid we received>, so the server can match it to the right packet.
# #         """
# #         server_msg = ServerCommunication()
# #         server_msg.src = 1                                  # Buggy
# #         server_msg.dest = 2                                 # Server
# #         server_msg.uid = uid if uid is not None else self._next_uid()
# #         server_msg.ack = ack
# #         server_msg.msg = text_msg
# #         self.publisher_server.publish(server_msg)
# #         self.get_logger().info(
# #             f"Sent to Server: uid={server_msg.uid} ack={server_msg.ack} msg='{text_msg}'")

# #     # ------------------ Callback Implementations ------------------

# #     def server_communication_callback(self, message):
# #         """
# #         Receives coordination commands from the server.

# #         Every packet is either:
# #         - an ACK from the server (message.ack == 1) confirming something WE sent
# #           earlier -- no reply needed, just note it. The one exception is
# #           AWAIT_PARKING_GO: after the 3rd/final hospital, the server has no
# #           further patient to assign, so its ack IS the signal to go park.
# #         - a fresh data packet from the server (message.ack == 0) -- we MUST send
# #           back an ack=1 packet with the SAME uid immediately, or after 5 retries
# #           the server gives up and ends the run as "Connection Lost". This is
# #           also the actual "next destination" message the guide describes --
# #           the buggy stays stopped (see STOPPED_MISSION_STATES) until this
# #           arrives, then resumes driving toward whatever it names.
# #         """
# #         if message.dest != 1:
# #             return  # If not addressed to the Buggy, then just ignore

# #         if message.ack == 1:
# #             # This just confirms the server received something we sent.
# #             self.get_logger().info(f"Server ACKed our uid={message.uid}")
# #             if self.mission_state == 'AWAIT_PARKING_GO':
# #                 # Final hospital confirmed and acked -- no more patients left
# #                 # for the server to assign, so this ack is what releases us.
# #                 self.mission_state = 'MISSION_COMPLETE'
# #                 self.get_logger().info("Final delivery acknowledged -- heading for bonus parking.")
# #             return

# #         # Fresh data from the server: ack it right away, then act on the payload.
# #         self.send_server_message("", ack=1, uid=message.uid)
# #         self.get_logger().info(f"Received Server Message: '{message.msg}' (mission_state={self.mission_state})")

# #         if self.mission_state == 'AWAIT_HOSPITAL_ASSIGNMENT':
# #             hospital_id = self.extract_building_id(message.msg)
# #             if hospital_id and hospital_id.startswith('HOSPITAL_'):
# #                 self.assigned_hospital_id = hospital_id
# #                 self.current_hospital_letter = BUILDING_TO_LETTER.get(hospital_id)
# #                 self.mission_state = 'SEARCH_HOSPITAL'
# #                 self.get_logger().info(
# #                     f"Assigned hospital: {hospital_id} -- resuming, following sign '{self.current_hospital_letter}'")
# #             else:
# #                 self.get_logger().warn(
# #                     f"Got a destination message while waiting for a hospital assignment, but couldn't "
# #                     f"parse a HOSPITAL_id out of it: raw msg='{message.msg}' -> extracted={hospital_id!r}. "
# #                     f"Staying in AWAIT_HOSPITAL_ASSIGNMENT.")

# #         elif self.mission_state == 'AWAIT_NEXT_PATIENT':
# #             patient_id = self.extract_building_id(message.msg)
# #             if patient_id and patient_id.startswith('PATIENT_'):
# #                 self.current_patient_id = patient_id
# #                 self.current_patient_letter = BUILDING_TO_LETTER.get(patient_id)
# #                 self.mission_state = 'SEARCH_PATIENT'
# #                 self.get_logger().info(
# #                     f"Assigned next patient: {patient_id} -- resuming, following sign '{self.current_patient_letter}'")
# #             else:
# #                 self.get_logger().warn(
# #                     f"Got a destination message while waiting for the next patient, but couldn't parse a "
# #                     f"PATIENT_id out of it: raw msg='{message.msg}' -> extracted={patient_id!r}. "
# #                     f"Staying in AWAIT_NEXT_PATIENT.")

# #         elif self.mission_state == 'MISSION_COMPLETE':
# #             # Server's reply to our "PARKED" message is either "OK" or "INVALID"
# #             if message.msg == "OK":
# #                 self.mission_state = 'PARKED'
# #                 self.get_logger().info("Server confirmed parking. Mission fully complete!")
# #             elif message.msg == "INVALID":
# #                 self.parked_message_sent = False  # allow another PARKED attempt
# #                 self.get_logger().warn("Server rejected parking position -- retrying.")

# #         else:
# #             self.get_logger().warn(
# #                 f"Received a destination message but mission_state='{self.mission_state}' wasn't "
# #                 f"expecting one -- acked it but ignored the payload '{message.msg}'.")

# #     def _current_target_letter(self):
# #         """Which lettered sign (A/B/C or X/Y/Z) we care about right now, or None."""
# #         if self.mission_state == 'SEARCH_PATIENT':
# #             return self.current_patient_letter
# #         elif self.mission_state == 'SEARCH_HOSPITAL':
# #             return self.current_hospital_letter
# #         return None

# #     def _handle_building_detection(self, building_id):
# #         """
# #         Called the instant a QR is decoded
# #         """
# #         if self.pending_building_id is not None:
# #             return

# #         if self.mission_state == 'SEARCH_PATIENT':
# #             if building_id == self.current_patient_id and building_id not in self.delivered_patients:
# #                 self.get_logger().info(
# #                     f"Read QR for patient {building_id} -- continuing toward the building before reporting.")
# #                 self.pending_building_id = building_id
# #                 self.qr_side_trigger_since = None

# #         elif self.mission_state == 'SEARCH_HOSPITAL':
# #             if building_id == self.assigned_hospital_id:
# #                 self.get_logger().info(
# #                     f"Read QR for hospital {building_id} -- continuing toward the building before reporting.")
# #                 self.pending_building_id = building_id
# #                 self.qr_side_trigger_since = None
# #             elif building_id.startswith('FAKE_HOSPITAL'):
# #                 self.get_logger().warn(f"Ignoring fake hospital {building_id} -- not reporting it.")
# #             else:
# #                 self.get_logger().warn(
# #                     f"Saw {building_id}, but target is {self.assigned_hospital_id} -- continuing.")

# #     def _report_pending_building(self):
# #         """
# #         Actually stops and reports to the server, now that lidar_callback has
# #         confirmed we're beside the building (extreme left/right sector close
# #         for QR_SIDE_TRIGGER_DURATION_SEC
# #         """
# #         building_id = self.pending_building_id
# #         self.pending_building_id = None

# #         if self.mission_state == 'SEARCH_PATIENT':
# #             self.get_logger().info(f"Arrived at the building -- reporting patient {building_id} to server.")
# #             self.send_server_message(building_id)
# #             self.mission_state = 'AWAIT_HOSPITAL_ASSIGNMENT'

# #         elif self.mission_state == 'SEARCH_HOSPITAL':
# #             self.get_logger().info(f"Arrived at the building -- confirming hospital {building_id} to server.")
# #             self.send_server_message(building_id)
# #             self.delivered_patients.add(self.current_patient_id)
# #             self.current_patient_id = None
# #             self.assigned_hospital_id = None
# #             self.current_hospital_letter = None

# #             if len(self.delivered_patients) >= 3:
# #                 self.mission_state = 'AWAIT_PARKING_GO'
# #                 self.get_logger().info("All 3 patients delivered! Waiting for final acknowledgement before parking.")
# #             else:
# #                 self.mission_state = 'AWAIT_NEXT_PATIENT'

# #     def qr_detection_callback(self, message):
# #         """
# #         Parses the raw QR string and hands it to the shared handler above.
# #         """
# #         raw = message.data
# #         self.get_logger().info(f"Heard QR code: {raw}")
# #         building_id = self.extract_building_id(raw)
# #         if building_id is None:
# #             return
# #         self._handle_building_detection(building_id)

# #     def sign_board_callback(self, message):
# #         """
# #         We cache the raw frame regardless, then immediately check whether it contains our
# #         current target letter -- if so, open the turn window right away via
# #         _open_turn_window().
# #         """

# #         target_letter = self._current_target_letter()
# #         if target_letter is None:
# #             return  # not currently navigating toward any specific building

# #         direction = self._direction_for_letter(message.data, target_letter)
# #         if direction is None:
# #             return  # this frame didn't include a panel for our target letter

# #         self._open_turn_window(direction, target_letter)

# # def main(args=None):
# #     rclpy.init(args=args)
# #     node = LineFollower()
# #     try:
# #         rclpy.spin(node)
# #     except KeyboardInterrupt:
# #         pass
# #     finally:
# #         node.destroy_node()
# #         rclpy.shutdown()

# # if __name__ == '__main__':
# #     main()



# # Copyright 2024-2026 NXP
# # Copyright 2016 Open Source Robotics Foundation, Inc.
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

# import rclpy
# from rclpy.node import Node
# from rclpy.qos import qos_profile_sensor_data
# import time
# import re
# import math
# from collections import deque
# from sensor_msgs.msg import Joy, LaserScan
# from std_msgs.msg import String, Bool
# from nav_msgs.msg import Odometry
# from synapse_msgs.msg import EdgeVectors, ServerCommunication

# QOS_PROFILE_DEFAULT = 10
# PI = math.pi

# # Control bounds
# SPEED_MIN = 0.0
# SPEED_MAX = 1.0
# TURN_MIN = -1.0
# TURN_MAX = 1.0

# # ------------------ Mission Constants ------------------
# # Sign board letter <-> building ID, straight from the README's "Sign to Building Map" table.
# LETTER_TO_BUILDING = {
#     'A': 'PATIENT_1', 'B': 'PATIENT_2', 'C': 'PATIENT_3',
#     'X': 'HOSPITAL_1', 'Y': 'HOSPITAL_2', 'Z': 'HOSPITAL_3',
# }
# BUILDING_TO_LETTER = {v: k for k, v in LETTER_TO_BUILDING.items()}

# # Regex to pull a known building ID out of a raw QR/server string, in case it
# # arrives wrapped like "{LOC: PATIENT_1}" instead of a bare "PATIENT_1".
# BUILDING_ID_PATTERN = re.compile(r'(FAKE_HOSPITAL_\d|HOSPITAL_\d|PATIENT_\d)')

# # ------------------ Bonus Parking Maneuver (vision-based) ------------------
# # Driven by /cone_vectors (see edge_vectors_publisher's parallel orange-
# # detection pass, which does its own min-cluster-size filtering via
# # MIN_CONE_CLUSTER_AREA_PX -- see that file). As soon as a SINGLE cone
# # cluster is seen, the buggy commits to a sharp turn toward whichever side
# # of the frame it's on, holds that turn for a fixed duration, then drives
# # straight until LIDAR says the cone ahead is close enough to stop.
# #
# # How long (s) to hold the sharp turn toward the cone's side.
# # ------------------ Bonus Parking Maneuver ------------------
# # How close the "wall" side must read to count as a solid building, not an
# # opening.
# PARKING_BUILDING_MIN_DIST = 0.5                                  
# # How close each individual cone must read to count as part of the gap
# # pattern (not just background clutter).
# PARKING_CONE_MAX_DIST = 5.0
# # Minimum angular width (radians) of the gap between the two cone clusters --
# # filters out a single missing/noisy ray from looking like a real opening.
# PARKING_CONE_GAP_MIN_ANGLE = math.radians(5)
# # How long (s) to hold a committed turn while swinging into the bay, before
# # switching to slot-centering. Same fixed-duration-turn idea as the existing
# # obstacle-avoidance state machine below, for consistency.
# PARKING_TURN_DURATION_SEC = 5.0                                              # CHANGED FROM-1.05 
# # Speed while turning into and centering within the slot -- deliberately
# # slow, this is a precision maneuver, not a cruise.
# PARKING_CENTER_SPEED = 0.2

# # How many pixels to offset target_center_x by, in edge_vectors_callback,
# # while a sign-directed turn window is open.
# TURN_NUDGE_PIXELS = 130.0

# # CHANGED---------------------------------------

# # Narrow forward band used ONLY during the parking turn-in, to react to a
# # cone getting close mid-turn -- deliberately tighter than FRONT_HALF_ANGLE
# # (used for general obstacle avoidance elsewhere) since this just needs to
# # catch "about to clip something directly ahead", not general path planning.
# PARKING_NUDGE_HALF_ANGLE = math.radians(15)
# PARKING_NUDGE_TRIGGER_DIST = 0.45   # start nudging once something's this close, dead ahead
# PARKING_NUDGE_STRENGTH = 150        # how hard to push turn away from it (added on top of the base turn)
# #------------------------------------------------
# PRE_TURN_ADVANCE_SEC = 0.5

# # ------------------ Lane-Width Estimation ------------------
# # We keep a short rolling history of measurements and
# # use whichever value the width has actually SAT AT for the longest --
# # a brief blip stays a small minority in the window and gets outvoted.

# # How far back (in seconds) to remember width measurements.
# LANE_WIDTH_HISTORY_WINDOW_SEC = 4.0
# # Smaller = stricter grouping (more sensitive to small genuine changes); larger = more tolerant
# # of noise, but slower to notice a real width change (e.g. perspective shift).
# LANE_WIDTH_BIN_PX = 8.0

# LANE_WIDTH_HISTORY_MAXLEN = 400


# # Also doubles as the parking CENTERING stop condition: once min_front drops
# # below this, the front cone-pair marking the back of the slot is considered
# # "aligned right in front of us" and the buggy stops for good.
# DESIRED_WALL_DIST = 0.4
# KP_WALL = 1.0
# MAX_CORRECTION = 0.6

# FRONT_HALF_ANGLE = math.radians(20)
# SIDE_HALF_ANGLE = math.radians(70)
# OBSTACLE_TRIGGER_DIST = 0.6
# CLEAR_DIST = 1.0

# AVOIDANCE_ANGULAR_SPEED_MAX = 3.0 #0.9
# AVOIDANCE_ANGULAR_SPEED_MIN = 0.35

# AVOIDANCE_MAX_DURATION_SEC = 1.5
# AVOIDANCE_OVERTIME_ANGULAR_SPEED = 0.2

# RECOVERY_RAMP_TICKS = 5

# AVOIDANCE_CAMERA_BLEND_WEIGHT = 0.2


# # ------------------ QR Arrival Detection (side-facing, duration-gated) ------------------
# # Angular band (radians from straight ahead) considered "extreme side" --
# # distinct from SIDE_HALF_ANGLE above, which is used for general obstacle
# # avoidance. This is deliberately close to perpendicular (near 90 degrees),
# # since that's where something directly beside the buggy registers.
# EXTREME_SIDE_ANGLE_MIN = math.radians(80)
# EXTREME_SIDE_ANGLE_MAX = math.radians(100)

# # Distance (m) on the extreme side sector below which we consider "there's a
# # building right beside us". Tune based on how far your QR boards sit from
# # the road centerline.
# QR_SIDE_TRIGGER_DIST = 0.8 #0.4
# # How long (s) that closeness has to hold CONTINUOUSLY before we trust it and
# # actually stop+report -- filters out a single noisy/glancing reading.
# QR_SIDE_TRIGGER_DURATION_SEC = 0.6

# # ------------------ Protocol-Driven Stopping ------------------
# # Mission states where the buggy sits completely still because it's waiting
# # on a specific message from the server.
# STOPPED_MISSION_STATES = {
#     'AWAIT_HOSPITAL_ASSIGNMENT',  # just reported a patient -- waiting for the hospital name
#     'AWAIT_NEXT_PATIENT',         # just confirmed a hospital -- waiting for the next patient name
#     'AWAIT_PARKING_GO',           # just confirmed the 3rd/final hospital -- waiting for its ack before parking
#     'PARKED',                     # server confirmed we're parked correctly -- mission over
# }

# # CONFIGURATION:
# # The buggy is driven in manual mode by publishing standard controller Joy messages to /cerebri/in/joy.
# # The layout is: msg.axes = [0.0, speed, 0.0, turn]
# # - speed: positive for forward, negative for reverse. Range: [-1.0, 1.0]
# # - turn: positive for left steer, negative for right steer. Range: [-1.0, 1.0]
# # msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1] (Keep buttons set to this pattern for manual override mode)

# class LineFollower(Node):
#     """
#     Core controller Node for the B3RB buggy.
#     By default, it publishes a safe drive-straight command on a timer loop.
#     Implement logic inside the callbacks to steer, dodge obstacles, detect destinations,
#     communicate with the server, and park.
#     """
#     def __init__(self):
#         super().__init__('line_follower')

#         # ------------------ Subscriptions ------------------
        
#         # 1. Lane Edge Vectors (from edge_vectors_publisher)
#         self.subscription_vectors = self.create_subscription(
#             EdgeVectors,
#             '/edge_vectors',
#             self.edge_vectors_callback,
#             QOS_PROFILE_DEFAULT)

#         # 1b. Orange Cone Vectors (from edge_vectors_publisher's parallel
#         # cone-detection pass) -- only acted on once MISSION_COMPLETE, see
#         # cone_vectors_callback.
#         self.subscription_cone_vectors = self.create_subscription(
#             EdgeVectors,
#             '/cone_vectors',
#             self.cone_vectors_callback,
#             QOS_PROFILE_DEFAULT)

#         self.subscription_cone_vectors = self.create_subscription(
#                     Odometry,
#                     '/cerebri/out/joy',
#                     self.cone_vectors_callback,
#                     QOS_PROFILE_DEFAULT)

#         # 2. LIDAR Obstacle Scanner
#         self.subscription_lidar = self.create_subscription(
#             LaserScan,
#             '/scan',
#             self.lidar_callback,
#             QOS_PROFILE_DEFAULT)

#         # 3. Server Communication Feedback Loop
#         self.subscription_server = self.create_subscription(
#             ServerCommunication,
#             '/ServerCommunication',
#             self.server_communication_callback,
#             QOS_PROFILE_DEFAULT)

#         # 4. QR Code Detections (from qr_detector)
#         self.subscription_qr = self.create_subscription(
#             String,
#             '/qr_detection',
#             self.qr_detection_callback,
#             QOS_PROFILE_DEFAULT)

#         # 5. Sign Board Detections (from object_recognizer)
#         self.subscription_signs = self.create_subscription(
#             String,
#             '/sign_board_detection',
#             self.sign_board_callback,
#             QOS_PROFILE_DEFAULT)
        
#         # ------------------ Publishers ------------------
        
#         # Publisher to drive/steer the buggy
#         self.publisher_joy = self.create_publisher(
#             Joy,
#             '/cerebri/in/joy',
#             QOS_PROFILE_DEFAULT)

#         # Publisher to send messages to the Server
#         self.publisher_server = self.create_publisher(
#             ServerCommunication,
#             '/ServerCommunication',
#             QOS_PROFILE_DEFAULT)

#         # ------------------ State Variables & Timer ------------------
        
#         # Default controls: drive straight slowly
#         self.target_speed = 1.0
#         self.target_turn = 0.0
#         self.destination_directions={}
#         self.junction_direction=0.0
#         self.avoidance_started_at = 0.0
#         self.recovery_ticks_left = 0
#         self.recovery_start_turn = 0.0 


#         # State variables
#         self.obstacle_detected = False
#         self.avoidance_turn = 0.0

#         # Lidar avoidance state machine
#         self.lidar_state = 'FORWARD'
#         self.turn_direction = 1     # +1 = steer left, -1 = steer right
#         self.follow_side = -1       # which side (+1 left / -1 right) to wall-follow

#         # ------------------ PID Lane-Centering State ------------------
#         self.last_time = None       # WAIT to start the clock until the first vector message arrives
#         self.prev_error = 0.0
#         self.integral_error = 0.0
#         self.assumed_lane_width = 400.0
#         self.lane_width_history = deque(maxlen=LANE_WIDTH_HISTORY_MAXLEN)  # (timestamp, width) samples
#         self.no_vector_since = None  # timestamp of when vector_count last dropped to 0

#         self.camera_turn = 0.0
#         self.camera_turn_reliable = False  # False while blind/guessing (vector_count == 0)

#         # PID constants
#         self.Kp = 0.005
#         self.Ki = 0.0
#         self.Kd = 0.001

#         # ------------------ Mission State Machine ------------------
#         self.mission_state = 'SEARCH_PATIENT'

#         self.delivered_patients = set()
        
#         self.current_patient_letter = 'A'
#         self.current_patient_id = 'PATIENT_1'  

#         self.current_hospital_letter = None
#         self.assigned_hospital_id = None

#         # Rolling message-ID counter for OUR side of the protocol (0-255, wraps).
#         # The server keeps its own independent counter
#         self.own_uid_counter = 0

#         # Set the instant a matching QR is decoded, cleared once we've
#         # actually arrived and reported it.
#         self.pending_building_id = None
#         # Timestamp of when the extreme-side closeness condition started
#         # continuously holding true; None whenever it isn't currently true.
#         # See QR_SIDE_TRIGGER_DIST / QR_SIDE_TRIGGER_DURATION_SEC.
#         self.qr_side_trigger_since = None

#         # ------------------ Sign-Directed Turning State ------------------
#         self.state_direction = 0.0  # +1.0 = swing left, -1.0 = swing right, 0.0 = go straight

#         # Bonus parking task.
#         self.parked_message_sent = False
#         self.parking_phase = None          # None -> 'TURNING' -> 'ENTERING' -> 'DONE'
#         self.parking_turn_direction = 1.0  # +1.0 = turn left, -1.0 = turn right; decided by cone_vectors_callback
#         self.parking_phase_started_at = 0.0
#         # Cached every lidar_callback tick regardless of what else happens
#         # that tick -- _handle_parking (called from publish_drive_commands)
#         # reads this for its distance-based stop condition.
#         self.latest_min_front = float('inf')

#         # Timer to publish drive commands at 10Hz
#         self.control_timer = self.create_timer(0.1, self.publish_drive_commands)

#         self.get_logger().info("Line Follower controller initialized")


#         #floyd warshall algorithm
#         self.node_counter = 0 #count the number of unique jucntion it comes across
#         self.nodes = set() #full list of every node in graph
#         self.junction_positions = {} # {'I1': (x, y)}
#         self.edges = {} #from_node to_node = cost {I{I2 : 3.2}} - what did i directly observe, direct adjacency
#         self.dist = {} #cheapest known cost to get from one node to another - the actual shortest path 
#         self.next_node = {}#which node to go to next
#         self.current_node = None #where the graph think the buggy currently is
#         self.graph_dirty = False #has anything new been added or changed since the last time the shortest path was recomputed
#         self.last_node_departure_time = None #when did the nuggy leave the current node
#         self.locked_junction_xy = None # captured ONCE per blind-window
#         self.latest_odom_xy = None#the most recent odom reading
#         self.active_path = None#the actual list of node being followed
#         self.active_path_index = 0


#     def odom_callback(self, message):
#         x=message.pose.pose.position.x
#         y=message.pose.pose.position.y
#         self.latest_odoom_xy=(x,y)
#         self.get_logger().info(str(x))
#         self.get_logger().info(str(y))


#     def publish_drive_commands(self): # Timer callback for joystick commands
#         msg = Joy() # Initialize Joy message
#         msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1] # Set manual override array

#         # Highest priority: the parking maneuver, once triggered, drives itself
#         # entirely from here (time-based -- see _handle_parking) rather than
#         # from any particular sensor callback, since it needs to keep running
#         # every control tick regardless of whether a new cone_vectors message
#         # has arrived.
#         if self.parking_phase is not None:
#             self._handle_parking()
#             clamped_turn = max(min(self.target_turn, TURN_MAX), TURN_MIN)
#             msg.axes = [0.0, self.target_speed, 0.0, clamped_turn]
#             self.publisher_joy.publish(msg)
#             return

#         # Next priority: while parked, or while sitting still waiting on the server's next message, stay put
#         if self.mission_state in STOPPED_MISSION_STATES:
#             msg.axes = [0.0, 0.0, 0.0, 0.0]
#             self.publisher_joy.publish(msg)
#             return

#         clamped_turn = max(min(self.target_turn, TURN_MAX), TURN_MIN)
#         msg.axes = [0.0, self.target_speed, 0.0, clamped_turn]

#         self.publisher_joy.publish(msg) # Publish to Cerebri



#     def rover_move_manual_mode(self, speed, turn):
#         """Helper to immediately set control speed and steering angle."""
#         self.target_speed = float(max(min(speed, SPEED_MAX), -SPEED_MAX))
#         self.target_turn = float(max(min(turn, TURN_MAX), -TURN_MAX))

#     # ------------------ Callback Implementations ------------------

#     def _open_turn_window(self, direction, target_letter):
#         """
#         Called the moment a sign board matching our current target is seen.
#         Sets state_direction
#         """
#         if direction == 'UP':
#             direction = 'STRAIGHT'

#         if direction == 'LEFT':
#             self.state_direction = 1.0
#         elif direction == 'RIGHT':
#             self.state_direction = -1.0
#         elif direction == 'STRAIGHT':
#             self.state_direction = 0.0
#         else:
#             return

#         if target_letter is not None:
#             self.destination_directions[target_letter] = self.state_direction

#         self.get_logger().info(f"{self.destination_directions}")


#     def _direction_for_letter(self, combined_detections, target_letter):
#         """
#         Picks the direction for one letter out of object_recognizer's
#         comma-joined multi-panel string (e.g. "A_left,B_up,C_left" ->
#         "LEFT" for target_letter='A')
#         """
#         if not combined_detections or not target_letter:
#             return None
#         for pair in combined_detections.split(','):
#             parts = pair.split('_', 1)
#             if len(parts) != 2:
#                 continue
#             letter, direction = parts
#             if letter.strip().upper() == target_letter.upper():
#                 return direction.strip().upper()
#         return None

#     def _update_assumed_lane_width(self, measured_width):
#         """
#         Updates self.assumed_lane_width from a fresh two-line measurement,
#         using recent history instead of trusting the single new sample
#         outright
#         Method: bucket every measurement from the last
#         LANE_WIDTH_HISTORY_WINDOW_SEC seconds into bins LANE_WIDTH_BIN_PX
#         pixels wide, find the bin with the most samples (the width the
#         buggy has actually been reading for the longest -- a brief
#         obstacle-caused blip stays a small minority and loses), then average
#         the raw (unbucketed) values inside just that winning bin. The mode
#         picks out the stable plateau; averaging within it smooths ordinary
#         frame-to-frame jitter without being dragged by the blip.
#         """
#         now = time.time()
#         self.lane_width_history.append((now, measured_width))

#         # Drop anything older than the history window.
#         cutoff = now - LANE_WIDTH_HISTORY_WINDOW_SEC
#         while self.lane_width_history and self.lane_width_history[0][0] < cutoff:
#             self.lane_width_history.popleft()

#         # Group recent samples into bins and track the raw values in each.
#         bins = {}
#         for _, width in self.lane_width_history:
#             bin_key = round(width / LANE_WIDTH_BIN_PX)
#             bins.setdefault(bin_key, []).append(width)

#         # Pick the most-populated bin (the longest-held width) and average
#         # just its raw values for a precise, de-jittered estimate.
#         mode_bin_values = max(bins.values(), key=len)
#         self.assumed_lane_width = sum(mode_bin_values) / len(mode_bin_values)

#     def edge_vectors_callback(self, message):
#         """
#         Receives lane boundary vectors and computes steering via a PID
#         controller
#         """
#         self.camera_turn_reliable = message.vector_count > 0

#         image_center_x = message.image_width / 2.0
#         target_center_x = image_center_x
#         if message.vector_count == 2:
#             center_left = (message.vector_1[0].x + message.vector_1[1].x) / 2.0
#             center_right = (message.vector_2[0].x + message.vector_2[1].x) / 2.0

#             target_center_x = (center_left + center_right) / 2.0

#             self._update_assumed_lane_width(abs(center_right - center_left))
#             if self.no_vector_since is not None : # lines visible again -- next loss gets a fresh advance phase
#                 self._confirm_intersection_passage()
#             self.no_vector_since =None

#         elif message.vector_count == 1:
#             # 1. Figure out which point is top and which is bottom
#             if message.vector_1[0].y > message.vector_1[1].y:
#                 bottom_x = message.vector_1[0].x
#                 top_x = message.vector_1[1].x
#             else:
#                 bottom_x = message.vector_1[1].x
#                 top_x = message.vector_1[0].x

#             # Use the middle of the line for "lookahead" centering
#             center_x = (bottom_x + top_x) / 2.0

#             # 2. Check the lean of the line to perfectly identify it
#             if top_x > bottom_x:
#                 # The line leans right, so it MUST be the LEFT boundary
#                 target_center_x = center_x + (self.assumed_lane_width / 2.0)
#             else:
#                 # The line leans left, so it MUST be the RIGHT boundary
#                 target_center_x = center_x - (self.assumed_lane_width / 2.0)

#             if self.no_vector_since is not None:
#                 self._confirm_intersection_passage()
#             self.no_vector_since=None # at least one line visible -- not blind

#         else:
#             # ------------------ Sign-directed turn window ------------------
#             current_time = time.time()
#             if self.no_vector_since is None:
#                 self.no_vector_since = current_time  # just went blind -- start the advance clock
#                 if self.latest_odom_xy is not None :
#                     self.locked_junction_xy = self.latest_odom_xy
#                     self.get_logger().info(f"Graph junction locked {self.locked_junction_xy}")
#             time_blind = current_time - self.no_vector_since

#             target_letter = self._current_target_letter()
#             junction_direction = self.destination_directions.get(target_letter)

#             if junction_direction is not None and time_blind >= PRE_TURN_ADVANCE_SEC:
#                 self.junction_direction = junction_direction
#                 target_center_x = image_center_x - (junction_direction * TURN_NUDGE_PIXELS) # Yank the target point sideways in your prioritized turn direction to force a hard swing

#         error = image_center_x - target_center_x

#         # 2. Calculate Time Delta (dt)
#         current_time = self.get_clock().now()

#         # Prevent huge time delta on the very first frame
#         if self.last_time is None:
#             dt = 0.1  # Assume 0.1 seconds passed for the first frame
#         else:
#             dt_duration = current_time - self.last_time
#             dt = dt_duration.nanoseconds / 1e9  # Convert nanoseconds to seconds

#         if dt <= 0.0:
#             dt = 0.01  # Prevent division by zero on the very first frame

#         p_term = self.Kp * error

#         self.integral_error += (error * dt)

#         max_integral = 5000.0
#         self.integral_error = max(min(self.integral_error, max_integral), -max_integral)

#         i_term = self.Ki * self.integral_error

#         derivative = (error - self.prev_error) / dt
#         d_term = self.Kd * derivative

#         raw_steering = p_term + i_term + d_term

#         # --- UPDATE STATES AND APPLY ---
#         # Save current state for the next frame
#         self.prev_error = error
#         self.last_time = current_time

#         # Apply limits bounds [-1.0, 1.0] and store the PID's own opinion.
#         self.camera_turn = float(max(min(raw_steering, TURN_MAX), TURN_MIN))

#         if self.parking_phase is None and self.lidar_state == 'FORWARD':
#             self.target_turn = self.camera_turn


#     def lidar_callback(self, message):
#         min_front = float('inf')
#         min_left = float('inf')
#         min_right = float('inf')
#         min_extreme_left = float('inf')
#         min_extreme_right = float('inf')
#         min_narrow_left=float('inf')
#         min_narrow_right=float('inf')
#         angle = message.angle_min

#         for r in message.ranges:
#             if message.range_min < r < message.range_max:
#                 if -FRONT_HALF_ANGLE <= angle <= FRONT_HALF_ANGLE:
#                     min_front = min(min_front, r)
#                 elif FRONT_HALF_ANGLE < angle <= SIDE_HALF_ANGLE:
#                     min_left = min(min_left, r)
#                 elif -SIDE_HALF_ANGLE <= angle < -FRONT_HALF_ANGLE:
#                     min_right = min(min_right, r)

#                 if EXTREME_SIDE_ANGLE_MIN <= angle <= EXTREME_SIDE_ANGLE_MAX:
#                     min_extreme_left = min(min_extreme_left, r)
#                 elif -EXTREME_SIDE_ANGLE_MAX <= angle <= -EXTREME_SIDE_ANGLE_MIN:
#                     min_extreme_right = min(min_extreme_right, r)

#                 # CHANGED---------------------------
#                 if 0.0 <= angle <= PARKING_NUDGE_HALF_ANGLE:
#                     min_narrow_right = min(min_narrow_right, r)  # dead ahead, slightly right
#                 elif -PARKING_NUDGE_HALF_ANGLE <= angle < 0.0:
#                     min_narrow_left = min(min_narrow_left, r)    # dead ahead, slightly left
#                 #---------------------------------------
#             angle += message.angle_increment

#         # Cached unconditionally, before any of the branches below might
#         # return early -- _handle_parking's ENTERING stop condition needs a
#         # live reading even while everything else here is bypassed during
#         # the parking maneuver.
#         self.latest_min_front = min_front

#         # ------------------ Bonus Parking Maneuver ------------------
#         if self.mission_state == 'MISSION_COMPLETE':
#             if self.parking_phase is None:
#                 # Entrance signature: one extreme side reads as a solid wall
#                 # (the hospital), the OTHER reads as two cones with a real
#                 # gap between them (the bay opening) -- see _detect_cone_gap.
#                 # Turn direction is decided by whichever side has the gap.
#                 left_is_wall = min_extreme_left > PARKING_BUILDING_MIN_DIST
#                 right_is_wall = min_extreme_right > PARKING_BUILDING_MIN_DIST

#                 self.get_logger().info(
#                     f"front={min_front:.2f}, "
#                     f"left={min_left:.2f}, "
#                     f"right={min_right:.2f}, "
#                     f"ext_left={min_extreme_left:.2f}, "
#                     f"ext_right={min_extreme_right:.2f}"
#                 )
#                 self.get_logger().info(
#                     f"left_wall={left_is_wall}, "
#                     f"right_wall={right_is_wall}"
#                 )
                
#                 left_has_gap = self._detect_cone_gap(message, EXTREME_SIDE_ANGLE_MIN, EXTREME_SIDE_ANGLE_MAX)
#                 right_has_gap = self._detect_cone_gap(message, -EXTREME_SIDE_ANGLE_MAX, -EXTREME_SIDE_ANGLE_MIN)

#                 self.get_logger().info(
#                     f"left_gap={left_has_gap}, right_gap={right_has_gap}"
#                 )

#                 entrance_side = None
#                 if right_is_wall and left_has_gap:
#                     entrance_side = 'left'
#                     self.get_logger().info("Parking entrance side is left.")        # CHANGED
#                     self.parking_turn_direction = 1

#                 elif left_is_wall and right_has_gap:
#                     entrance_side = 'right'
#                     self.parking_turn_direction = -1
#                     self.get_logger().info("Parking entrance side is right.")        # CHANGED

#                 if entrance_side is not None:
#                     self.parking_phase = 'TURNING'
#                     self.parking_phase_started_at = time.time()

#                     self.get_logger().info(
#                         f"Parking bay entrance detected -- cone gap on the {entrance_side}, "
#                         f"wall on the opposite side. Turning {entrance_side} into the bay.")

#                     self.get_logger(). info(
#                         f"\n---------Timer Started \n"
#                     )

#             if self.parking_phase is not None:
#                 self._handle_parking(min_front, min_left, min_right, min_narrow_left, min_narrow_right)             # CHANGED                
#                 return  # the parking maneuver owns the buggy completely from here

            
#         # ------------------ QR-Read, Not-Yet-Arrived Buildings ------------------
#         if self.pending_building_id is not None:
#             side_close = min(min_extreme_left, min_extreme_right) < QR_SIDE_TRIGGER_DIST
#             if side_close:
#                 if self.qr_side_trigger_since is None:
#                     self.qr_side_trigger_since = time.time()
#                 elif time.time() - self.qr_side_trigger_since >= QR_SIDE_TRIGGER_DURATION_SEC:
#                     self._report_pending_building()
#                     self.qr_side_trigger_since = None
#                     return
#             else:
#                 self.qr_side_trigger_since = None  # lost the reading -- must hold steady again from scratch

#         # ------------------ Obstacle Avoidance ------------------
#         if self.pending_building_id is None:
#             if min_front < OBSTACLE_TRIGGER_DIST:
#                 if self.lidar_state != 'AVOIDING':
#                     self.turn_direction = 1 if min_left > min_right else -1
#                     self.follow_side = -self.turn_direction
#                     self.avoidance_started_at = time.time()
#                     self.get_logger().info(
#                         f"Obstacle at {min_front:.2f}m, steering "
#                         f"{'left' if self.turn_direction > 0 else 'right'}")

#                 self.lidar_state = 'AVOIDING'
#                 self.obstacle_detected = True

#                 elapsed = time.time() - self.avoidance_started_at
#                 if elapsed > AVOIDANCE_MAX_DURATION_SEC:

#                     turn_mag = AVOIDANCE_OVERTIME_ANGULAR_SPEED
#                 else:
#                     turn_mag = self._avoidance_turn_magnitude(min_front)

#                 camera_bias = self.camera_turn if self.camera_turn_reliable else 0.0
#                 blended_turn = (self.turn_direction * turn_mag) + (AVOIDANCE_CAMERA_BLEND_WEIGHT * camera_bias)
#                 self.target_turn = max(min(blended_turn, TURN_MAX), TURN_MIN)
#                 self.target_speed = SPEED_MAX * 0.5
#                 return


#             if self.lidar_state == 'AVOIDING':
#                 if min_front > CLEAR_DIST:
#                     self.lidar_state = 'RECOVERING'
#                     self.recovery_ticks_left = RECOVERY_RAMP_TICKS
#                     self.recovery_start_turn = self.turn_direction * self._avoidance_turn_magnitude(min_front)
#                     self.get_logger().info("Front clear -- ramping turn back to camera control.")
#                 else:
#                     elapsed = time.time() - self.avoidance_started_at
#                     turn_mag = (AVOIDANCE_OVERTIME_ANGULAR_SPEED
#                                 if elapsed > AVOIDANCE_MAX_DURATION_SEC
#                                 else self._avoidance_turn_magnitude(min_front))
#                     camera_bias = self.camera_turn if self.camera_turn_reliable else 0.0
#                     blended_turn = (self.turn_direction * turn_mag) + (AVOIDANCE_CAMERA_BLEND_WEIGHT * camera_bias)
#                     self.target_turn = max(min(blended_turn, TURN_MAX), TURN_MIN)
#                     self.target_speed = SPEED_MAX * 0.5


#             elif self.lidar_state == 'RECOVERING':
#                 frac = self.recovery_ticks_left / RECOVERY_RAMP_TICKS
#                 camera_bias = self.camera_turn if self.camera_turn_reliable else 0.0
#                 blended_turn = (self.recovery_start_turn * frac) + (camera_bias * (1.0 - frac))
#                 self.target_turn = max(min(blended_turn, TURN_MAX), TURN_MIN)
#                 self.target_speed = SPEED_MAX * 0.5
#                 self.recovery_ticks_left -= 1

#                 if self.recovery_ticks_left <= 0:
#                     self.lidar_state = 'FORWARD'
#                     self.obstacle_detected = False
#                     self.avoidance_turn = 0.0
#                     self.target_speed = SPEED_MAX
#                     self.get_logger().info("Recovery ramp complete -- handing control back to camera (FORWARD).")

#     def _avoidance_turn_magnitude(self, min_front):
#         """
#         Scales the avoidance turn between AVOIDANCE_ANGULAR_SPEED_MIN and
#         AVOIDANCE_ANGULAR_SPEED_MAX based on how close the obstacle still is.
#         min_front near OBSTACLE_TRIGGER_DIST (just triggered, most urgent) ->
#         near MAX. min_front near CLEAR_DIST (about to exit) -> near MIN.
#         This is what stops the buggy from holding a near-max turn for the
#         entire time it's skirting a wide obstacle.
#         """
#         span = CLEAR_DIST - OBSTACLE_TRIGGER_DIST
#         if span <= 0:
#             return AVOIDANCE_ANGULAR_SPEED_MAX
#         frac = (CLEAR_DIST - min_front) / span
#         frac = max(0.0, min(1.0, frac))
#         return AVOIDANCE_ANGULAR_SPEED_MIN + frac * (AVOIDANCE_ANGULAR_SPEED_MAX - AVOIDANCE_ANGULAR_SPEED_MIN)

#     def cone_vectors_callback(self, message):
#         """
#         Receives detected orange cone clusters from edge_vectors_publisher's
#         parallel cone-detection pass (see that file's Orange Cone Detection
#         section, including its own MIN_CONE_CLUSTER_AREA_PX size filter).
#         This is the sole trigger for the parking maneuver.

#         Only acts once we've actually reached the point of needing to park
#         (MISSION_COMPLETE) and aren't already mid-maneuver. Triggers off a
#         SINGLE cone cluster -- no separation/gap requirement -- as soon as
#         one is visible.
#         """
#         if self.mission_state != 'MISSION_COMPLETE' or self.parking_phase is not None:
#             return
#         if message.vector_count < 1:
#             return

#         # Whichever cluster was reported (vector_1 is always the one filled
#         # first regardless of which side of frame it's on -- see
#         # edge_vectors_publisher's process_image_for_cone_vectors).
#         cx = (message.vector_1[0].x + message.vector_1[1].x) / 2.0
#         image_center_x = message.image_width / 2.0
#         self.parking_turn_direction = 1.0 if cx < image_center_x else -1.0

#         self.parking_phase = 'TURNING'
#         self.parking_phase_started_at = time.time()
#         self.get_logger().info(
#             f"Orange cone cluster detected (x={cx:.0f}px, frame center={image_center_x:.0f}px) -- "
#             f"sharp turn {'left' if self.parking_turn_direction > 0 else 'right'} toward it.")

#     def _handle_parking(self, min_front, min_left, min_right, min_narrow_left, min_narrow_right):
#         """
#         Bonus parking maneuver -- called from publish_drive_commands every
#         control tick while self.parking_phase is not None (see
#         cone_vectors_callback for the trigger).

#         TURNING: hold a firm, fixed-duration turn toward the cone's side.
#         ENTERING: drive straight until LIDAR says the cone ahead is close
#           (self.latest_min_front, kept fresh by lidar_callback every tick
#           regardless of what else it's doing -- see that method).
#         DONE: stop for good and report PARKED (once).
#         """
#         if self.parking_phase == 'TURNING':
#             self.target_speed = 0.2
#             if time.time() - self.parking_phase_started_at > 0.7:
#                 base_turn = self.parking_turn_direction * 320.0                 # was 1 | 390
#                 nudge = 0.0
#                 closest_narrow = min(min_narrow_left, min_narrow_right)

#                 if closest_narrow < PARKING_NUDGE_TRIGGER_DIST:
#                     # Something's close dead-ahead -- push steering AWAY from whichever
#                     # side it's on, on top of the base turn-in direction.

#                     self.get_logger().info(f"=====Something close dead ahead=====")


#                     nudge_direction = 1 if min_narrow_right < min_narrow_left else -1
#                     # Scale harder the closer it gets, same shape as your existing
#                     # _avoidance_turn_magnitude scaling -- not just an on/off nudge.
#                     urgency = 1.0 - (closest_narrow / PARKING_NUDGE_TRIGGER_DIST)        # instead of 100 it was 1
#                     nudge = nudge_direction * PARKING_NUDGE_STRENGTH * urgency

#                 self.target_turn = base_turn + nudge    #             self.target_turn = max(min(base_turn + nudge, TURN_MAX), TURN_MIN)
#                 # Slow down too when something's close, not just steer -- gives the
#                 # correction more time to actually take effect before contact.
#                 if closest_narrow < PARKING_NUDGE_TRIGGER_DIST: 
#                     self.target_speed = 0.15 
#                 #else 0.23         # 0.6 

#                 self.get_logger().info(f"==Target turn {self.target_turn},  ==Target_speed = {self.target_speed}  ==Nudge = {nudge}")

#             if time.time() - self.parking_phase_started_at > PARKING_TURN_DURATION_SEC:
#                 self.parking_phase = 'CENTERING'
#                 self.get_logger().info("Turn into bay complete -- centering in the nearest slot.")


#             # self.target_speed = 0.63                                 #0.63
#             # self.target_turn = self.parking_turn_direction *730     #720

#             # if time.time() - self.parking_phase_started_at > PARKING_TURN_DURATION_SEC:
#             #     self.get_logger().info(f"\n----------current time {self.parking_phase_started_at}")           # CHANGED 
#             #     self.parking_phase = 'CENTERING'
#             #     self.get_logger().info("Turn into bay complete -- centering in the nearest slot.")

#         elif self.parking_phase == 'CENTERING':
#             correction = KP_WALL * (min_right - min_left)
#             correction = max(-MAX_CORRECTION, min(MAX_CORRECTION, correction))
#             self.target_turn = correction
#             self.target_speed = PARKING_CENTER_SPEED
#             # self.target_turn = 0.0

#             if min_front < DESIRED_WALL_DIST:
#                 self.parking_phase = 'DONE'
#                 self.rover_move_manual_mode(0.0, 0.0)
#                 self.get_logger().info(f"Pulled in and centered (front={min_front:.2f}m) -- stopping.")

#         elif self.parking_phase == 'DONE':
#             # self.rover_move_manual_mode(0.0, 0.0)
#             if not self.parked_message_sent:
#                 self.send_server_message("PARKED")
#                 self.parked_message_sent = True
#                 self.get_logger().info("Sent PARKED to server.")
#     # ------------------ Server Communication Helpers ------------------

#     def _next_uid(self):
#         """Advances our own rolling message-ID counter (wraps at 256, matching uint8)."""
#         uid = self.own_uid_counter
#         self.own_uid_counter = (self.own_uid_counter + 1) % 256
#         return uid

#     def extract_building_id(self, raw_text):
#         """
#         Pulls a known building ID (PATIENT_n / HOSPITAL_n / FAKE_HOSPITAL_n) out of
#         a raw string. Handles both a bare "PATIENT_1" and a wrapped "{LOC: PATIENT_1}" style payload.
#         Returns None if nothing recognizable is found.
#         """
#         if not raw_text:
#             return None
#         match = BUILDING_ID_PATTERN.search(raw_text)
#         return match.group(1) if match else None

#     def send_server_message(self, text_msg, ack=0, uid=None):
#         """
#         Sends a message to the Server.
#         - For NEW outgoing data (QR results, PARKED, etc.), leave uid=None: we'll
#           stamp it with our own rolling counter and ack=0.
#         - For an ACK reply to something the server just sent us, pass ack=1 and
#           uid=<the uid we received>, so the server can match it to the right packet.
#         """
#         server_msg = ServerCommunication()
#         server_msg.src = 1                                  # Buggy
#         server_msg.dest = 2                                 # Server
#         server_msg.uid = uid if uid is not None else self._next_uid()
#         server_msg.ack = ack
#         server_msg.msg = text_msg
#         self.publisher_server.publish(server_msg)
#         self.get_logger().info(
#             f"Sent to Server: uid={server_msg.uid} ack={server_msg.ack} msg='{text_msg}'")

#     # ------------------ Callback Implementations ------------------

#     def server_communication_callback(self, message):
#         """
#         Receives coordination commands from the server.

#         Every packet is either:
#         - an ACK from the server (message.ack == 1) confirming something WE sent
#           earlier -- no reply needed, just note it. The one exception is
#           AWAIT_PARKING_GO: after the 3rd/final hospital, the server has no
#           further patient to assign, so its ack IS the signal to go park.
#         - a fresh data packet from the server (message.ack == 0) -- we MUST send
#           back an ack=1 packet with the SAME uid immediately, or after 5 retries
#           the server gives up and ends the run as "Connection Lost". This is
#           also the actual "next destination" message the guide describes --
#           the buggy stays stopped (see STOPPED_MISSION_STATES) until this
#           arrives, then resumes driving toward whatever it names.
#         """
#         if message.dest != 1:
#             return  # If not addressed to the Buggy, then just ignore

#         if message.ack == 1:
#             # This just confirms the server received something we sent.
#             self.get_logger().info(f"Server ACKed our uid={message.uid}")
#             if self.mission_state == 'AWAIT_PARKING_GO':
#                 # Final hospital confirmed and acked -- no more patients left
#                 # for the server to assign, so this ack is what releases us.
#                 self.mission_state = 'MISSION_COMPLETE'
#                 self.get_logger().info("Final delivery acknowledged -- heading for bonus parking.")
#             return

#         # Fresh data from the server: ack it right away, then act on the payload.
#         self.send_server_message("", ack=1, uid=message.uid)
#         self.get_logger().info(f"Received Server Message: '{message.msg}' (mission_state={self.mission_state})")

#         if self.mission_state == 'AWAIT_HOSPITAL_ASSIGNMENT':
#             hospital_id = self.extract_building_id(message.msg)
#             if hospital_id and hospital_id.startswith('HOSPITAL_'):
#                 self.assigned_hospital_id = hospital_id
#                 self.current_hospital_letter = BUILDING_TO_LETTER.get(hospital_id)
#                 self.mission_state = 'SEARCH_HOSPITAL'
#                 self.get_logger().info(
#                     f"Assigned hospital: {hospital_id} -- resuming, following sign '{self.current_hospital_letter}'")
#             else:
#                 self.get_logger().warn(
#                     f"Got a destination message while waiting for a hospital assignment, but couldn't "
#                     f"parse a HOSPITAL_id out of it: raw msg='{message.msg}' -> extracted={hospital_id!r}. "
#                     f"Staying in AWAIT_HOSPITAL_ASSIGNMENT.")

#         elif self.mission_state == 'AWAIT_NEXT_PATIENT':
#             patient_id = self.extract_building_id(message.msg)
#             if patient_id and patient_id.startswith('PATIENT_'):
#                 self.current_patient_id = patient_id
#                 self.current_patient_letter = BUILDING_TO_LETTER.get(patient_id)
#                 self.mission_state = 'SEARCH_PATIENT'
#                 self.get_logger().info(
#                     f"Assigned next patient: {patient_id} -- resuming, following sign '{self.current_patient_letter}'")
#             else:
#                 self.get_logger().warn(
#                     f"Got a destination message while waiting for the next patient, but couldn't parse a "
#                     f"PATIENT_id out of it: raw msg='{message.msg}' -> extracted={patient_id!r}. "
#                     f"Staying in AWAIT_NEXT_PATIENT.")

#         elif self.mission_state == 'MISSION_COMPLETE':
#             # Server's reply to our "PARKED" message is either "OK" or "INVALID"
#             if message.msg == "OK":
#                 self.mission_state = 'PARKED'
#                 self.get_logger().info("Server confirmed parking. Mission fully complete!")
#             elif message.msg == "INVALID":
#                 self.parked_message_sent = False  # allow another PARKED attempt
#                 self.get_logger().warn("Server rejected parking position -- retrying.")

#         else:
#             self.get_logger().warn(
#                 f"Received a destination message but mission_state='{self.mission_state}' wasn't "
#                 f"expecting one -- acked it but ignored the payload '{message.msg}'.")

#     def _current_target_letter(self):
#         """Which lettered sign (A/B/C or X/Y/Z) we care about right now, or None."""
#         if self.mission_state == 'SEARCH_PATIENT':
#             return self.current_patient_letter
#         elif self.mission_state == 'SEARCH_HOSPITAL':
#             return self.current_hospital_letter
#         return None

#     def _handle_building_detection(self, building_id):
#         """
#         Called the instant a QR is decoded
#         """
#         if self.pending_building_id is not None:
#             return

#         if self.mission_state == 'SEARCH_PATIENT':
#             if building_id == self.current_patient_id and building_id not in self.delivered_patients:
#                 self.get_logger().info(
#                     f"Read QR for patient {building_id} -- continuing toward the building before reporting.")
#                 self.pending_building_id = building_id
#                 self.qr_side_trigger_since = None

#         elif self.mission_state == 'SEARCH_HOSPITAL':
#             if building_id == self.assigned_hospital_id:
#                 self.get_logger().info(
#                     f"Read QR for hospital {building_id} -- continuing toward the building before reporting.")
#                 self.pending_building_id = building_id
#                 self.qr_side_trigger_since = None
#             elif building_id.startswith('FAKE_HOSPITAL'):
#                 self.get_logger().warn(f"Ignoring fake hospital {building_id} -- not reporting it.")
#             else:
#                 self.get_logger().warn(
#                     f"Saw {building_id}, but target is {self.assigned_hospital_id} -- continuing.")

#     def _report_pending_building(self):
#         """
#         Actually stops and reports to the server, now that lidar_callback has
#         confirmed we're beside the building (extreme left/right sector close
#         for QR_SIDE_TRIGGER_DURATION_SEC
#         """
#         building_id = self.pending_building_id
#         self.pending_building_id = None

#         if self.mission_state == 'SEARCH_PATIENT':
#             self.get_logger().info(f"Arrived at the building -- reporting patient {building_id} to server.")
#             self.send_server_message(building_id)
#             self.mission_state = 'AWAIT_HOSPITAL_ASSIGNMENT'

#         elif self.mission_state == 'SEARCH_HOSPITAL':
#             self.get_logger().info(f"Arrived at the building -- confirming hospital {building_id} to server.")
#             self.send_server_message(building_id)
#             self.delivered_patients.add(self.current_patient_id)
#             self.current_patient_id = None
#             self.assigned_hospital_id = None
#             self.current_hospital_letter = None

#             if len(self.delivered_patients) >= 1:
#                 self.mission_state = 'AWAIT_PARKING_GO'
#                 self.get_logger().info("All 3 patients delivered! Waiting for final acknowledgement before parking.")
#             else:
#                 self.mission_state = 'AWAIT_NEXT_PATIENT'

#     def qr_detection_callback(self, message):
#         """
#         Parses the raw QR string and hands it to the shared handler above.
#         """
#         raw = message.data
#         self.get_logger().info(f"Heard QR code: {raw}")
#         building_id = self.extract_building_id(raw)
#         if building_id is None:
#             return
#         self._handle_building_detection(building_id)

#     def sign_board_callback(self, message):
#         """
#         We cache the raw frame regardless, then immediately check whether it contains our
#         current target letter -- if so, open the turn window right away via
#         _open_turn_window().
#         """

#         target_letter = self._current_target_letter()
#         if target_letter is None:
#             return  # not currently navigating toward any specific building

#         direction = self._direction_for_letter(message.data, target_letter)
#         if direction is None:
#             return  # this frame didn't include a panel for our target letter

#         self._open_turn_window(direction, target_letter)











# #all functions for floyd warshall algorithm
# # def _distance (self,p1,p2):
# #     """calculate distance between points"""
# #     return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)**0.5

# # def _get_or_create_node (self,node_id):
# #     """
# #     Generic registration: adds node_id to every table if not already
# #     known, returns it unchanged either way. Used identically for both
# #     junction IDs (e.g. 'I3') and building IDs (e.g. 'PATIENT_1') -- once
# #     registered, the rest of the graph treats them the same.
# #     """
# #     if node_id in self.nodes:
# #         return node_id
# #     self.nodes.add(node_id)
# #     self.dist.setdefault(node_id,{})[node_id]=0.0 #distance of node with itself
# #     self.next_node.setdefault(node_id,{})[node_id]=node_id
# #     for other in self.nodes:
# #         if other==node_id:
# #             continue
# #         self.dist[node_id].setdefault(other, float('inf')) #distance of node with all the other nodes not explore
# #         self.dist.setdefault(other, {}).setdefault(node_id, float('inf'))#revrse
# #         self.next_node[node_id].setdefault(other, None)
# #         self.next_node.setdefault(other, {}).setdefault(node_id, None)#reverse
# #     self.get_logger().info(f"Graph: registered new node '{node_id}'")
# #     return node_id



# # def _get_or_create_junction_node(self, xy):  #Identifies which junction robot is at
# #     """
# #     Looks through every already-known junction's stored position; if any
# #     is within JUNCTION_MATCH_RADIUS_M of xy, reuses that node -- this is
# #     what lets a junction be recognized on a revisit REGARDLESS of which
# #     direction you approach it from, since position doesn't care about
# #     facing direction the way a signboard did. 
# #     If no existing junction is close enough, mints a new 'I#' node and
# #     remembers its position for future matching.
# #     """
# #     for node_id, stored_xy in self.junction_positions.items():
# #         if self._distance(xy, stored_xy) <= JUNCTION_MATCH_RADIUS_M:
# #             return node_id
 
# #     self.node_counter += 1
# #     node_id = f"I{self.node_counter}" #update - add I5, I6 automatically
# #     self.junction_positions[node_id] = xy
# #     return self._get_or_create_node(node_id)#create, add entries in dist and next_point table



# # def _record_edge(self, from_node, to_node, cost): #recording cost
# #     """Logs a direct, physically-traveled connection, bidirectionally (roads
# #     are drivable both ways). Newest measurement overwrites any previous
# #     one for the same edge -- simplest reasonable choice given competition
# #     time pressure."""

# #     if from_node is None or to_node is None or from_node == to_node:
# #         return
 
# #     self.edges.setdefault(from_node, {})[to_node] = cost
# #     self.edges.setdefault(to_node, {})[from_node] = cost #reverse - bidirectionality
 
# #     if cost < self.dist.get(from_node, {}).get(to_node, float('inf')):
# #         self.dist[from_node][to_node] = cost
# #         self.next_node[from_node][to_node] = to_node
# #     if cost < self.dist.get(to_node, {}).get(from_node, float('inf')): #reverse-bidirectionality
# #         self.dist[to_node][from_node] = cost
# #         self.next_node[to_node][from_node] = from_node
 
# #     self.graph_dirty = True #new paths have been added, run floyd-warshall again, then graph_direty=False
# #     self.get_logger().info(f"Graph: edge {from_node} <-> {to_node} = {cost:.2f}s")



# # def _confirm_node_transition(self, new_node): #measures whether the robot moved and how measures the travel time
# #     """
# #     Shared logic for both junction crossings and building arrivals: given
# #     the node just arrived at, log an edge from wherever we were, update
# #     position tracking.
# #     """
# #     now = time.time()
 
# #     if self.current_node is None:
# #         self.current_node = new_node
# #         self.last_node_departure_time = now
# #         self.get_logger().info(f"Graph: seeded starting node {self.current_node}")
# #         return
 
# #     if new_node == self.current_node: #flickering condition, maybe camera flickers
# #         self.last_node_departure_time = now #refresh the clock
# #         return
 
# #     if self.last_node_departure_time: #after reaching new destination
# #         elapsed = now - self.last_node_departure_time
# #     else:
# #         elapsed = 0.0
# #     self._record_edge(self.current_node, new_node, elapsed)
# #     self.current_node = new_node
# #     self.last_node_departure_time = now



# # def _confirm_intersection_passage(self): #intersection event
# #     """Call once per debounced blind-window crossing (HOOK 2). Identifies
# #     the junction by current odometry position instead of a signboard --
# #     works regardless of approach direction."""

# #     if self.latest_odom_xy is None:
# #         self.get_logger().warn("Graph: intersection detected but no odom yet -- skipping log.")
# #         return
# #     node_id = self._get_or_create_junction_node(self.latest_odom_xy)
# #     self._confirm_node_transition(node_id)


# # # def parse_qr_location(qr_text):
# # #     qr_text = qr_text.strip()
# # #     if not (qr_text.startswith("{") and qr_text.endswith("}")):
# # #         return None

# # #     content = qr_text[1:-1].strip()
# # #     if ":" not in content:
# # #         return None

# # #     key, value = content.split(":", 1)
# # #     if key.strip().upper() != "LOC":
# # #         return None

# # #     return value.strip()


# # def _confirm_building_arrival(self, building_id):
# #     """Call the moment ANY QR is decoded not just your current
# #     mission target -- so buildings passed incidentally still become
# #     usable graph nodes/shortcuts later. building_id is used directly as
# #     the node ID since QR payloads are exact, unambiguous, and readable
# #     from either side."""
# #     node_id = self._get_or_create_node(building_id)
# #     self._confirm_node_transition(node_id)


 
# # def _floyd_warshall_recompute(self):
# #     """ Full all-pairs shortest-path recompute. Only runs if graph_dirty.
# #     Trigger at your two forced-wait mission states -- free computation
# #     since the buggy is already stationary there. """
    
# #     if not self.graph_dirty:
# #         return
 
# #     node_list = list(self.nodes)
# #     dist = {i: {j: float('inf') for j in node_list} for i in node_list}
# #     next_node = {i: {j: None for j in node_list} for i in node_list}
# #     for i in node_list:
# #         dist[i][i] = 0.0
# #         next_node[i][i] = i
# #     for i, neighbors in self.edges.items():
# #         for j, cost in neighbors.items():
# #             if cost < dist[i][j]:
# #                 dist[i][j] = cost
# #                 next_node[i][j] = j
 
# #     for k in node_list:
# #         for i in node_list:
# #             if dist[i][k] == float('inf'):
# #                 continue
# #             for j in node_list:
# #                 through_k = dist[i][k] + dist[k][j]
# #                 if through_k < dist[i][j]:
# #                     dist[i][j] = through_k
# #                     next_node[i][j] = next_node[i][k]
 
# #     self.dist = dist
# #     self.next_node = next_node
# #     self.graph_dirty = False
# #     self.get_logger().info(f"Graph: Floyd-Warshall recompute done ({len(node_list)} nodes).")
 











# def main(args=None):
#     rclpy.init(args=args)
#     node = LineFollower()
#     try:
#         rclpy.spin(node)
#     except KeyboardInterrupt:
#         pass
#     finally:
#         node.destroy_node()
#         rclpy.shutdown()

# if __name__ == '__main__':
#     main()


# # Copyright 2024-2026 NXP
# # Copyright 2016 Open Source Robotics Foundation, Inc.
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

# import rclpy
# from rclpy.node import Node
# from rclpy.qos import qos_profile_sensor_data
# import time
# import re
# import math
# from collections import deque
# from sensor_msgs.msg import Joy, LaserScan
# from std_msgs.msg import String, Bool
# from nav_msgs.msg import Odometry
# from synapse_msgs.msg import EdgeVectors, ServerCommunication

# QOS_PROFILE_DEFAULT = 10
# PI = math.pi

# # Control bounds
# SPEED_MIN = 0.0
# SPEED_MAX = 1.0
# TURN_MIN = -1.0
# TURN_MAX = 1.0

# # ------------------ Mission Constants ------------------
# # Sign board letter <-> building ID, straight from the README's "Sign to Building Map" table.
# LETTER_TO_BUILDING = {
#     'A': 'PATIENT_1', 'B': 'PATIENT_2', 'C': 'PATIENT_3',
#     'X': 'HOSPITAL_1', 'Y': 'HOSPITAL_2', 'Z': 'HOSPITAL_3',
# }
# BUILDING_TO_LETTER = {v: k for k, v in LETTER_TO_BUILDING.items()}

# # Regex to pull a known building ID out of a raw QR/server string, in case it
# # arrives wrapped like "{LOC: PATIENT_1}" instead of a bare "PATIENT_1".
# BUILDING_ID_PATTERN = re.compile(r'(FAKE_HOSPITAL_\d|HOSPITAL_\d|PATIENT_\d)')

# # ------------------ Bonus Parking Maneuver (vision-based) ------------------
# # Replaces the earlier LIDAR cone-gap-detection design entirely. Now driven
# # by /cone_vectors (see edge_vectors_publisher's parallel orange-detection
# # pass) -- once two cone clusters are seen with enough separation between
# # them, the buggy commits to a smooth turn into that gap, drives forward a
# # fixed distance, and stops.
# #
# # Minimum pixel distance between the two detected cone clusters' centroids to
# # trust this as a real entrance gap (not one cone's contour split in two, or
# # stray orange noise). Tune by watching /debug_images/cone_vector_image --
# # check the on-screen pixel gap between the two magenta cluster lines right
# # when you want the maneuver to trigger.
# MIN_CONE_SEPARATION_PX = 60.0
# # How long (s) to hold the turn into the bay. Same fixed-duration-turn idea
# # as the obstacle-avoidance state machine below, just aimed at the gap
# # instead of around an obstacle. ~1 second at PARKING_TURN_MAGNITUDE should
# # be in the neighborhood of a 90 degree turn -- tune both together.
# PARKING_TURN_DURATION_SEC = 1.05
# # Steering magnitude while turning in -- deliberately firm/decisive, this is
# # a committed maneuver, not a gentle correction.
# PARKING_TURN_MAGNITUDE = 0.7
# # Speed while turning into and driving through the bay entrance --
# # deliberately slow, this is a precision maneuver, not a cruise.
# PARKING_CENTER_SPEED = 0.2
# # How long (s) to keep driving straight after completing the turn, before
# # stopping for good and reporting PARKED.
# PARKING_FORWARD_DURATION_SEC = 1.0

# # How many pixels to offset target_center_x by, in edge_vectors_callback,
# # while a sign-directed turn window is open.
# TURN_NUDGE_PIXELS = 130.0

# PRE_TURN_ADVANCE_SEC = 0.0

# # ------------------ Lane-Width Estimation ------------------
# # We keep a short rolling history of measurements and
# # use whichever value the width has actually SAT AT for the longest --
# # a brief blip stays a small minority in the window and gets outvoted.

# # How far back (in seconds) to remember width measurements.
# LANE_WIDTH_HISTORY_WINDOW_SEC = 4.0
# # Smaller = stricter grouping (more sensitive to small genuine changes); larger = more tolerant
# # of noise, but slower to notice a real width change (e.g. perspective shift).
# LANE_WIDTH_BIN_PX = 8.0

# LANE_WIDTH_HISTORY_MAXLEN = 400


# FRONT_HALF_ANGLE = math.radians(20)
# SIDE_HALF_ANGLE = math.radians(70)
# OBSTACLE_TRIGGER_DIST = 0.6
# CLEAR_DIST = 1.0

# AVOIDANCE_ANGULAR_SPEED_MAX = 0.9
# AVOIDANCE_ANGULAR_SPEED_MIN = 0.35

# AVOIDANCE_MAX_DURATION_SEC = 1.5
# AVOIDANCE_OVERTIME_ANGULAR_SPEED = 0.2

# RECOVERY_RAMP_TICKS = 5

# # How much of the camera's own lane-centering signal to blend into the LIDAR
# # avoidance turn. Previously, avoidance ran fully open-loop -- pure LIDAR
# # gap-direction, completely blind to where the actual track edges were --
# # which risks driving off a narrow path while dodging something in the
# # middle of it. 0.0 = pure LIDAR avoidance (old behavior); higher pulls
# # harder back toward track center while still avoiding.
# AVOIDANCE_CAMERA_BLEND_WEIGHT = 0.2

# # ------------------ QR Arrival Detection (side-facing, duration-gated) ------------------
# # Angular band (radians from straight ahead) considered "extreme side" --
# # distinct from SIDE_HALF_ANGLE above, which is used for general obstacle
# # avoidance. This is deliberately close to perpendicular (near 90 degrees),
# # since that's where something directly beside the buggy registers.
# EXTREME_SIDE_ANGLE_MIN = math.radians(80)
# EXTREME_SIDE_ANGLE_MAX = math.radians(100)

# # Distance (m) on the extreme side sector below which we consider "there's a
# # building right beside us". Tune based on how far your QR boards sit from
# # the road centerline.
# QR_SIDE_TRIGGER_DIST = 2.5
# # How long (s) that closeness has to hold CONTINUOUSLY before we trust it and
# # actually stop+report -- filters out a single noisy/glancing reading.
# QR_SIDE_TRIGGER_DURATION_SEC = 2.4



# # ------------------ Protocol-Driven Stopping ------------------
# # Mission states where the buggy sits completely still because it's waiting
# # on a specific message from the server.
# STOPPED_MISSION_STATES = {
#     'AWAIT_HOSPITAL_ASSIGNMENT',  # just reported a patient -- waiting for the hospital name
#     'AWAIT_NEXT_PATIENT',         # just confirmed a hospital -- waiting for the next patient name
#     'AWAIT_PARKING_GO',           # just confirmed the 3rd/final hospital -- waiting for its ack before parking
#     'PARKED',                     # server confirmed we're parked correctly -- mission over
# }

# # CONFIGURATION:
# # The buggy is driven in manual mode by publishing standard controller Joy messages to /cerebri/in/joy.
# # The layout is: msg.axes = [0.0, speed, 0.0, turn]
# # - speed: positive for forward, negative for reverse. Range: [-1.0, 1.0]
# # - turn: positive for left steer, negative for right steer. Range: [-1.0, 1.0]
# # msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1] (Keep buttons set to this pattern for manual override mode)

# class LineFollower(Node):
#     """
#     Core controller Node for the B3RB buggy.
#     By default, it publishes a safe drive-straight command on a timer loop.
#     Implement logic inside the callbacks to steer, dodge obstacles, detect destinations,
#     communicate with the server, and park.
#     """
#     def __init__(self):
#         super().__init__('line_follower')

#         # ------------------ Subscriptions ------------------
        
#         # 1. Lane Edge Vectors (from edge_vectors_publisher)
#         self.subscription_vectors = self.create_subscription(
#             EdgeVectors,
#             '/edge_vectors',
#             self.edge_vectors_callback,
#             QOS_PROFILE_DEFAULT)



#         self.subscription_vectors = self.create_subscription(
#                     Odometry,
#                      '/cerebri/out/odometry',
#                     self.odom_callback,
#                     QOS_PROFILE_DEFAULT)

#         # 1b. Orange Cone Vectors (from edge_vectors_publisher's parallel
#         # cone-detection pass) -- only acted on once MISSION_COMPLETE, see
#         # cone_vectors_callback.
#         self.subscription_cone_vectors = self.create_subscription(
#             EdgeVectors,
#             '/cone_vectors',
#             self.cone_vectors_callback,
#             QOS_PROFILE_DEFAULT)

#         # 2. LIDAR Obstacle Scanner
#         self.subscription_lidar = self.create_subscription(
#             LaserScan,
#             '/scan',
#             self.lidar_callback,
#             QOS_PROFILE_DEFAULT)

#         # 3. Server Communication Feedback Loop
#         self.subscription_server = self.create_subscription(
#             ServerCommunication,
#             '/ServerCommunication',
#             self.server_communication_callback,
#             QOS_PROFILE_DEFAULT)

#         # 4. QR Code Detections (from qr_detector)
#         self.subscription_qr = self.create_subscription(
#             String,
#             '/qr_detection',
#             self.qr_detection_callback,
#             QOS_PROFILE_DEFAULT)

#         # 5. Sign Board Detections (from object_recognizer)
#         self.subscription_signs = self.create_subscription(
#             String,
#             '/sign_board_detection',
#             self.sign_board_callback,
#             QOS_PROFILE_DEFAULT)
        
#         # ------------------ Publishers ------------------
        
#         # Publisher to drive/steer the buggy
#         self.publisher_joy = self.create_publisher(
#             Joy,
#             '/cerebri/in/joy',
#             QOS_PROFILE_DEFAULT)

#         # Publisher to send messages to the Server
#         self.publisher_server = self.create_publisher(
#             ServerCommunication,
#             '/ServerCommunication',
#             QOS_PROFILE_DEFAULT)

#         # ------------------ State Variables & Timer ------------------
        
#         # Default controls: drive straight slowly
#         self.target_speed = 1.0
#         self.target_turn = 0.0
#         self.destination_directions={}
#         self.junction_direction=0.0
#         self.avoidance_started_at = 0.0
#         self.recovery_ticks_left = 0
#         self.recovery_start_turn = 0.0 


#         # State variables
#         self.obstacle_detected = False
#         self.avoidance_turn = 0.0

#         # Lidar avoidance state machine
#         self.lidar_state = 'FORWARD'
#         self.turn_direction = 1     # +1 = steer left, -1 = steer right
#         self.follow_side = -1       # which side (+1 left / -1 right) to wall-follow

#         # ------------------ PID Lane-Centering State ------------------
#         self.last_time = None       # WAIT to start the clock until the first vector message arrives
#         self.prev_error = 0.0
#         self.integral_error = 0.0
#         self.assumed_lane_width = 400.0
#         self.lane_width_history = deque(maxlen=LANE_WIDTH_HISTORY_MAXLEN)  # (timestamp, width) samples
#         self.no_vector_since = None  # timestamp of when vector_count last dropped to 0

#         self.camera_turn = 0.0
#         self.camera_turn_reliable = False  # False while blind/guessing (vector_count == 0)



   
#         # PID constants
#         self.Kp = 0.005
#         self.Ki = 0.0
#         self.Kd = 0.001

#         # ------------------ Mission State Machine ------------------
#         self.mission_state = 'SEARCH_PATIENT'

#         self.delivered_patients = set()
        
#         self.current_patient_letter = 'A'
#         self.current_patient_id = 'PATIENT_1'  

#         self.current_hospital_letter = None
#         self.assigned_hospital_id = None

#         # Rolling message-ID counter for OUR side of the protocol (0-255, wraps).
#         # The server keeps its own independent counter
#         self.own_uid_counter = 0

#         # Set the instant a matching QR is decoded, cleared once we've
#         # actually arrived and reported it.
#         self.pending_building_id = None
#         # Timestamp of when the extreme-side closeness condition started
#         # continuously holding true; None whenever it isn't currently true.
#         # See QR_SIDE_TRIGGER_DIST / QR_SIDE_TRIGGER_DURATION_SEC.
#         self.qr_side_trigger_since = None

#         # ------------------ Sign-Directed Turning State ------------------
#         self.state_direction = 0.0  # +1.0 = swing left, -1.0 = swing right, 0.0 = go straight

#         # Bonus parking task.
#         self.parked_message_sent = False
#         self.parking_phase = None          # None -> 'TURNING' -> 'ENTERING' -> 'DONE'
#         self.parking_turn_direction = 1.0  # +1.0 = turn left, -1.0 = turn right; decided by cone_vectors_callback
#         self.parking_phase_started_at = 0.0

#         # Timer to publish drive commands at 10Hz
#         self.control_timer = self.create_timer(0.1, self.publish_drive_commands)



#         #for floyd warshall algorithm
#         self.node_counter = 0 #counter for unique junction names
#         self.nodes = set() 
#         self.junction_positions = {}        # {'I1': (x, y)}
#         self.edges = {}
#         self.dist = {}
#         self.next_node = {}
#         self.current_node = None
#         self.graph_dirty = False
#         self.last_node_departure_time = None
#         self.locked_junction_xy = None      # captured ONCE per blind-window, see hook below
#         self.latest_odom_xy = None
#         self.active_path = None
#         self.active_path_index = 0

#         self.get_logger().info("Line Follower controller initialized")

#     def odom_callback(self, message):
#         x = message.pose.pose.position.x
#         y = message.pose.pose.position.y
#         # do whatever you need with position here
#         self.get_logger().info(str(x))
#         self.get_logger().info(str(y))

#     def publish_drive_commands(self): # Timer callback for joystick commands
#         msg = Joy() # Initialize Joy message
#         msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1] # Set manual override array

#         # Highest priority: the parking maneuver, once triggered, drives itself
#         # entirely from here (time-based -- see _handle_parking) rather than
#         # from any particular sensor callback, since it needs to keep running
#         # every control tick regardless of whether a new cone_vectors message
#         # has arrived.
#         if self.parking_phase is not None:
#             self._handle_parking()
#             clamped_turn = max(min(self.target_turn, TURN_MAX), TURN_MIN)
#             msg.axes = [0.0, self.target_speed, 0.0, clamped_turn]
#             self.publisher_joy.publish(msg)
#             return

#         # Next priority: while parked, or while sitting still waiting on the server's next message, stay put
#         if self.mission_state in STOPPED_MISSION_STATES:
#             msg.axes = [0.0, 0.0, 0.0, 0.0]
#             self.publisher_joy.publish(msg)
#             return

#         clamped_turn = max(min(self.target_turn, TURN_MAX), TURN_MIN)
#         msg.axes = [0.0, self.target_speed, 0.0, clamped_turn]

#         self.publisher_joy.publish(msg) # Publish to Cerebri

#     def rover_move_manual_mode(self, speed, turn):
#         """Helper to immediately set control speed and steering angle."""
#         self.target_speed = float(max(min(speed, SPEED_MAX), -SPEED_MAX))
#         self.target_turn = float(max(min(turn, TURN_MAX), -TURN_MAX))

#     # ------------------ Callback Implementations ------------------

#     def _open_turn_window(self, direction, target_letter):
#         """
#         Called the moment a sign board matching our current target is seen.
#         Sets state_direction
#         """
#         if direction == 'UP':
#             direction = 'STRAIGHT'

#         if direction == 'LEFT':
#             self.state_direction = 1.0
#         elif direction == 'RIGHT':
#             self.state_direction = -1.0
#         elif direction == 'STRAIGHT':
#             self.state_direction = 0.0
#         else:
#             return

#         if target_letter is not None:
#             self.destination_directions[target_letter] = self.state_direction

#         self.get_logger().info(f"{self.destination_directions}")


#     def _direction_for_letter(self, combined_detections, target_letter):
#         """
#         Picks the direction for one letter out of object_recognizer's
#         comma-joined multi-panel string (e.g. "A_left,B_up,C_left" ->
#         "LEFT" for target_letter='A')
#         """
#         if not combined_detections or not target_letter:
#             return None
#         for pair in combined_detections.split(','):
#             parts = pair.split('_', 1)
#             if len(parts) != 2:
#                 continue
#             letter, direction = parts
#             if letter.strip().upper() == target_letter.upper():
#                 return direction.strip().upper()
#         return None

#     def _update_assumed_lane_width(self, measured_width):
#         """
#         Updates self.assumed_lane_width from a fresh two-line measurement,
#         using recent history instead of trusting the single new sample
#         outright
#         Method: bucket every measurement from the last
#         LANE_WIDTH_HISTORY_WINDOW_SEC seconds into bins LANE_WIDTH_BIN_PX
#         pixels wide, find the bin with the most samples (the width the
#         buggy has actually been reading for the longest -- a brief
#         obstacle-caused blip stays a small minority and loses), then average
#         the raw (unbucketed) values inside just that winning bin. The mode
#         picks out the stable plateau; averaging within it smooths ordinary
#         frame-to-frame jitter without being dragged by the blip.
#         """
#         now = time.time()
#         self.lane_width_history.append((now, measured_width))

#         # Drop anything older than the history window.
#         cutoff = now - LANE_WIDTH_HISTORY_WINDOW_SEC
#         while self.lane_width_history and self.lane_width_history[0][0] < cutoff:
#             self.lane_width_history.popleft()

#         # Group recent samples into bins and track the raw values in each.
#         bins = {}
#         for _, width in self.lane_width_history:
#             bin_key = round(width / LANE_WIDTH_BIN_PX)
#             bins.setdefault(bin_key, []).append(width)

#         # Pick the most-populated bin (the longest-held width) and average
#         # just its raw values for a precise, de-jittered estimate.
#         mode_bin_values = max(bins.values(), key=len)
#         self.assumed_lane_width = sum(mode_bin_values) / len(mode_bin_values)

#     def edge_vectors_callback(self, message):
#         """
#         Receives lane boundary vectors and computes steering via a PID
#         controller
#         """
#         self.camera_turn_reliable = message.vector_count > 0

#         image_center_x = message.image_width / 2.0
#         target_center_x = image_center_x
#         if message.vector_count == 2:
#             center_left = (message.vector_1[0].x + message.vector_1[1].x) / 2.0
#             center_right = (message.vector_2[0].x + message.vector_2[1].x) / 2.0

#             target_center_x = (center_left + center_right) / 2.0

#             self._update_assumed_lane_width(abs(center_right - center_left))
#             self.no_vector_since = None  # lines visible again -- next loss gets a fresh advance phase

#         elif message.vector_count == 1:
#             # 1. Figure out which point is top and which is bottom
#             if message.vector_1[0].y > message.vector_1[1].y:
#                 bottom_x = message.vector_1[0].x
#                 top_x = message.vector_1[1].x
#             else:
#                 bottom_x = message.vector_1[1].x
#                 top_x = message.vector_1[0].x

#             # Use the middle of the line for "lookahead" centering
#             center_x = (bottom_x + top_x) / 2.0

#             # 2. Check the lean of the line to perfectly identify it
#             if top_x > bottom_x:
#                 # The line leans right, so it MUST be the LEFT boundary
#                 target_center_x = center_x + (self.assumed_lane_width / 2.0)
#             else:
#                 # The line leans left, so it MUST be the RIGHT boundary
#                 target_center_x = center_x - (self.assumed_lane_width / 2.0)

#             self.no_vector_since = None  # at least one line visible -- not blind

#         else:
#             # ------------------ Sign-directed turn window ------------------
#             current_time = time.time()
#             if self.no_vector_since is None:
#                 self.no_vector_since = current_time  # just went blind -- start the advance clock
#             time_blind = current_time - self.no_vector_since

#             target_letter = self._current_target_letter()
#             junction_direction = self.destination_directions.get(target_letter)

#             if junction_direction is not None and time_blind >= PRE_TURN_ADVANCE_SEC:
#                 self.junction_direction = junction_direction
#                 target_center_x = image_center_x - (junction_direction * TURN_NUDGE_PIXELS) # Yank the target point sideways in your prioritized turn direction to force a hard swing

#         error = image_center_x - target_center_x

#         # 2. Calculate Time Delta (dt)
#         current_time = self.get_clock().now()

#         # Prevent huge time delta on the very first frame
#         if self.last_time is None:
#             dt = 0.1  # Assume 0.1 seconds passed for the first frame
#         else:
#             dt_duration = current_time - self.last_time
#             dt = dt_duration.nanoseconds / 1e9  # Convert nanoseconds to seconds

#         if dt <= 0.0:
#             dt = 0.01  # Prevent division by zero on the very first frame

#         p_term = self.Kp * error

#         self.integral_error += (error * dt)

#         max_integral = 5000.0
#         self.integral_error = max(min(self.integral_error, max_integral), -max_integral)

#         i_term = self.Ki * self.integral_error

#         derivative = (error - self.prev_error) / dt
#         d_term = self.Kd * derivative

#         raw_steering = p_term + i_term + d_term

#         # --- UPDATE STATES AND APPLY ---
#         # Save current state for the next frame
#         self.prev_error = error
#         self.last_time = current_time

#         # Apply limits bounds [-1.0, 1.0] and store the PID's own opinion.
#         self.camera_turn = float(max(min(raw_steering, TURN_MAX), TURN_MIN))

#         if self.lidar_state == 'FORWARD':
#             self.target_turn = self.camera_turn


#     def lidar_callback(self, message):
#         min_front = float('inf')
#         min_left = float('inf')
#         min_right = float('inf')
#         min_extreme_left = float('inf')
#         min_extreme_right = float('inf')
#         angle = message.angle_min

#         for r in message.ranges:
#             if message.range_min < r < message.range_max:
#                 if -FRONT_HALF_ANGLE <= angle <= FRONT_HALF_ANGLE:
#                     min_front = min(min_front, r)
#                 elif FRONT_HALF_ANGLE < angle <= SIDE_HALF_ANGLE:
#                     min_left = min(min_left, r)
#                 elif -SIDE_HALF_ANGLE <= angle < -FRONT_HALF_ANGLE:
#                     min_right = min(min_right, r)

#                 if EXTREME_SIDE_ANGLE_MIN <= angle <= EXTREME_SIDE_ANGLE_MAX:
#                     min_extreme_left = min(min_extreme_left, r)
#                 elif -EXTREME_SIDE_ANGLE_MAX <= angle <= -EXTREME_SIDE_ANGLE_MIN:
#                     min_extreme_right = min(min_extreme_right, r)
#             angle += message.angle_increment

#         # ------------------ Bonus Parking Maneuver ------------------
#         # Triggering is now vision-based (see cone_vectors_callback) --
#         # lidar_callback's only job here is to get out of the way once the
#         # maneuver is underway, so its obstacle-avoidance logic below can't
#         # mistake the entrance cones for something to dodge and fight the
#         # turn _handle_parking() is executing (driven from
#         # publish_drive_commands, not from here).
#         if self.parking_phase is not None:
#             return

#         # ------------------ QR-Read, Not-Yet-Arrived Buildings ------------------
#         if self.pending_building_id is not None:
#             side_close = min(min_extreme_left, min_extreme_right) < QR_SIDE_TRIGGER_DIST
#             if side_close:
#                 if self.qr_side_trigger_since is None:
#                     self.qr_side_trigger_since = time.time()
#                 elif time.time() - self.qr_side_trigger_since >= QR_SIDE_TRIGGER_DURATION_SEC:
#                     self._report_pending_building()
#                     self.qr_side_trigger_since = None
#                     return
#             else:
#                 self.qr_side_trigger_since = None  # lost the reading -- must hold steady again from scratch

#         # ------------------ Obstacle Avoidance (front/side sectors) ------------------
#         # Uses FRONT_HALF_ANGLE/SIDE_HALF_ANGLE (the (20,70) sectors) and runs
#         # throughout the path -- EXCEPT while we're actively approaching a
#         # building whose QR we've already read (pending_building_id set). In
#         # that window, only the extreme (80,100) side sectors above are
#         # "active" (via the QR-Read check just above), since the building
#         # itself would otherwise trip this front-sector logic and the buggy
#         # would try to swerve away from its own destination. This block does
#         # nothing while pending_building_id is set; it picks back up exactly
#         # where it left off (lidar_state is untouched, not reset) the moment
#         # pending_building_id clears -- i.e. once the buggy reports and the
#         # server sends it on its way again.
#         if self.pending_building_id is None:
#             if min_front < OBSTACLE_TRIGGER_DIST:
#                 if self.lidar_state != 'AVOIDING':
#                     self.turn_direction = 1 if min_left > min_right else -1
#                     self.follow_side = -self.turn_direction
#                     self.avoidance_started_at = time.time()
#                     self.get_logger().info(
#                         f"Obstacle at {min_front:.2f}m, steering "
#                         f"{'left' if self.turn_direction > 0 else 'right'}")

#                 self.lidar_state = 'AVOIDING'
#                 self.obstacle_detected = True

#                 elapsed = time.time() - self.avoidance_started_at
#                 if elapsed > AVOIDANCE_MAX_DURATION_SEC:

#                     turn_mag = AVOIDANCE_OVERTIME_ANGULAR_SPEED
#                 else:
#                     turn_mag = self._avoidance_turn_magnitude(min_front)

#                 camera_bias = self.camera_turn if self.camera_turn_reliable else 0.0
#                 blended_turn = (self.turn_direction * turn_mag) + (AVOIDANCE_CAMERA_BLEND_WEIGHT * camera_bias)
#                 self.target_turn = max(min(blended_turn, TURN_MAX), TURN_MIN)
#                 self.target_speed = SPEED_MAX * 0.5
#                 return


#             if self.lidar_state == 'AVOIDING':
#                 if min_front > CLEAR_DIST:
#                     self.lidar_state = 'RECOVERING'
#                     self.recovery_ticks_left = RECOVERY_RAMP_TICKS
#                     self.recovery_start_turn = self.turn_direction * self._avoidance_turn_magnitude(min_front)
#                     self.get_logger().info("Front clear -- ramping turn back to camera control.")
#                 else:
#                     elapsed = time.time() - self.avoidance_started_at
#                     turn_mag = (AVOIDANCE_OVERTIME_ANGULAR_SPEED
#                                 if elapsed > AVOIDANCE_MAX_DURATION_SEC
#                                 else self._avoidance_turn_magnitude(min_front))
#                     camera_bias = self.camera_turn if self.camera_turn_reliable else 0.0
#                     blended_turn = (self.turn_direction * turn_mag) + (AVOIDANCE_CAMERA_BLEND_WEIGHT * camera_bias)
#                     self.target_turn = max(min(blended_turn, TURN_MAX), TURN_MIN)
#                     self.target_speed = SPEED_MAX * 0.5


#             elif self.lidar_state == 'RECOVERING':
#                 frac = self.recovery_ticks_left / RECOVERY_RAMP_TICKS
#                 camera_bias = self.camera_turn if self.camera_turn_reliable else 0.0
#                 # Cross-fade from the avoidance turn toward full camera control,
#                 # rather than decaying toward zero and then snapping to the
#                 # camera the instant FORWARD resumes -- zero turn isn't
#                 # necessarily "safe" if the lane is curving right as we exit.
#                 blended_turn = (self.recovery_start_turn * frac) + (camera_bias * (1.0 - frac))
#                 self.target_turn = max(min(blended_turn, TURN_MAX), TURN_MIN)
#                 self.target_speed = SPEED_MAX * 0.5
#                 self.recovery_ticks_left -= 1

#                 if self.recovery_ticks_left <= 0:
#                     self.lidar_state = 'FORWARD'
#                     self.obstacle_detected = False
#                     self.avoidance_turn = 0.0
#                     self.target_speed = SPEED_MAX
#                     self.get_logger().info("Recovery ramp complete -- handing control back to camera (FORWARD).")

#     def _avoidance_turn_magnitude(self, min_front):
#         """
#         Scales the avoidance turn between AVOIDANCE_ANGULAR_SPEED_MIN and
#         AVOIDANCE_ANGULAR_SPEED_MAX based on how close the obstacle still is.
#         min_front near OBSTACLE_TRIGGER_DIST (just triggered, most urgent) ->
#         near MAX. min_front near CLEAR_DIST (about to exit) -> near MIN.
#         This is what stops the buggy from holding a near-max turn for the
#         entire time it's skirting a wide obstacle.
#         """
#         span = CLEAR_DIST - OBSTACLE_TRIGGER_DIST
#         if span <= 0:
#             return AVOIDANCE_ANGULAR_SPEED_MAX
#         frac = (CLEAR_DIST - min_front) / span
#         frac = max(0.0, min(1.0, frac))
#         return AVOIDANCE_ANGULAR_SPEED_MIN + frac * (AVOIDANCE_ANGULAR_SPEED_MAX - AVOIDANCE_ANGULAR_SPEED_MIN)

#     def cone_vectors_callback(self, message):
#         """
#         Receives detected orange cone clusters from edge_vectors_publisher's
#         parallel cone-detection pass (see that file's Orange Cone Detection
#         section). This is the sole trigger for the parking maneuver now --
#         replaces the earlier LIDAR-based entrance detection entirely.

#         Only acts once we've actually reached the point of needing to park
#         (MISSION_COMPLETE) and aren't already mid-maneuver. Requires BOTH
#         cone clusters to be visible (vector_count == 2) with enough
#         separation between their centroids to trust it as a real gap, not
#         one cone's contour fragmented into two pieces.
#         """
#         if self.mission_state != 'MISSION_COMPLETE' or self.parking_phase is not None:
#             return
#         if message.vector_count < 2:
#             return

#         cx1 = (message.vector_1[0].x + message.vector_1[1].x) / 2.0
#         cx2 = (message.vector_2[0].x + message.vector_2[1].x) / 2.0
#         separation = abs(cx2 - cx1)

#         if separation < MIN_CONE_SEPARATION_PX:
#             return  # too close together to trust as a real gap

#         # Turn toward whichever side the gap's center actually sits on in
#         # the frame, so the turn carries the buggy into the middle of the
#         # two cones rather than a fixed blind direction.
#         gap_center_x = (cx1 + cx2) / 2.0
#         image_center_x = message.image_width / 2.0
#         self.parking_turn_direction = 1.0 if gap_center_x < image_center_x else -1.0

#         self.parking_phase = 'TURNING'
#         self.parking_phase_started_at = time.time()
#         self.get_logger().info(
#             f"Parking bay cone gap detected (separation={separation:.0f}px) -- turning "
#             f"{'left' if self.parking_turn_direction > 0 else 'right'} into it.")

#     def _handle_parking(self):
#         """
#         Bonus parking maneuver -- called from publish_drive_commands every
#         control tick while self.parking_phase is not None (see
#         cone_vectors_callback for the trigger). Purely time-based from here
#         on; no further sensor input needed once committed.

#         TURNING: hold a firm, fixed-duration turn toward the gap.
#         ENTERING: drive straight forward for a fixed duration to clear the
#           entrance and get inside the bay.
#         DONE: stop for good and report PARKED (once).
#         """
#         if self.parking_phase == 'TURNING':
#             self.target_speed = PARKING_CENTER_SPEED
#             self.target_turn = self.parking_turn_direction * PARKING_TURN_MAGNITUDE

#             if time.time() - self.parking_phase_started_at > PARKING_TURN_DURATION_SEC:
#                 self.parking_phase = 'ENTERING'
#                 self.parking_phase_started_at = time.time()
#                 self.get_logger().info("Turn into bay complete -- entering.")

#         elif self.parking_phase == 'ENTERING':
#             self.target_speed = PARKING_CENTER_SPEED
#             self.target_turn = 0.0

#             if time.time() - self.parking_phase_started_at > PARKING_FORWARD_DURATION_SEC:
#                 self.parking_phase = 'DONE'
#                 self.rover_move_manual_mode(0.0, 0.0)
#                 self.get_logger().info("Forward entry complete -- stopping to park.")

#         elif self.parking_phase == 'DONE':
#             self.rover_move_manual_mode(0.0, 0.0)
#             if not self.parked_message_sent:
#                 self.send_server_message("PARKED")
#                 self.parked_message_sent = True
#                 self.get_logger().info("Sent PARKED to server.")

#     # ------------------ Server Communication Helpers ------------------

#     def _next_uid(self):
#         """Advances our own rolling message-ID counter (wraps at 256, matching uint8)."""
#         uid = self.own_uid_counter
#         self.own_uid_counter = (self.own_uid_counter + 1) % 256
#         return uid

#     def extract_building_id(self, raw_text):
#         """
#         Pulls a known building ID (PATIENT_n / HOSPITAL_n / FAKE_HOSPITAL_n) out of
#         a raw string. Handles both a bare "PATIENT_1" and a wrapped "{LOC: PATIENT_1}" style payload.
#         Returns None if nothing recognizable is found.
#         """
#         if not raw_text:
#             return None
#         match = BUILDING_ID_PATTERN.search(raw_text)
#         return match.group(1) if match else None

#     def send_server_message(self, text_msg, ack=0, uid=None):
#         """
#         Sends a message to the Server.
#         - For NEW outgoing data (QR results, PARKED, etc.), leave uid=None: we'll
#           stamp it with our own rolling counter and ack=0.
#         - For an ACK reply to something the server just sent us, pass ack=1 and
#           uid=<the uid we received>, so the server can match it to the right packet.
#         """
#         server_msg = ServerCommunication()
#         server_msg.src = 1                                  # Buggy
#         server_msg.dest = 2                                 # Server
#         server_msg.uid = uid if uid is not None else self._next_uid()
#         server_msg.ack = ack
#         server_msg.msg = text_msg
#         self.publisher_server.publish(server_msg)
#         self.get_logger().info(
#             f"Sent to Server: uid={server_msg.uid} ack={server_msg.ack} msg='{text_msg}'")

#     # ------------------ Callback Implementations ------------------

#     def server_communication_callback(self, message):
#         """
#         Receives coordination commands from the server.

#         Every packet is either:
#         - an ACK from the server (message.ack == 1) confirming something WE sent
#           earlier -- no reply needed, just note it. The one exception is
#           AWAIT_PARKING_GO: after the 3rd/final hospital, the server has no
#           further patient to assign, so its ack IS the signal to go park.
#         - a fresh data packet from the server (message.ack == 0) -- we MUST send
#           back an ack=1 packet with the SAME uid immediately, or after 5 retries
#           the server gives up and ends the run as "Connection Lost". This is
#           also the actual "next destination" message the guide describes --
#           the buggy stays stopped (see STOPPED_MISSION_STATES) until this
#           arrives, then resumes driving toward whatever it names.
#         """
#         if message.dest != 1:
#             return  # If not addressed to the Buggy, then just ignore

#         if message.ack == 1:
#             # This just confirms the server received something we sent.
#             self.get_logger().info(f"Server ACKed our uid={message.uid}")
#             if self.mission_state == 'AWAIT_PARKING_GO':
#                 # Final hospital confirmed and acked -- no more patients left
#                 # for the server to assign, so this ack is what releases us.
#                 self.mission_state = 'MISSION_COMPLETE'
#                 self.get_logger().info("Final delivery acknowledged -- heading for bonus parking.")
#             return

#         # Fresh data from the server: ack it right away, then act on the payload.
#         self.send_server_message("", ack=1, uid=message.uid)
#         self.get_logger().info(f"Received Server Message: '{message.msg}' (mission_state={self.mission_state})")

#         if self.mission_state == 'AWAIT_HOSPITAL_ASSIGNMENT':
#             hospital_id = self.extract_building_id(message.msg)
#             if hospital_id and hospital_id.startswith('HOSPITAL_'):
#                 self.assigned_hospital_id = hospital_id
#                 self.current_hospital_letter = BUILDING_TO_LETTER.get(hospital_id)
#                 self.mission_state = 'SEARCH_HOSPITAL'
#                 self.get_logger().info(
#                     f"Assigned hospital: {hospital_id} -- resuming, following sign '{self.current_hospital_letter}'")
#             else:
#                 self.get_logger().warn(
#                     f"Got a destination message while waiting for a hospital assignment, but couldn't "
#                     f"parse a HOSPITAL_id out of it: raw msg='{message.msg}' -> extracted={hospital_id!r}. "
#                     f"Staying in AWAIT_HOSPITAL_ASSIGNMENT.")

#         elif self.mission_state == 'AWAIT_NEXT_PATIENT':
#             patient_id = self.extract_building_id(message.msg)
#             if patient_id and patient_id.startswith('PATIENT_'):
#                 self.current_patient_id = patient_id
#                 self.current_patient_letter = BUILDING_TO_LETTER.get(patient_id)
#                 self.mission_state = 'SEARCH_PATIENT'
#                 self.get_logger().info(
#                     f"Assigned next patient: {patient_id} -- resuming, following sign '{self.current_patient_letter}'")
#             else:
#                 self.get_logger().warn(
#                     f"Got a destination message while waiting for the next patient, but couldn't parse a "
#                     f"PATIENT_id out of it: raw msg='{message.msg}' -> extracted={patient_id!r}. "
#                     f"Staying in AWAIT_NEXT_PATIENT.")

#         elif self.mission_state == 'MISSION_COMPLETE':
#             # Server's reply to our "PARKED" message is either "OK" or "INVALID"
#             if message.msg == "OK":
#                 self.mission_state = 'PARKED'
#                 self.get_logger().info("Server confirmed parking. Mission fully complete!")
#             elif message.msg == "INVALID":
#                 self.parked_message_sent = False  # allow another PARKED attempt
#                 self.get_logger().warn("Server rejected parking position -- retrying.")

#         else:
#             self.get_logger().warn(
#                 f"Received a destination message but mission_state='{self.mission_state}' wasn't "
#                 f"expecting one -- acked it but ignored the payload '{message.msg}'.")

#     def _current_target_letter(self):
#         """Which lettered sign (A/B/C or X/Y/Z) we care about right now, or None."""
#         if self.mission_state == 'SEARCH_PATIENT':
#             return self.current_patient_letter
#         elif self.mission_state == 'SEARCH_HOSPITAL':
#             return self.current_hospital_letter
#         return None

#     def _handle_building_detection(self, building_id):
#         """
#         Called the instant a QR is decoded
#         """
#         if self.pending_building_id is not None:
#             return

#         if self.mission_state == 'SEARCH_PATIENT':
#             if building_id == self.current_patient_id and building_id not in self.delivered_patients:
#                 self.get_logger().info(
#                     f"Read QR for patient {building_id} -- continuing toward the building before reporting.")
#                 self.pending_building_id = building_id
#                 self.qr_side_trigger_since = None

#         elif self.mission_state == 'SEARCH_HOSPITAL':
#             if building_id == self.assigned_hospital_id:
#                 self.get_logger().info(
#                     f"Read QR for hospital {building_id} -- continuing toward the building before reporting.")
#                 self.pending_building_id = building_id
#                 self.qr_side_trigger_since = None
#             elif building_id.startswith('FAKE_HOSPITAL'):
#                 self.get_logger().warn(f"Ignoring fake hospital {building_id} -- not reporting it.")
#             else:
#                 self.get_logger().warn(
#                     f"Saw {building_id}, but target is {self.assigned_hospital_id} -- continuing.")

#     def _report_pending_building(self):
#         """
#         Actually stops and reports to the server, now that lidar_callback has
#         confirmed we're beside the building (extreme left/right sector close
#         for QR_SIDE_TRIGGER_DURATION_SEC
#         """
#         building_id = self.pending_building_id
#         self.pending_building_id = None

#         if self.mission_state == 'SEARCH_PATIENT':
#             self.get_logger().info(f"Arrived at the building -- reporting patient {building_id} to server.")
#             self.send_server_message(building_id)
#             self.mission_state = 'AWAIT_HOSPITAL_ASSIGNMENT'

#         elif self.mission_state == 'SEARCH_HOSPITAL':
#             self.get_logger().info(f"Arrived at the building -- confirming hospital {building_id} to server.")
#             self.send_server_message(building_id)
#             self.delivered_patients.add(self.current_patient_id)
#             self.current_patient_id = None
#             self.assigned_hospital_id = None
#             self.current_hospital_letter = None

#             if len(self.delivered_patients) >= 3:
#                 self.mission_state = 'AWAIT_PARKING_GO'
#                 self.get_logger().info("All 3 patients delivered! Waiting for final acknowledgement before parking.")
#             else:
#                 self.mission_state = 'AWAIT_NEXT_PATIENT'

#     def qr_detection_callback(self, message):
#         """
#         Parses the raw QR string and hands it to the shared handler above.
#         """
#         raw = message.data
#         self.get_logger().info(f"Heard QR code: {raw}")
#         building_id = self.extract_building_id(raw)
#         if building_id is None:
#             return
#         self._handle_building_detection(building_id)

#     def sign_board_callback(self, message):
#         """
#         We cache the raw frame regardless, then immediately check whether it contains our
#         current target letter -- if so, open the turn window right away via
#         _open_turn_window().
#         """

#         target_letter = self._current_target_letter()
#         if target_letter is None:
#             return  # not currently navigating toward any specific building

#         direction = self._direction_for_letter(message.data, target_letter)
#         if direction is None:
#             return  # this frame didn't include a panel for our target letter

#         self._open_turn_window(direction, target_letter)

# def main(args=None):
#     rclpy.init(args=args)
#     node = LineFollower()
#     try:
#         rclpy.spin(node)
#     except KeyboardInterrupt:
#         pass
#     finally:
#         node.destroy_node()
#         rclpy.shutdown()

# if __name__ == '__main__':
#     main()