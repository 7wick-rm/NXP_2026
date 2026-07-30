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

# ------------------ Bonus Parking Maneuver ------------------
# Once MISSION_COMPLETE, the buggy keeps camera-driving + obstacle-avoiding
# normally toward the hospital just like any other target. Only once it's
# right up against the hospital frontage do we hand off to this dedicated
# maneuver -- otherwise the existing obstacle-avoidance state machine would
# treat the parking bay's cones as just another obstacle to dodge AROUND
# rather than something to pull IN to.
#
# Front distance (m) at which we consider ourselves "arrived at the hospital
# frontage" and start the turn-in, instead of continuing normal lane-following.
PARKING_ENTRANCE_TRIGGER_DIST = 0.5
# How long (s) to hold a committed turn while swinging into the bay, before
# switching to slot-centering. Same fixed-duration-turn idea as the existing
# obstacle-avoidance state machine below, for consistency.
PARKING_TURN_DURATION_SEC = 1.05
# Speed while turning into and centering within the slot -- deliberately
# slow, this is a precision maneuver, not a cruise.
PARKING_CENTER_SPEED = 0.2

# How many pixels to offset target_center_x by, in edge_vectors_callback,
# while a sign-directed turn window is open.
TURN_NUDGE_PIXELS = 130.0

PRE_TURN_ADVANCE_SEC = 0.5

# ------------------ Lane-Width Estimation ------------------
# We keep a short rolling history of measurements and
# use whichever value the width has actually SAT AT for the longest --
# a brief blip stays a small minority in the window and gets outvoted.
#
# How far back (in seconds) to remember width measurements.
LANE_WIDTH_HISTORY_WINDOW_SEC = 4.0
# Smaller = stricter grouping (more sensitive to small genuine changes); larger = more tolerant
# of noise, but slower to notice a real width change (e.g. perspective shift).
LANE_WIDTH_BIN_PX = 8.0

LANE_WIDTH_HISTORY_MAXLEN = 400


FRONT_HALF_ANGLE = math.radians(30)
SIDE_HALF_ANGLE = math.radians(70)
OBSTACLE_TRIGGER_DIST = 0.65
CLEAR_DIST = 1.0
DESIRED_WALL_DIST = 0.3
KP_WALL = 1.0
MAX_CORRECTION = 0.6

AVOIDANCE_ANGULAR_SPEED_MAX = 0.9
AVOIDANCE_ANGULAR_SPEED_MIN = 0.35

AVOIDANCE_MAX_DURATION_SEC = 1.5
AVOIDANCE_OVERTIME_ANGULAR_SPEED = 0.2

RECOVERY_RAMP_TICKS = 5

# How much of the camera's own lane-centering signal to blend into the LIDAR
# avoidance turn. Previously, avoidance ran fully open-loop -- pure LIDAR
# gap-direction, completely blind to where the actual track edges were --
# which risks driving off a narrow path while dodging something in the
# middle of it. 0.0 = pure LIDAR avoidance (old behavior); higher pulls
# harder back toward track center while still avoiding.
AVOIDANCE_CAMERA_BLEND_WEIGHT = 0.1

QR_ARRIVAL_TRIGGER_DIST = 1.0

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

        # 2. LIDAR Obstacle Scanner
        self.subscription_lidar = self.create_subscription(
            LaserScan,
            '/scan',
            self.lidar_callback,
            qos_profile_sensor_data)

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
        
        self.current_patient_letter = 'B'
        self.current_patient_id = 'PATIENT_2'  

        self.current_hospital_letter = None
        self.assigned_hospital_id = None

        # Rolling message-ID counter for OUR side of the protocol (0-255, wraps).
        # The server keeps its own independent counter
        self.own_uid_counter = 0

        # Set the instant a matching QR is decoded, cleared once we've
        # actually arrived and reported it.
        self.pending_building_id = None

        # ------------------ Sign-Directed Turning State ------------------
        self.state_direction = 0.0  # +1.0 = swing left, -1.0 = swing right, 0.0 = go straight

        # Bonus parking task.
        self.parked_message_sent = False
        self.parking_phase = None          # None -> 'TURNING' -> 'CENTERING' -> 'DONE'
        self.parking_turn_direction = 1    # decided once, when the maneuver begins
        self.parking_phase_started_at = 0.0

        # Timer to publish drive commands at 10Hz
        self.control_timer = self.create_timer(0.1, self.publish_drive_commands)

        self.get_logger().info("Line Follower controller initialized")

    def publish_drive_commands(self): # Timer callback for joystick commands
        msg = Joy() # Initialize Joy message
        msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1] # Set manual override array

        # Highest priority: while parked, or while sitting still waiting on the server's next message, stay put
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
        "LEFT" for target_letter='A'). Mirrors object_recognizer's own
        get_direction_for_destination() helper -- reimplemented here since
        it lives in a separate ROS node/process and isn't directly callable.
        Returns None if that letter wasn't seen in the latest frame.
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
        outright -- see the LANE_WIDTH_* constants for the reasoning.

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
        controller (ported verbatim from your new edge_vectors_callback).

        Runs every frame regardless of lidar_state -- previously this bailed
        out immediately unless lidar_state == 'FORWARD', which meant the PID
        (and self.target_turn) simply froze the instant obstacle avoidance
        began. Now it keeps computing self.camera_turn continuously, so
        lidar_callback has a live "what would keep us on the track right
        now" signal to blend into its own avoidance/recovery steering.
        self.target_turn itself is only written directly here while
        lidar_state == 'FORWARD' -- during AVOIDING/RECOVERING, lidar_callback
        is the one setting it (using self.camera_turn as an input).
        """
        self.camera_turn_reliable = message.vector_count > 0

        image_center_x = message.image_width / 2.0
        target_center_x = image_center_x
        if message.vector_count == 2:
            center_left = (message.vector_1[0].x + message.vector_1[1].x) / 2.0
            center_right = (message.vector_2[0].x + message.vector_2[1].x) / 2.0

            target_center_x = (center_left + center_right) / 2.0

            self._update_assumed_lane_width(abs(center_right - center_left))
            self.no_vector_since = None  # lines visible again -- next loss gets a fresh advance phase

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

            self.no_vector_since = None  # at least one line visible -- not blind

        else:
            # ------------------ Sign-directed turn window ------------------
            current_time = time.time()
            if self.no_vector_since is None:
                self.no_vector_since = current_time  # just went blind -- start the advance clock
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

        if self.lidar_state == 'FORWARD':
            self.target_turn = self.camera_turn


    def lidar_callback(self, message):
        min_front = float('inf')
        min_left = float('inf')
        min_right = float('inf')
        angle = message.angle_min

        for r in message.ranges:
            if message.range_min < r < message.range_max:
                if -FRONT_HALF_ANGLE <= angle <= FRONT_HALF_ANGLE:
                    min_front = min(min_front, r)
                elif FRONT_HALF_ANGLE < angle <= SIDE_HALF_ANGLE:
                    min_left = min(min_left, r)
                elif -SIDE_HALF_ANGLE <= angle < -FRONT_HALF_ANGLE:
                    min_right = min(min_right, r)
            angle += message.angle_increment

        # ------------------ Bonus Parking Maneuver ------------------
        if self.mission_state == 'MISSION_COMPLETE':
            if self.parking_phase is None and min_front < PARKING_ENTRANCE_TRIGGER_DIST:
                # Decide which way to turn once, right now: whichever side
                # currently reads MORE open space is assumed to be the bay
                # entrance (open lot) rather than the solid hospital wall.
                # This is a heuristic -- verify against your actual world
                # geometry and flip the comparison if it turns the wrong way.
                self.parking_turn_direction = 1 if min_left > min_right else -1
                self.parking_phase = 'TURNING'
                self.parking_phase_started_at = time.time()
                self.get_logger().info(
                    f"Arrived at hospital frontage (front={min_front:.2f}m) -- turning "
                    f"{'left' if self.parking_turn_direction > 0 else 'right'} into the parking bay.")

            if self.parking_phase is not None:
                self._handle_parking(min_front, min_left, min_right)
                return  # the parking maneuver owns the buggy completely from here

        # ------------------ QR-Read, Not-Yet-Arrived Buildings ------------------
        if self.pending_building_id is not None and min_front < QR_ARRIVAL_TRIGGER_DIST:
            self._report_pending_building()
            return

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
            # Cross-fade from the avoidance turn toward full camera control,
            # rather than decaying toward zero and then snapping to the
            # camera the instant FORWARD resumes -- zero turn isn't
            # necessarily "safe" if the lane is curving right as we exit.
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

    def _handle_parking(self, min_front, min_left, min_right):
        """
        Bonus parking maneuver, run once per LIDAR tick while
        self.parking_phase is not None (see the trigger in lidar_callback).

        TURNING: commit to the turn direction decided at trigger time, for a
        fixed duration -- same fixed-duration-turn idea as the obstacle-
        avoidance state machine, just swinging INTO the bay instead of
        around an obstacle.

        CENTERING: once turned in, steer to split the difference between
        whichever pair of cone-rows currently flank the buggy on the left
        and right (a P-controller on min_right - min_left). This is what
        settles the buggy into the middle of whichever slot it entered --
        since a single buggy simply commits to the first opening along its
        turn-in path, that slot is by definition the closest one, so no
        separate "pick slot 1 vs 2 vs 3" logic is needed. Keep creeping
        forward until close enough to whatever's at the back of the slot
        (DESIRED_WALL_DIST), then stop for good.
        """
        if self.parking_phase == 'TURNING':
            self.target_speed = PARKING_CENTER_SPEED
            self.target_turn = self.parking_turn_direction * AVOIDANCE_ANGULAR_SPEED_MAX

            if time.time() - self.parking_phase_started_at > PARKING_TURN_DURATION_SEC:
                self.parking_phase = 'CENTERING'
                self.get_logger().info("Turn into bay complete -- centering in the nearest slot.")

        elif self.parking_phase == 'CENTERING':
            correction = KP_WALL * (min_right - min_left)
            correction = max(-MAX_CORRECTION, min(MAX_CORRECTION, correction))
            self.target_turn = correction
            self.target_speed = PARKING_CENTER_SPEED

            if min_front < DESIRED_WALL_DIST:
                self.parking_phase = 'DONE'
                self.rover_move_manual_mode(0.0, 0.0)
                self.get_logger().info(f"Pulled in and centered (front={min_front:.2f}m) -- stopping.")

        elif self.parking_phase == 'DONE':
            self.rover_move_manual_mode(0.0, 0.0)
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
        self.get_logger().info(f"Received Server Message: '{message.msg}'")

        if self.mission_state == 'AWAIT_HOSPITAL_ASSIGNMENT':
            hospital_id = self.extract_building_id(message.msg)
            if hospital_id and hospital_id.startswith('HOSPITAL_'):
                self.assigned_hospital_id = hospital_id
                self.current_hospital_letter = BUILDING_TO_LETTER.get(hospital_id)
                self.mission_state = 'SEARCH_HOSPITAL'
                self.get_logger().info(
                    f"Assigned hospital: {hospital_id} -- resuming, following sign '{self.current_hospital_letter}'")

        elif self.mission_state == 'AWAIT_NEXT_PATIENT':
            patient_id = self.extract_building_id(message.msg)
            if patient_id and patient_id.startswith('PATIENT_'):
                self.current_patient_letter = BUILDING_TO_LETTER.get(patient_id)
                self.current_patient_id = patient_id
                self.mission_state = 'SEARCH_PATIENT'
                self.get_logger().info(
                    f"Assigned next patient: {patient_id} -- resuming, following sign '{self.current_patient_letter}'")

        elif self.mission_state == 'MISSION_COMPLETE':
            # Server's reply to our "PARKED" message is either "OK" or "INVALID"
            if message.msg == "OK":
                self.mission_state = 'PARKED'
                self.get_logger().info("Server confirmed parking. Mission fully complete!")
            elif message.msg == "INVALID":
                self.parked_message_sent = False  # allow another PARKED attempt
                self.get_logger().warn("Server rejected parking position -- retrying.")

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
        if self.pending_building_id is not None:
            return  # already have one queued for this approach -- don't overwrite

        if self.mission_state == 'SEARCH_PATIENT':
            if building_id == self.current_patient_id and building_id not in self.delivered_patients:
                self.get_logger().info(
                    f"Read QR for patient {building_id} -- continuing toward the building before reporting.")
                self.pending_building_id = building_id

        elif self.mission_state == 'SEARCH_HOSPITAL':
            if building_id == self.assigned_hospital_id:
                self.get_logger().info(
                    f"Read QR for hospital {building_id} -- continuing toward the building before reporting.")
                self.pending_building_id = building_id
            elif building_id.startswith('FAKE_HOSPITAL'):
                self.get_logger().warn(f"Ignoring fake hospital {building_id} -- not reporting it.")
            else:
                self.get_logger().warn(
                    f"Saw {building_id}, but target is {self.assigned_hospital_id} -- continuing.")

    def _report_pending_building(self):
        """
        Actually stops and reports to the server, now that lidar_callback has
        confirmed we're physically close (QR_ARRIVAL_TRIGGER_DIST) to the
        building whose QR we read earlier. This is the code that used to run
        directly inside _handle_building_detection, just moved here so it
        fires on arrival instead of on decode.
        """
        building_id = self.pending_building_id
        self.pending_building_id = None
        self.rover_move_manual_mode(0.0, 0.0)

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

            if len(self.delivered_patients) >= 3:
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