import glob
import os
import threading
import time
import traceback
from collections import Counter

import cv2
import numpy as np
import serial
from flask import Flask, Response, jsonify

# ================= CONFIG =================
SERIAL_PORT = None  # None = auto-detect
BAUD = 115200

COMMAND_MODE = "DRIVE"  # "DRIVE" = DRIVE,left,right   "DIRECTION" = FORWARD,65 ...

CAMERA_INDEX = 0
FRAME_W, FRAME_H = 640, 480

SERVO_ENABLED = True
SERVO_DOWN_ANGLE = 90
SERVO_UP_ANGLE = 110
SERVO_SETTLE_TIME = 0.6

BLACK_V_MAX = 130
MIN_LINE_PIXELS = 600
FAR_STRIP = (0.40, 0.65)
NEAR_STRIP = (0.65, 0.95)
FAR_WEIGHT = 0.40
NEAR_WEIGHT = 0.60
ZONE_LEFT_X = 1 / 3
ZONE_RIGHT_X = 2 / 3

BASE_SPEED = 45
MIN_SPEED = 40
MAX_SPEED = 70
TURN_REVERSE_MAX = 40
KP = 35.0
KD = 2.5
ERROR_SMOOTHING = 0.6
MAX_CORRECTION = 40

LINE_LOST_GRACE = 0.35
SEARCH_SPEED = 65
SEARCH_FIRST_SWEEP = 2.0
SEARCH_SWEEP_GROWTH = 1.0
SEARCH_TIMEOUT = 15.0
FOUND_CONFIRM_FRAMES = 2

TURN_SPEED_MIN = 45
TURN_SPEED_MAX = 60
STRAIGHT_BAND = 20

SLOW_DISTANCE = 60.0
OBSTACLE_DISTANCE = 35.0
EMERGENCY_DISTANCE = 10.0
OBSTACLE_CONFIRMATIONS = 2
DISTANCE_TIMEOUT = 1.0
RESUME_DISTANCE = OBSTACLE_DISTANCE + 8.0
RESUME_HOLD = 1.0

COLOR_METHOD = "ONNX"  # "ONNX" or "HSV"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best.onnx")
YOLO_CONFIDENCE = 0.45
NMS_THRESHOLD = 0.45
CLASS_NAMES = ["green", "red", "other"]  # same order as data.yaml

COLOR_MIN_PIXELS = 1500
RED_S_MIN, RED_V_MIN = 100, 70
GREEN_S_MIN, GREEN_V_MIN = 80, 60

CLASSIFY_FRAMES = 5
CLASSIFY_MIN_VOTES = 3
CLASSIFY_TIMEOUT = 4.0

AVOID_TURN_SPEED = 70
AVOID_FORWARD_SPEED = 70
REVERSE_TIME = 0.0
TURN_OUT_TIME = 0.50
PASS_TIME = 0.90
TURN_IN_TIME = 0.50
CLEAR_TIME = 0.80
AVOID_LINE_CONFIRM = 3

DEBUG_MASK = True

# ================= ONNX =================
session = None

if COLOR_METHOD == "ONNX":
    import onnxruntime as ort

    session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    _inp = session.get_inputs()[0]
    INPUT_NAME = _inp.name

    if isinstance(_inp.shape[2], int) and isinstance(_inp.shape[3], int):
        MODEL_HEIGHT, MODEL_WIDTH = _inp.shape[2], _inp.shape[3]
    else:
        MODEL_HEIGHT = MODEL_WIDTH = 640

    _dims = [d for d in session.get_outputs()[0].shape[1:] if isinstance(d, int)]
    if len(_dims) >= 2 and min(_dims) - 4 != len(CLASS_NAMES):
        print(f"[WARNING] model has {min(_dims) - 4} classes, CLASS_NAMES has {len(CLASS_NAMES)}")

# ================= SERIAL =================


def find_port():
    by_id = sorted(glob.glob("/dev/serial/by-id/*"))
    if by_id:
        return by_id[0]
    ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    if not ports:
        raise RuntimeError("ESP32 not found - check USB data cable")
    return ports[0]


if SERIAL_PORT is None:
    SERIAL_PORT = find_port()
print("Serial:", SERIAL_PORT)

ser = serial.Serial(SERIAL_PORT, BAUD, timeout=0.01, write_timeout=0.05)
time.sleep(2)  # ESP32 resets when the port opens

serial_lock = threading.Lock()
last_cmd = None
last_cmd_time = 0.0
last_servo = None
distance_cm = None
distance_time = 0.0


def read_serial():
    global distance_cm, distance_time
    with serial_lock:
        while ser.in_waiting:
            try:
                line = ser.readline().decode("utf-8", errors="ignore").strip()
                if line.startswith("DIST,"):
                    value = float(line.split(",")[1])
                    distance_cm = value if value > 0 else 999.0  # no echo = clear
                    distance_time = time.monotonic()
            except Exception as e:
                print("[SERIAL READ ERROR]", e)


def write_cmd(cmd, force=False):
    global last_cmd, last_cmd_time
    now = time.monotonic()
    if not force and cmd == last_cmd and now - last_cmd_time < 0.10:
        return  # same command is re-sent every 0.1 s as keep-alive
    try:
        with serial_lock:
            ser.write((cmd + "\n").encode())
        last_cmd, last_cmd_time = cmd, now
    except Exception as e:
        print("[SERIAL ERROR]", e)


def set_servo(angle):
    global last_servo
    if not SERVO_ENABLED or angle == last_servo:
        return
    try:
        with serial_lock:
            ser.write(f"SERVO,{int(angle)}\n".encode())
        last_servo = angle
    except Exception as e:
        print("[SERVO ERROR]", e)


def send_motors(left, right, force=False):
    left = int(np.clip(left, -100, 100))
    right = int(np.clip(right, -100, 100))

    if COMMAND_MODE == "DRIVE":
        write_cmd(f"DRIVE,{left},{right}", force)
        return

    if left <= 0 and right <= 0 and left == right:
        write_cmd("STOP,0", force)
        return

    diff = left - right
    if abs(diff) < STRAIGHT_BAND:
        write_cmd(f"FORWARD,{max(left, right, 0)}", force)
    else:
        speed = int(np.clip(abs(diff) / 2, TURN_SPEED_MIN, TURN_SPEED_MAX))
        write_cmd(f"{'RIGHT' if diff > 0 else 'LEFT'},{speed}", force)


def stop_robot(force=True):
    send_motors(0, 0, force=force)


# ================= CAMERA =================
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

# ================= LINE DETECTION =================
KERNEL = np.ones((5, 5), np.uint8)


def get_mask(frame):
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 0), (180, 255, BLACK_V_MAX))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)


def strip_centroid(mask, y1r, y2r):
    h = mask.shape[0]
    y1, y2 = int(y1r * h), int(y2r * h)
    M = cv2.moments(mask[y1:y2, :], binaryImage=True)
    if M["m00"] < MIN_LINE_PIXELS:
        return None
    return int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]) + y1


def detect_line(mask):
    """Returns (found, error -1..1, points)."""
    w = mask.shape[1]
    points, total, weight = [], 0.0, 0.0

    for point, wt in ((strip_centroid(mask, *FAR_STRIP), FAR_WEIGHT),
                      (strip_centroid(mask, *NEAR_STRIP), NEAR_WEIGHT)):
        if point is None:
            continue
        points.append(point)
        total += ((point[0] - w / 2) / (w / 2)) * wt
        weight += wt

    if weight == 0:
        return False, 0.0, points
    return True, total / weight, points


def line_zone(points, w):
    """-1 LEFT, 0 CENTER, 1 RIGHT, None = no line."""
    if not points:
        return None
    cx = points[-1][0]
    if cx < ZONE_LEFT_X * w:
        return -1
    if cx > ZONE_RIGHT_X * w:
        return 1
    return 0


# ================= RED / GREEN DETECTION =================


def label_to_direction(label):
    label = label.lower()
    if "red" in label:
        return "RIGHT"
    if "green" in label:
        return "LEFT"
    return None


def classify_hsv(frame):
    h, w = frame.shape[:2]
    roi = frame[int(0.20 * h):int(0.95 * h), int(0.15 * w):int(0.85 * w)]
    hsv = cv2.cvtColor(cv2.GaussianBlur(roi, (5, 5), 0), cv2.COLOR_BGR2HSV)

    red = (cv2.inRange(hsv, (0, RED_S_MIN, RED_V_MIN), (10, 255, 255))
           | cv2.inRange(hsv, (170, RED_S_MIN, RED_V_MIN), (180, 255, 255)))
    green = cv2.inRange(hsv, (40, GREEN_S_MIN, GREEN_V_MIN), (85, 255, 255))

    r, g = cv2.countNonZero(red), cv2.countNonZero(green)
    if max(r, g) < COLOR_MIN_PIXELS:
        return None
    if r > g * 1.5:
        return "RIGHT"
    if g > r * 1.5:
        return "LEFT"
    return None


def preprocess_onnx(frame):
    h, w = frame.shape[:2]
    scale = min(MODEL_WIDTH / w, MODEL_HEIGHT / h)
    new_w, new_h = int(w * scale), int(h * scale)

    canvas = np.full((MODEL_HEIGHT, MODEL_WIDTH, 3), 114, dtype=np.uint8)
    pad_x, pad_y = (MODEL_WIDTH - new_w) // 2, (MODEL_HEIGHT - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = cv2.resize(frame, (new_w, new_h))

    image = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    image = np.expand_dims(np.transpose(image, (2, 0, 1)), axis=0)
    return image, scale, pad_x, pad_y


def decode_detection(output, scale, pad_x, pad_y, original_shape):
    h, w = original_shape[:2]
    preds = np.squeeze(np.asarray(output))
    if preds.ndim != 2:
        return None
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T
    if preds.shape[1] < 5:
        return None

    boxes, scores, class_ids = [], [], []
    for row in preds:
        class_scores = row[4:]
        class_id = int(np.argmax(class_scores))
        conf = float(class_scores[class_id])
        if conf < YOLO_CONFIDENCE or class_id >= len(CLASS_NAMES):
            continue

        cx, cy, bw, bh = row[:4]
        x1 = float(np.clip((cx - bw / 2 - pad_x) / scale, 0, w - 1))
        y1 = float(np.clip((cy - bh / 2 - pad_y) / scale, 0, h - 1))
        x2 = float(np.clip((cx + bw / 2 - pad_x) / scale, 0, w - 1))
        y2 = float(np.clip((cy + bh / 2 - pad_y) / scale, 0, h - 1))

        boxes.append([x1, y1, max(0, x2 - x1), max(0, y2 - y1)])
        scores.append(conf)
        class_ids.append(class_id)

    if not boxes:
        return None

    indices = cv2.dnn.NMSBoxes(boxes, scores, YOLO_CONFIDENCE, NMS_THRESHOLD)
    if len(indices) == 0:
        return None

    best = max(np.array(indices).flatten(), key=lambda i: scores[i])
    label = CLASS_NAMES[class_ids[best]]
    print(f"[ONNX] {label} {scores[best]:.2f}")
    return label_to_direction(label)


def classify_onnx(frame):
    try:
        image, scale, pad_x, pad_y = preprocess_onnx(frame)
        outputs = session.run(None, {INPUT_NAME: image})
        if outputs and np.asarray(outputs[0]).ndim == 3:
            return decode_detection(outputs[0], scale, pad_x, pad_y, frame.shape)
    except Exception as e:
        print("[ONNX ERROR]", e)
    return None


def classify_obstacle(frame):
    return classify_onnx(frame) if COLOR_METHOD == "ONNX" else classify_hsv(frame)


# ================= STATE =================
frame_lock = threading.Lock()
display_frame = None

state = "WAIT_SENSOR"
status_text = "WAITING FOR ULTRASONIC"

smooth_error = 0.0
last_error = 0.0
last_side = 1
last_zone = 0
last_time = time.monotonic()
last_seen = 0.0

search_start = 0.0
search_phase_start = 0.0
search_sweep = 0
search_dir = 1
found_count = 0

last_left = 0
last_right = 0

last_processed_distance_time = 0.0
obstacle_count = 0
obstacle_direction = None
last_obstacle_time = 0.0

classify_votes = []
classify_start = 0.0
classify_ready = 0.0

avoid_phase = 0
avoid_phase_start = 0.0
avoid_found_count = 0

stopped_since = 0.0
running = True


def shape_speed(speed):
    speed = float(np.clip(speed, -TURN_REVERSE_MAX, MAX_SPEED))
    if abs(speed) < MIN_SPEED:
        if abs(speed) < MIN_SPEED * 0.5:
            return 0
        return MIN_SPEED if speed > 0 else -MIN_SPEED  # avoid stall without 0/on flicker
    return int(speed)


def set_stopped(text):
    global state, status_text, stopped_since
    state = "STOPPED"
    status_text = text
    stopped_since = time.monotonic()
    print("[STOPPED]", text)
    stop_robot(force=True)
    set_servo(SERVO_DOWN_ANGLE)


# ================= LINE FOLLOWING =================


def follow(error, dist):
    global smooth_error, last_error, last_side, last_time, last_left, last_right

    now = time.monotonic()
    dt = max(now - last_time, 0.001)

    new_error = ERROR_SMOOTHING * error + (1 - ERROR_SMOOTHING) * smooth_error
    derivative = float(np.clip((new_error - smooth_error) / dt, -3.0, 3.0))
    correction = float(np.clip(KP * new_error + KD * derivative, -MAX_CORRECTION, MAX_CORRECTION))

    base = BASE_SPEED - 30 * min(abs(new_error), 1.0)
    if dist is not None and dist < SLOW_DISTANCE:
        factor = (dist - OBSTACLE_DISTANCE) / (SLOW_DISTANCE - OBSTACLE_DISTANCE)
        base *= float(np.clip(factor, 0.6, 1.0))
    base = max(base, MIN_SPEED + 5)

    left = shape_speed(base + correction)
    right = shape_speed(base - correction)

    if new_error > 0.05:
        last_side = 1
    elif new_error < -0.05:
        last_side = -1

    smooth_error = last_error = new_error
    last_time = now
    last_left, last_right = left, right
    send_motors(left, right)
    return new_error, left, right


# ================= LINE SEARCH =================


def start_search(forced_dir=None):
    global state, search_start, search_phase_start, search_sweep, search_dir, found_count

    state = "SEARCH"
    search_start = search_phase_start = time.monotonic()
    search_sweep = 0
    found_count = 0

    if forced_dir is not None:
        search_dir = forced_dir
    elif last_zone != 0:
        search_dir = last_zone
    elif last_error > 0.05:
        search_dir = 1
    elif last_error < -0.05:
        search_dir = -1
    else:
        search_dir = last_side

    stop_robot()


def search_step(found, error):
    global state, search_phase_start, search_sweep, search_dir, found_count
    global smooth_error, last_time, last_seen

    now = time.monotonic()

    if found:
        found_count += 1
        stop_robot(force=False)
        if found_count >= FOUND_CONFIRM_FRAMES:
            state = "FOLLOW"
            smooth_error = error
            last_time = last_seen = now
        return

    found_count = 0

    if now - search_start > SEARCH_TIMEOUT:
        set_stopped("LINE LOST - STOPPED")
        return

    if now - search_phase_start >= SEARCH_FIRST_SWEEP + SEARCH_SWEEP_GROWTH * search_sweep:
        search_dir *= -1
        search_sweep += 1
        search_phase_start = now

    if search_dir == 1:
        send_motors(SEARCH_SPEED, -SEARCH_SPEED)
    else:
        send_motors(-SEARCH_SPEED, SEARCH_SPEED)


# ================= OBSTACLE: CLASSIFY =================


def start_classify(reason):
    global state, status_text, classify_votes, classify_start, classify_ready, obstacle_count

    state = "CLASSIFY"
    status_text = "OBSTACLE - " + reason
    classify_votes = []
    obstacle_count = 0
    print("[OBSTACLE]", reason)

    stop_robot(force=True)
    set_servo(SERVO_UP_ANGLE)
    classify_ready = time.monotonic() + (SERVO_SETTLE_TIME if SERVO_ENABLED else 0.0)
    classify_start = classify_ready


def classify_step(clean_frame):
    global status_text

    now = time.monotonic()
    stop_robot(force=False)

    if now < classify_ready:
        status_text = "CAMERA UP - settling"
        return

    classify_votes.append(classify_obstacle(clean_frame))
    valid = [v for v in classify_votes if v is not None]
    status_text = f"CLASSIFYING {len(classify_votes)}/{CLASSIFY_FRAMES} {dict(Counter(valid))}"

    if valid:
        direction, count = Counter(valid).most_common(1)[0]
        if count >= CLASSIFY_MIN_VOTES:
            print(f"[OBSTACLE] {direction} ({count} votes)")
            start_avoid(direction)
            return

    if len(classify_votes) >= CLASSIFY_FRAMES or now - classify_start > CLASSIFY_TIMEOUT:
        set_stopped("UNKNOWN OBSTACLE - STOPPED")


# ================= OBSTACLE: AVOID (red -> RIGHT, green -> LEFT) =================


def start_avoid(direction):
    global state, status_text, obstacle_direction
    global avoid_phase, avoid_phase_start, avoid_found_count, last_obstacle_time

    obstacle_direction = direction
    set_servo(SERVO_DOWN_ANGLE)

    avoid_phase = 0 if REVERSE_TIME > 0 else 1
    avoid_phase_start = last_obstacle_time = time.monotonic()
    avoid_found_count = 0

    state = "AVOID"
    status_text = "AVOIDING " + direction
    stop_robot(force=True)


def avoid_step(found, error):
    global state, status_text, avoid_phase, avoid_phase_start, avoid_found_count
    global last_obstacle_time, smooth_error, last_time, last_seen

    now = time.monotonic()
    elapsed = now - avoid_phase_start
    t, f = AVOID_TURN_SPEED, AVOID_FORWARD_SPEED

    turn_out = (t, -t) if obstacle_direction == "RIGHT" else (-t, t)
    turn_in = (-t, t) if obstacle_direction == "RIGHT" else (t, -t)

    if avoid_phase == 0:  # back up
        send_motors(-t, -t)
        if elapsed >= REVERSE_TIME:
            avoid_phase, avoid_phase_start = 1, now

    elif avoid_phase == 1:  # turn away
        send_motors(*turn_out)
        if elapsed >= TURN_OUT_TIME:
            avoid_phase, avoid_phase_start = 2, now

    elif avoid_phase == 2:  # drive past
        send_motors(f, f)
        if elapsed >= PASS_TIME:
            avoid_phase, avoid_phase_start = 3, now

    elif avoid_phase == 3:  # turn back
        send_motors(*turn_in)
        if elapsed >= TURN_IN_TIME:
            avoid_phase, avoid_phase_start, avoid_found_count = 4, now, 0

    elif avoid_phase == 4:  # forward until line seen
        if found:
            avoid_found_count += 1
            if avoid_found_count >= AVOID_LINE_CONFIRM:
                print("[AVOID] Line found again")
                state = "FOLLOW"
                status_text = "BACK ON LINE"
                smooth_error = error
                last_time = last_seen = last_obstacle_time = now
                return
        else:
            avoid_found_count = 0

        send_motors(f, f)

        if elapsed >= CLEAR_TIME:
            last_obstacle_time = now
            start_search(forced_dir=-1 if obstacle_direction == "RIGHT" else 1)


def emergency_active():
    if state in ("FOLLOW", "SEARCH"):
        return True
    return state == "AVOID" and avoid_phase in (2, 4)


# ================= MAIN STEP =================


def draw_overlay(frame, mask, zone, points):
    h, w = frame.shape[:2]

    for (y1r, y2r), color in ((FAR_STRIP, (255, 165, 0)), (NEAR_STRIP, (0, 255, 0))):
        cv2.rectangle(frame, (0, int(y1r * h)), (w - 1, int(y2r * h)), color, 2)
    cv2.line(frame, (w // 2, 0), (w // 2, h), (255, 255, 255), 1)

    zy1, zy2 = int(FAR_STRIP[0] * h), int(NEAR_STRIP[1] * h)
    zx1, zx2 = int(ZONE_LEFT_X * w), int(ZONE_RIGHT_X * w)

    if zone is not None:
        xs = (0, zx1, zx2, w)
        layer = frame.copy()
        cv2.rectangle(layer, (xs[zone + 1], zy1), (xs[zone + 2], zy2), (0, 255, 0), -1)
        cv2.addWeighted(layer, 0.2, frame, 0.8, 0, frame)

    cv2.line(frame, (zx1, zy1), (zx1, zy2), (0, 0, 255), 2)
    cv2.line(frame, (zx2, zy1), (zx2, zy2), (255, 0, 0), 2)

    for cx, cy in points:
        cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)
        cv2.line(frame, (w // 2, cy), (cx, cy), (255, 255, 0), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    zone_name = {-1: "LEFT", 0: "CENTER", 1: "RIGHT"}.get(zone, "NONE")
    cv2.putText(frame, status_text, (10, 30), font, 0.55, (0, 255, 255), 2)
    cv2.putText(frame, "STATE: " + state, (10, 60), font, 0.55, (255, 255, 255), 2)
    if distance_cm is not None:
        cv2.putText(frame, f"DIST: {distance_cm:.0f} cm", (10, 90), font, 0.55, (255, 255, 255), 2)
    cv2.putText(frame, "ZONE: " + zone_name, (10, 120), font, 0.55, (0, 255, 0), 2)

    if DEBUG_MASK:
        frame[0:120, w - 160:w] = cv2.cvtColor(cv2.resize(mask, (160, 120)), cv2.COLOR_GRAY2BGR)
        cv2.rectangle(frame, (w - 160, 0), (w - 1, 120), (255, 255, 255), 1)


def control_step():
    global display_frame, state, status_text, last_seen, smooth_error, last_time
    global obstacle_count, last_processed_distance_time, last_zone

    read_serial()

    ret, frame = cap.read()
    if not ret:
        stop_robot()
        status_text = "CAMERA ERROR"
        time.sleep(0.1)
        return

    mask = get_mask(frame)
    found, error, points = detect_line(mask)
    zone = line_zone(points, frame.shape[1])
    if zone is not None:
        last_zone = zone

    now = time.monotonic()
    sensor_valid = distance_time > 0 and now - distance_time <= DISTANCE_TIMEOUT

    if not sensor_valid:
        if state != "STOPPED":
            state = "WAIT_SENSOR"
            status_text = "ULTRASONIC SIGNAL LOST"
        stop_robot(force=False)

    elif state == "WAIT_SENSOR":
        state = "FOLLOW"
        status_text = "SENSOR READY"
        obstacle_count = 0
        last_processed_distance_time = distance_time
        smooth_error = 0.0
        last_time = now
        stop_robot(force=True)

    elif distance_cm <= EMERGENCY_DISTANCE and emergency_active():
        if state == "FOLLOW":
            start_classify(f"VERY CLOSE {distance_cm:.0f} cm")
        else:
            set_stopped("EMERGENCY DISTANCE")

    elif state == "FOLLOW":
        if distance_time != last_processed_distance_time:
            last_processed_distance_time = distance_time
            obstacle_count = obstacle_count + 1 if distance_cm <= OBSTACLE_DISTANCE else 0

        if obstacle_count >= OBSTACLE_CONFIRMATIONS and now - last_obstacle_time > 2.0:
            start_classify(f"CONFIRMED {distance_cm:.0f} cm")
        elif found:
            last_seen = now
            error, left, right = follow(error, distance_cm)
            status_text = f"FOLLOW err {error:+.2f} L{left} R{right} D{distance_cm:.0f}"
        elif now - last_seen < LINE_LOST_GRACE:
            status_text = "DROPOUT - keeping steering"
            send_motors(last_left, last_right)
        else:
            start_search()
            status_text = "LINE LOST - SEARCH"

    elif state == "CLASSIFY":
        classify_step(frame)  # frame is still clean here

    elif state == "AVOID":
        avoid_step(found, error)

    elif state == "SEARCH":
        search_step(found, error)
        if state == "SEARCH":
            status_text = f"SEARCH {'RIGHT' if search_dir == 1 else 'LEFT'}"

    elif state == "STOPPED":
        stop_robot(force=False)
        if found and distance_cm >= RESUME_DISTANCE and now - stopped_since >= RESUME_HOLD:
            state = "FOLLOW"
            status_text = "RESUMED"
            obstacle_count = 0
            smooth_error = error
            last_time = last_seen = now
            print("[RESUME] clear and line visible")

    draw_overlay(frame, mask, zone, points)
    with frame_lock:
        display_frame = frame


def robot_controller():
    while running:
        loop_start = time.monotonic()
        try:
            control_step()
        except Exception as e:
            print("[CONTROLLER ERROR]", repr(e))
            traceback.print_exc()
            try:
                set_stopped("CONTROLLER ERROR")
            except Exception:
                pass
        time.sleep(max(0, 0.03 - (time.monotonic() - loop_start)))
    stop_robot()


# ================= WEB =================
app = Flask(__name__)


def generate_frames():
    while True:
        with frame_lock:
            frame = None if display_frame is None else display_frame.copy()
        if frame is None:
            time.sleep(0.03)
            continue
        ok, buf = cv2.imencode(".jpg", frame)
        if ok:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
        time.sleep(0.04)


@app.route("/")
def index():
    return ("<body style='background:#151515;color:white;text-align:center;font-family:Arial'>"
            "<h2>Line Following &amp; Pillar Avoidance</h2>"
            "<img src='/video_feed' style='width:95%;max-width:900px'></body>")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/status")
def status():
    return jsonify({
        "state": state,
        "message": status_text,
        "distance": None if distance_cm is None else round(distance_cm, 1),
    })


if __name__ == "__main__":
    set_servo(SERVO_DOWN_ANGLE)
    threading.Thread(target=robot_controller, daemon=True).start()
    try:
        app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False)
    finally:
        running = False
        time.sleep(0.1)
        stop_robot()
        set_servo(SERVO_DOWN_ANGLE)
        time.sleep(0.2)
        cap.release()
        ser.close()
