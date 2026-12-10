# Camera-Based Line Following and Object Avoidance

An autonomous robot car that follows a black line with a camera, detects red and
green pillars, passes to the **right of red** and the **left of green**, then finds the line again
and keeps going to the finish. It can handle several pillars in one run.

## Group Members

- Nem Puthinarak
- Hong Sivhuy
  
## Contributions

| Nem Puthinarak | Hong Sivhuy  |
|---|---|
| YOLOv8 pillar model | Line detection and PD steering |
| Pillar avoidance logic | Line search and recovery |
| ESP32 firmware | Wiring and hardware |
| README and flowchart | Demo videos and testing |
## Demo

<table>
  <tr>
    <th>Robot camera view</th>
    <th>Top view</th>
  </tr>
  <tr>
    <td align="center">
      <a href="https://youtu.be/PFMl2Rpso6Q">
        <img src="https://img.youtube.com/vi/PFMl2Rpso6Q/hqdefault.jpg" alt="Robot camera view" width="400">
      </a>
    </td>
    <td align="center">
      <a href="https://youtube.com/shorts/GbDz7DRT61g">
        <img src="https://img.youtube.com/vi/GbDz7DRT61g/hqdefault.jpg" alt="Top view" width="400">
      </a>
    </td>
  </tr>
</table>

## Hardware

| Part | Use |
|---|---|
| Raspberry Pi | Runs vision, line following, pillar detection and the web stream |
| USB camera | Main input for the line and the pillars |
| Servo (camera tilt) | Camera down = sees the line, camera up = sees the pillar |
| ESP32 | Drives the motors and servo, reads the ultrasonic sensor |
| Ultrasonic sensor (HC-SR04) | Tells the robot when a pillar is close |
| Motor drivers + 4 DC motors | M1, M2 = left side, M3, M4 = right side |

### ESP32 wiring

| Part | Pins |
|---|---|
| M1 (left) | DIR1 25, DIR2 26, PWM 33 |
| M2 (left) | DIR1 32, DIR2 27, PWM 14 |
| M3 (right) | DIR1 21, DIR2 18, PWM 5 |
| M4 (right) | DIR1 23, DIR2 22, PWM 19 |
| Camera servo | Signal 13 |
| Ultrasonic | TRIG 16, ECHO 17 |

> HC-SR04 ECHO is 5 V. Use a voltage divider (e.g. 1 kΩ / 2 kΩ) to bring it down to 3.3 V for the ESP32.
> Change the pin numbers at the top of the sketch if your wiring is different.

## Files

```
.
├── line_avoid.py                 # Raspberry Pi program
├── best.onnx                     # trained YOLOv8 pillar model (green, red, other)
├── esp32_line_avoid.ino          # ESP32 sketch


## How to Run

### 1. ESP32

1. Open `esp32_line_avoid/esp32_line_avoid.ino` in Arduino IDE.
2. Board: **ESP32 Dev Module** (works with ESP32 core 2.x and 3.x).
3. Upload.

### 2. Raspberry Pi

```bash
python3 -m venv myenv312
source myenv312/bin/activate
pip install opencv-python numpy pyserial flask onnxruntime
```

Put `best.onnx` in the same folder as `line_avoid.py`, connect the ESP32 by USB, then:

```bash
python line_avoid.py
```

The ESP32 serial port is found automatically. Open `http://<pi-ip>:5000` on the same Wi-Fi to watch
the camera view, and `http://<pi-ip>:5000/status` for the current state.
Press `Ctrl+C` to stop the robot.

The robot waits until the ultrasonic sensor is sending data, then starts following the line by itself.

## Serial Protocol (Pi ↔ ESP32, 115200 baud)

| Direction | Message | Meaning |
|---|---|---|
| Pi → ESP32 | `DRIVE,left,right` | Wheel speeds, -100 to 100 (negative = backward) |
| Pi → ESP32 | `SERVO,angle` | Camera tilt, 0 to 180 |
| Pi → ESP32 | `FORWARD,s` `BACKWARD,s` `LEFT,s` `RIGHT,s` `STOP,0` | Simple commands (still supported) |
| ESP32 → Pi | `DIST,cm` | Distance every 60 ms (`0` = nothing in range) |

The Pi re-sends the current command every 0.1 s. If the ESP32 hears nothing for 0.5 s, it stops
the motors as a safety measure.

## Flowchart

<img width="2920" height="3180" alt="image" src="https://github.com/user-attachments/assets/10cf9cd5-e935-4f0b-815f-b2126884a0bc" />


## Line-Following Method

1. **Find the line.** Each frame is blurred and changed to HSV. Dark pixels (brightness ≤ 130) are
   the line. Small noise is cleaned up with open/close filters.
2. **Look near and far.** The centre of the line is found in two strips of the image: a **far strip**
   (40–65% down) to see turns early, and a **near strip** (65–95% down) for where the robot is now.
   They are combined 40% far / 60% near into one error from -1 (left) to +1 (right).
3. **Steer with PD control.** The error is smoothed, then `KP × error + KD × change` gives a steering
   correction. Left and right wheel speeds are set to `base ± correction`. The robot slows on sharp
   turns and when a pillar is getting close.
4. **No stalling.** Very small wheel speeds are lifted to the minimum working speed, so the motors don't
   flick on and off.
5. **Line lost.** For a short moment (0.35 s) it keeps the last steering. After that it turns toward
   the side where the line was last seen, sweeping left and right with longer sweeps each time. It
   stops if the line isn't found in 15 s.

## Pillar-Avoidance Method

1. **Notice the pillar.** The ultrasonic sensor must read under **35 cm twice in a row**
   (or under 10 cm once) before the robot reacts.
2. **Look at it.** The robot stops and the servo tilts the camera up so the pillar is in view.
3. **Identify the colour.** The YOLOv8 model (`best.onnx`, classes `green`, `red`, `other`) checks
   several frames. A colour needs **3 votes out of 5 frames** to count. An HSV colour method is also
   built in (`COLOR_METHOD = "HSV"`) as a backup that needs no model.
4. **Go around it.** The camera tilts back down, then a timed move:
   - **Red → pass on the RIGHT**: turn right, drive past, turn left.
   - **Green → pass on the LEFT**: turn left, drive past, turn right.
5. **Back to the line.** The robot drives forward until the line is seen in 3 frames, then goes back to
   line following. If the line is not found, it searches toward the side the line should be on
   (left after a red pillar, right after a green one).
6. **Next pillar.** New pillars are ignored for 2 s after a move, then detection starts again, so
   the robot can handle many pillars in one run.

If the colour can't be identified, the robot stops safely. It starts again by itself once the path is
clear and the line is visible.

## Tuning

| Setting | Default | Meaning |
|---|---|---|
| `BASE_SPEED` | 45 | Normal driving speed |
| `KP`, `KD` | 35, 2.5 | Steering strength / damping (lower KP = less swaying) |
| `BLACK_V_MAX` | 130 | Line darkness threshold (raise if the line is missed) |
| `OBSTACLE_DISTANCE` | 35 cm | When to stop and check a pillar |
| `SERVO_DOWN_ANGLE` / `SERVO_UP_ANGLE` | 90 / 110 | Camera angles for line / pillar |
| `YOLO_CONFIDENCE` | 0.45 | Minimum detection confidence |
| `TURN_OUT_TIME`, `PASS_TIME`, `TURN_IN_TIME` | 0.5, 0.9, 0.5 s | Avoidance move timing |
| `CLEAR_TIME` | 0.8 s | Forward time to find the line after passing |

## Reference

- Red and Green Object Detection (YOLOv8): https://theara-seng.github.io/posts/2026-01-01-object_detection
