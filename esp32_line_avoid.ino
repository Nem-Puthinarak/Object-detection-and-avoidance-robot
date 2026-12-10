// ESP32 - 4 motors, camera servo, ultrasonic
// In : DRIVE,left,right (-100..100) | FORWARD/BACKWARD/LEFT/RIGHT,speed | STOP,0 | SERVO,angle
// Out: DIST,cm (0 = no echo)

const int PWM_FREQ = 20000;
const int PWM_RES = 8;

struct Motor {
  int dir1, dir2, pwmPin, ch;
  bool inverted;
};

Motor motors[4] = {
  {25, 26, 33, 4, false},  // M1 left
  {32, 27, 14, 5, true},   // M2 left
  {21, 18, 5,  6, false},  // M3 right
  {23, 22, 19, 7, false},  // M4 right
};

const int SERVO_PIN = 13;
const int SERVO_CH = 0;
const int SERVO_FREQ = 50;
const int SERVO_RES = 16;

const int TRIG_PIN = 16;
const int ECHO_PIN = 17;
const unsigned long DIST_INTERVAL = 60;
const unsigned long ECHO_TIMEOUT = 25000;

const unsigned long CMD_TIMEOUT = 500;  // stop if the Pi goes quiet

char buf[40];
int bufLen = 0;
unsigned long lastCmd = 0;
unsigned long lastDist = 0;

void attachPwm(int pin, int ch, int freq, int res) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttachChannel(pin, freq, res, ch);
#else
  ledcSetup(ch, freq, res);
  ledcAttachPin(pin, ch);
#endif
}

void writePwm(int pin, int ch, int duty) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(pin, duty);
#else
  ledcWrite(ch, duty);
#endif
}

// speed: -100..100
void setMotor(const Motor &m, int speed) {
  if (m.inverted) speed = -speed;
  speed = constrain(speed, -100, 100);
  writePwm(m.pwmPin, m.ch, map(abs(speed), 0, 100, 0, 255));
  digitalWrite(m.dir1, speed > 0 ? HIGH : LOW);
  digitalWrite(m.dir2, speed < 0 ? HIGH : LOW);
}

void drive(int left, int right) {
  setMotor(motors[0], left);
  setMotor(motors[1], left);
  setMotor(motors[2], right);
  setMotor(motors[3], right);
}

void stopMotors() {
  drive(0, 0);
}

void setServo(int angle) {
  angle = constrain(angle, 0, 180);
  int us = map(angle, 0, 180, 500, 2500);
  writePwm(SERVO_PIN, SERVO_CH, (long)us * 65535 / 20000);
}

float readDistance() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  unsigned long t = pulseIn(ECHO_PIN, HIGH, ECHO_TIMEOUT);
  return t == 0 ? 0 : t * 0.0343 / 2.0;
}

void handleCommand(char *line) {
  char *cmd = strtok(line, ",");
  char *a = strtok(NULL, ",");
  char *b = strtok(NULL, ",");
  if (!cmd || !a) return;

  String c = String(cmd);
  c.trim();
  c.toUpperCase();
  int v1 = atoi(a);

  if (c == "SERVO") {
    setServo(v1);
    return;
  }

  lastCmd = millis();

  if (c == "DRIVE" && b)        drive(v1, atoi(b));
  else if (c == "FORWARD")      drive(v1, v1);
  else if (c == "BACKWARD")     drive(-v1, -v1);
  else if (c == "LEFT")         drive(-v1, v1);
  else if (c == "RIGHT")        drive(v1, -v1);
  else                          stopMotors();
}

void readSerial() {
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n' || ch == '\r') {
      if (bufLen > 0) {
        buf[bufLen] = '\0';
        handleCommand(buf);
        bufLen = 0;
      }
    } else if (bufLen < (int)sizeof(buf) - 1) {
      buf[bufLen++] = ch;
    }
  }
}

void setup() {
  Serial.begin(115200);

  for (const Motor &m : motors) {
    pinMode(m.dir1, OUTPUT);
    pinMode(m.dir2, OUTPUT);
    attachPwm(m.pwmPin, m.ch, PWM_FREQ, PWM_RES);
  }

  attachPwm(SERVO_PIN, SERVO_CH, SERVO_FREQ, SERVO_RES);
  setServo(90);

  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);

  stopMotors();
}

void loop() {
  readSerial();

  unsigned long now = millis();

  if (lastCmd > 0 && now - lastCmd > CMD_TIMEOUT) {
    stopMotors();
    lastCmd = 0;
  }

  if (now - lastDist >= DIST_INTERVAL) {
    lastDist = now;
    Serial.print("DIST,");
    Serial.println(readDistance(), 1);
  }
}
