"""Onboard estimates from the virtual IMU and six motor channels, in SI units."""

from dataclasses import dataclass
from math import asin, atan2, cos, sin

from poses import DEFAULT, RADIUS, UPPER

BETA = 2 * asin(DEFAULT * 0.001 / (2 * UPPER))


@dataclass(frozen=True, slots=True)
class Feedback:
    pitch: float
    roll: float
    yaw: float
    pdot: float
    gyro: tuple
    accel: tuple
    q: tuple
    dq: tuple
    tau: tuple
    legs: tuple
    wheels: tuple
    speed: float
    distance: float
    ax: float
    az: float

    @property
    def L(self):
        return 0.5 * (self.legs[0][0] + self.legs[1][0])


class Board:
    def __init__(self):
        self.speed = self.distance = 0.0

    def read(self, raw, dt, phase):
        # Order matches the sensor block in scene.xml. No free-base position or velocity.
        x, y, z, gx, gy, gz, w, i, j, k, *motor = raw.tolist()
        roll = atan2(2 * (w * i + j * k), 1 - 2 * (i * i + j * j))
        pitch = asin(min(1, max(-1, 2 * (w * j - k * i))))
        yaw = atan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k))
        pdot = cos(roll) * gy - sin(roll) * gz
        up = sin(roll) * y + cos(roll) * z
        ax = cos(pitch) * x + sin(pitch) * up
        az = cos(pitch) * up - sin(pitch) * x
        q, dq, tau = tuple(motor[:6]), tuple(motor[6:12]), tuple(motor[12:])
        legs = []
        wheels = []
        rolling = 0.0
        for a, s in ((0, 1), (3, -1)):
            h, b = s * q[a], s * q[a + 1]
            dh, db = s * dq[a], s * dq[a + 1]
            beta = (BETA + b) / 2
            L = 2 * UPPER * sin(beta)
            J = UPPER * cos(beta)
            rate = J * db
            theta = -h - 0.5 * b - pitch
            omega = -dh - 0.5 * db - pdot
            rim = RADIUS * (pdot + dh + db - s * dq[a + 2])
            wheels.append(rim)
            legs.append((L, rate, theta, omega, J))
            # Loaded rolling radius measured on level ground (soft tyre contact).
            rolling += 0.5 * (rim * (0.03539 / RADIUS) - rate * sin(theta) - L * cos(theta) * omega)
        # Complementary speed observer. During the tuck the housing has settled
        # on the tread. Airborne wheels do not provide a rolling measurement.
        if dt > 0:
            self.speed += dt * ax
            if phase == "fold":
                self.speed = 0.0
            elif phase not in ("brace", "sweep", "place"):
                self.speed += 0.045 * max(-0.15, min(0.15, rolling - self.speed))
            self.distance += dt * self.speed
        return Feedback(
            pitch,
            roll,
            yaw,
            pdot,
            (gx, gy, gz),
            (x, y, z),
            q,
            dq,
            tau,
            tuple(legs),
            tuple(wheels),
            self.speed,
            self.distance,
            ax,
            az,
        )
