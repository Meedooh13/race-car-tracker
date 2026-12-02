"""
Lap timing logic - pure Python, no YOLO / OpenCV needed.
This is the part your professor will ask about, so it is kept
separate from the video code and fully testable.

How it works
------------
* A virtual finish line is a single coordinate:
  - horizontal line: line_position is a Y value in pixels
  - vertical line:   line_position is an X value in pixels
* For each tracked car (track_id from ByteTrack) we remember which
  side of the line its centre was on last frame.
* A lap is counted ONLY when the centre crosses in the race
  direction:
  - horizontal: top (-1) -> bottom (+1)
  - vertical:   left (-1) -> right (+1)
  Crossing backwards does NOT count - this stops a car wiggling
  on the line from making phantom laps.
* Cooldown / debounce: after a crossing we ignore new crossings
  for `cooldown_seconds` (default 4s). This stops one crossing
  being counted twice when the box jitters.
* First crossing starts the clock. Every later crossing in the
  race direction finishes a lap:
  lap_time = crossing_time - lap_start_time

Ranking: most laps first. If laps are tied, the car that
completed its last lap earliest is ahead.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field


@dataclass
class CarState:
    track_id: int
    last_side: int | None = None          # -1, +1, or None (not seen yet)
    last_cross_time: float | None = None  # time of last counted crossing
    lap_start_time: float | None = None   # time the current lap started
    laps: int = 0
    lap_times: list = field(default_factory=list)
    finish_position: int | None = None    # race mode: P1, P2... in crossing order
    finish_time: float | None = None      # race mode: timestamp of the finish crossing

    @property
    def last_lap(self) -> float | None:
        return self.lap_times[-1] if self.lap_times else None

    @property
    def best_lap(self) -> float | None:
        return min(self.lap_times) if self.lap_times else None

    @property
    def total_time(self) -> float | None:
        """Time from first crossing to last crossing, or None."""
        if self.lap_start_time is None or self.last_cross_time is None:
            return None
        return self.last_cross_time - self.lap_start_time


class LapTimer:
    def __init__(
        self,
        line_position: float | None = None,
        orientation: str = "horizontal",
        cooldown_seconds: float = 4.0,
        line_points: tuple | None = None,
        race_mode: bool = False,
    ):
        """line_points: (x1, y1, x2, y2) in pixels, for orientation='diagonal'.
        race_mode: first forward crossing counts as a FINISH (P1, P2...)
        instead of just starting the lap clock - for a video where each
        car crosses the line only once, like an F1 finish-line clip."""
        if orientation not in ("horizontal", "vertical", "diagonal"):
            raise ValueError("orientation must be 'horizontal', 'vertical' or 'diagonal'")
        if orientation == "diagonal" and not line_points:
            raise ValueError("diagonal orientation needs line_points=(x1, y1, x2, y2)")
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be >= 0")
        self.line_position = float(line_position) if line_position is not None else None
        self.orientation = orientation
        self.cooldown_seconds = float(cooldown_seconds)
        self.line_points = line_points
        self.race_mode = bool(race_mode)
        self.cars: dict = {}
        self._next_finish_position = 1

    # -- internal helpers -------------------------------------------------
    def _side(self, centre) -> int:
        """-1 on one side of the line, +1 on the other.
        centre is a float for horizontal/vertical, (cx, cy) for diagonal."""
        if self.orientation == "diagonal":
            cx, cy = float(centre[0]), float(centre[1])
            x1, y1, x2, y2 = self.line_points
            # Cross product (P2-P1) x (point-P1): sign = which side.
            cross = (x2 - x1) * (cy - y1) - (y2 - y1) * (cx - x1)
            return -1 if cross < 0 else +1
        return -1 if centre < self.line_position else +1

    def _is_forward_crossing(self, prev_side: int, new_side: int) -> bool:
        # Race direction is -1 -> +1 for both orientations.
        return prev_side == -1 and new_side == +1

    # -- public API -------------------------------------------------------
    def update(self, track_id: int, centre, timestamp: float) -> dict | None:
        """
        Feed one detection for one car in one frame.

        centre:    centre coordinate along the crossing axis
                   (centre-y for a horizontal line, centre-x for vertical,
                   (cx, cy) tuple for a diagonal line)
        timestamp: time in seconds (frame_number / fps)

        Returns a dict describing a completed lap / finish, or None.
        Lap mode: {"track_id": 3, "lap": 2, "lap_time": 12.34}
        Race mode: {"track_id": 3, "finish_position": 1, "finish_time": 2.34}
        """
        car = self.cars.get(track_id)
        if car is None:
            car = CarState(track_id=track_id)
            self.cars[track_id] = car

        new_side = self._side(centre)

        # First time we see this car: just remember the side.
        if car.last_side is None:
            car.last_side = new_side
            return None

        # No crossing, or a backwards crossing: only update the side.
        if not self._is_forward_crossing(car.last_side, new_side):
            car.last_side = new_side
            return None

        # Forward crossing - check the cooldown.
        if (
            car.last_cross_time is not None
            and (timestamp - car.last_cross_time) < self.cooldown_seconds
        ):
            car.last_side = new_side
            return None

        # This is a real crossing.
        car.last_side = new_side
        car.last_cross_time = float(timestamp)

        # Race mode: first crossing IS the finish. Position is crossing order.
        if self.race_mode:
            if car.finish_position is None:
                car.finish_position = self._next_finish_position
                self._next_finish_position += 1
                car.finish_time = float(timestamp)
                car.laps = 1
                car.lap_start_time = float(timestamp)
                return {"track_id": track_id,
                        "finish_position": car.finish_position,
                        "finish_time": car.finish_time}
            return None

        # First crossing: start the clock, lap 0 is not finished yet.
        if car.lap_start_time is None:
            car.lap_start_time = float(timestamp)
            return None

        # Later crossing: finish a lap.
        lap_time = float(timestamp - car.lap_start_time)
        # Guard against a nonsense (negative / tiny) lap from bad timestamps.
        if lap_time <= 0:
            return None
        car.laps += 1
        car.lap_times.append(lap_time)
        car.lap_start_time = float(timestamp)
        return {"track_id": track_id, "lap": car.laps, "lap_time": lap_time}

    def get_car(self, track_id: int) -> CarState | None:
        return self.cars.get(track_id)

    def leaderboard(self) -> list:
        """
        Sorted list of dicts, position 1 first.
        Gap is seconds behind the leader's last completed lap time
        (0.0 for the leader, None if a car has no finished lap yet).
        """
        cars = list(self.cars.values())
        if self.race_mode:
            # Leaderboard only shows cars AFTER they cross the finish line.
            # Cars still racing are not listed at all - no Laps:0 / Last:-- rows.
            cars = [c for c in cars if c.finish_position is not None]
            # Finished cars first, in finish order (P1, P2...); unfinished last.
            cars.sort(
                key=lambda c: (
                    c.finish_position if c.finish_position is not None else 999,
                    c.last_cross_time if c.last_cross_time is not None else float("inf"),
                )
            )
        else:
            # Most laps first, then earliest last-crossing time.
            cars.sort(
                key=lambda c: (
                    -c.laps,
                    c.last_cross_time if c.last_cross_time is not None else float("inf"),
                )
            )
        leader_laps = cars[0].laps if cars else 0
        leader_last = cars[0].last_cross_time if cars else None

        board = []
        for pos, car in enumerate(cars, start=1):
            gap = None
            if leader_last is not None and car.last_cross_time is not None:
                # Laps behind count as a big gap; time behind within the same lap count.
                lap_gap = (leader_laps - car.laps) * 1000.0  # keeps ordering clear
                gap = lap_gap + (car.last_cross_time - leader_last)
                if pos == 1:
                    gap = 0.0
            board.append(
                {
                    "position": car.finish_position if (self.race_mode and car.finish_position is not None) else pos,
                    "track_id": car.track_id,
                    "laps": car.laps,
                    "last_lap": car.last_lap,
                    "best_lap": car.best_lap,
                    "gap": gap,
                    "finish_position": car.finish_position,
                    "finish_time": car.finish_time,
                }
            )
        return board

    def to_csv(self, path: str) -> None:
        """Write one row per car: id, laps, best lap, last lap, all lap times."""
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["track_id", "laps", "best_lap_s", "last_lap_s", "lap_times_s"])
            for row in self.leaderboard():
                car = self.cars[row["track_id"]]
                w.writerow(
                    [
                        row["track_id"],
                        row["laps"],
                        f"{car.best_lap:.3f}" if car.best_lap is not None else "",
                        f"{car.last_lap:.3f}" if car.last_lap is not None else "",
                        ";".join(f"{t:.3f}" for t in car.lap_times),
                    ]
                )
