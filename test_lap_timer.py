"""
Tests for lap_timer.py - run without YOLO / OpenCV / video:
    python test_lap_timer.py

These are the exact cases to show in the discussion if asked
"how do you know the lap counting is correct?"
"""
from lap_timer import LapTimer


def test_one_lap():
    # Horizontal line at y=100. Car crosses top -> bottom at t=10 (starts clock),
    # then again at t=22 (finishes lap 1 in 12s).
    t = LapTimer(line_position=100, orientation="horizontal", cooldown_seconds=4.0)
    assert t.update(1, 50, 0.0) is None    # above line, first seen
    assert t.update(1, 150, 10.0) is None  # first crossing: starts lap, no lap yet
    assert t.update(1, 50, 15.0) is None   # back above (new lap in progress)
    lap = t.update(1, 150, 22.0)           # second crossing: lap done
    assert lap == {"track_id": 1, "lap": 1, "lap_time": 12.0}, lap
    assert t.get_car(1).best_lap == 12.0
    print("PASS test_one_lap")


def test_backwards_crossing_does_not_count():
    t = LapTimer(line_position=100, orientation="horizontal", cooldown_seconds=4.0)
    t.update(2, 150, 0.0)   # below line first
    assert t.update(2, 50, 5.0) is None  # bottom -> top = backwards, no lap
    assert t.get_car(2).laps == 0
    print("PASS test_backwards_crossing_does_not_count")


def test_cooldown_stops_double_count():
    # Box jitters across the line twice within 4s: only the first counts.
    t = LapTimer(line_position=100, orientation="horizontal", cooldown_seconds=4.0)
    t.update(3, 50, 0.0)
    t.update(3, 150, 10.0)  # starts lap
    t.update(3, 50, 11.0)
    assert t.update(3, 150, 12.0) is None  # 2s after last crossing -> ignored
    t.update(3, 50, 20.0)
    lap = t.update(3, 150, 22.0)  # 12s after last crossing -> counts
    assert lap is not None and lap["lap"] == 1, lap
    print("PASS test_cooldown_stops_double_count")


def test_leaderboard_order():
    t = LapTimer(line_position=100, orientation="horizontal", cooldown_seconds=1.0)
    # Car 1 does 2 laps, car 2 does 1 lap -> car 1 leads.
    # Each car needs: first-seen, crossing (starts clock), back,
    # crossing (lap 1), back, crossing (lap 2) - so 6 timestamps for 2 laps.
    for tid, times in [(1, [0, 10, 15, 25, 30, 40]), (2, [0, 10, 15, 25])]:
        # times are alternating sides: 50, 150, 50, 150 ...
        side = 50
        for ts in times:
            t.update(tid, side, float(ts))
            side = 150 if side == 50 else 50
    board = t.leaderboard()
    assert board[0]["track_id"] == 1 and board[0]["laps"] == 2, board
    assert board[1]["track_id"] == 2 and board[1]["laps"] == 1, board
    print("PASS test_leaderboard_order")


def test_diagonal_race_mode():
    # F1 finish clip: line from (48, 443) to (960, 189) in 960x540.
    # Car A crosses at t=2.3, Car B at t=3.4 -> P1 Car A, P2 Car B.
    pts = (48, 443, 960, 189)
    t = LapTimer(orientation="diagonal", line_points=pts, race_mode=True, cooldown_seconds=1.0)
    # Car 7: above line (200, 100) -> below line (500, 400)
    assert t.update(7, (200, 100), 0.0) is None
    fin = t.update(7, (500, 400), 2.3)
    assert fin == {"track_id": 7, "finish_position": 1, "finish_time": 2.3}, fin
    # Car 9: same path, later
    assert t.update(9, (200, 100), 0.5) is None
    fin = t.update(9, (500, 400), 3.4)
    assert fin == {"track_id": 9, "finish_position": 2, "finish_time": 3.4}, fin
    board = t.leaderboard()
    assert board[0]["track_id"] == 7 and board[0]["position"] == 1, board
    assert board[1]["track_id"] == 9 and board[1]["position"] == 2, board
    # Race mode: cars that have NOT crossed yet must not appear at all.
    t2 = LapTimer(orientation="diagonal", line_points=pts, race_mode=True, cooldown_seconds=1.0)
    t2.update(7, (200, 100), 0.0)  # seen, above line, not finished
    t2.update(9, (200, 100), 0.5)
    assert t2.leaderboard() == [], t2.leaderboard()
    print("PASS test_diagonal_race_mode")


def test_vertical_line():
    t = LapTimer(line_position=200, orientation="vertical", cooldown_seconds=4.0)
    assert t.update(5, 100, 0.0) is None
    assert t.update(5, 300, 10.0) is None  # first crossing starts lap
    assert t.update(5, 100, 15.0) is None
    lap = t.update(5, 300, 24.0)
    assert lap is not None and lap["lap_time"] == 14.0, lap
    print("PASS test_vertical_line")


if __name__ == "__main__":
    test_one_lap()
    test_backwards_crossing_does_not_count()
    test_cooldown_stops_double_count()
    test_leaderboard_order()
    test_vertical_line()
    test_diagonal_race_mode()
    print("\nAll 6 lap-timer tests passed.")
