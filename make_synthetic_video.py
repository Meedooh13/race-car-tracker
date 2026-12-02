"""
Make a synthetic test video - no real race clip needed.

Draws 3 coloured rectangles ("cars") driving top -> bottom, crossing
a horizontal line at y=360 again and again, at different speeds.
Use it to check the overlay / video writing works before you have
a real clip. The rectangles are NOT real cars, so YOLO will not
detect them as cars - this video tests the video pipeline, not
the detector. For detector testing use a real race clip or a
webcam pointed at toy cars.

Run:
    python make_synthetic_video.py
    # makes synthetic_race.mp4 (640x720, 30 fps, 20 seconds)
"""
import cv2
import numpy as np

W, H = 640, 720
FPS = 30
SECONDS = 20
LINE_Y = 360

# (x, speed px/frame, colour BGR, name)
CARS = [
    (120, 6, (0, 0, 255), "Car 1"),
    (300, 4, (255, 0, 0), "Car 2"),
    (480, 5, (0, 255, 0), "Car 3"),
]


def main():
    out = cv2.VideoWriter("synthetic_race.mp4",
                          cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    y = [80, 200, 320]
    for f in range(FPS * SECONDS):
        frame = np.full((H, W, 3), 30, dtype=np.uint8)
        # track lanes
        for x in (120, 300, 480):
            cv2.line(frame, (x, 0), (x, H), (80, 80, 80), 2)
        # finish line
        cv2.line(frame, (0, LINE_Y), (W, LINE_Y), (0, 255, 0), 3)
        cv2.putText(frame, "FINISH", (12, LINE_Y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        for i, (x, speed, colour, name) in enumerate(CARS):
            y[i] += speed
            if y[i] > H + 40:
                y[i] = -40
            cv2.rectangle(frame, (x - 35, int(y[i]) - 20), (x + 35, int(y[i]) + 20),
                          colour, -1)
            cv2.putText(frame, name, (x - 30, int(y[i]) - 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        out.write(frame)
    out.release()
    print("Wrote synthetic_race.mp4 - 640x720, 30fps, 20s, 3 cars crossing y=360")


if __name__ == "__main__":
    main()
