import cv2
from ultralytics import YOLO
import os
import supervision as sv
import cvzone
import numpy as np
import time

polygon = np.array(
    [
        [333, 84],
        [404, 83],
        [495, 81],
        [538, 80],
        [618, 169],
        [691, 268],
        [576, 274],
        [317, 284],
        [154, 288],
        [333, 84],
    ]
)
polygon_zone = sv.PolygonZone(polygon=polygon)


download_dir = "Weights"
model_path = os.path.join(download_dir, "yolo12l.pt")

os.makedirs(download_dir, exist_ok=True)


model = YOLO(model_path)

cap = cv2.VideoCapture("Videos/video4.mp4")


box_annot = sv.DotAnnotator(
    color=sv.ColorPalette.DEFAULT,
    color_lookup=sv.ColorLookup.CLASS,
    outline_thickness=1,
    radius=3,
    position=sv.Position.BOTTOM_CENTER,
)

label_annot = sv.LabelAnnotator(
    color=sv.ColorPalette.DEFAULT,
    color_lookup=sv.ColorLookup.CLASS,
    text_position=sv.Position.TOP_CENTER,
    text_scale=0.3,
    text_padding=5,
    text_color=sv.Color.BLACK,
)


# Speed calculation params
ENTRY_Y = 80
EXIT_Y = 255
KNOWN_DISTANCE_METERS = 36  # real distance along AOI


entry_time = {}
speed_dic = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    scale = 0.9
    h, w = frame.shape[:2]
    new_w = int(scale * w)
    new_h = int(scale * h)
    frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    results = model.track(frame, persist=True, conf=0.4)

    detections = sv.Detections.from_ultralytics(results[0])

    is_detection_zone = polygon_zone.trigger(detections=detections)
    detections = detections[is_detection_zone]

    boxes = detections.xyxy
    tracker_ids = detections.tracker_id.astype(int)

    overlay = frame.copy()
    cv2.fillPoly(overlay, [polygon], color=(0, 245, 0))
    alpha = 0.2
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    centres = []
    for box, tracker_id in zip(boxes, tracker_ids):
        if tracker_id is None:
            continue

        x1, y1, x2, y2 = box
        cx = int((x1 + x2) / 2)
        cy = int(y2)
        centres.append((cx, cy))
        print(f"ID {tracker_id}: cx={cx}, cy={cy}, needs >= {EXIT_Y}")  # Add this line

        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

        cur_time = time.time()

        if ENTRY_Y <= cy <= ENTRY_Y + 10:
            if tracker_id not in entry_time:
                entry_time[tracker_id] = cur_time
                print(f"ID {tracker_id} entered at Y={cy}")  # Debug

        if cy >= EXIT_Y:
            if tracker_id in entry_time and tracker_id not in speed_dic:
                time_taken = cur_time - entry_time[tracker_id]

                speed_mps = KNOWN_DISTANCE_METERS / time_taken
                speed_kph = speed_mps * 3.6

                speed_dic[tracker_id] = speed_kph
                print(f"ID {tracker_id} speed: {speed_kph:.1f} km/h")  # Debug
            

    labels = [
        f"ID:{tracker_id if tracker_id is not None else '-'} "
        for tracker_id in detections.tracker_id
    ]

    fps = cap.get(cv2.CAP_PROP_FPS)
    cvzone.putTextRect(
        img=frame, text=f"FPS: {int(fps)}", pos=(50, 50), thickness=2, scale=2
    )
    
    y_start = 90
    line_gap = 30
    for idx, (tid, spd) in enumerate(speed_dic.items()):
        text = f"ID:{tid}  Speed:{spd:.1f} km/h"
        cvzone.putTextRect(
            img=frame,
            text=text,
            pos=(50, y_start + idx * line_gap),
            thickness=2,
            scale=0.8,
            colorR=(0, 0, 255),
        )

    annotated_frame = box_annot.annotate(scene=frame, detections=detections)
    annotated_frame = label_annot.annotate(
        scene=annotated_frame, detections=detections, labels=labels
    )

    cv2.imshow("Video", annotated_frame)
    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
