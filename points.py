import cv2

points = []

def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"Point added: {(x, y)}")

cap = cv2.VideoCapture("Videos/video4.mp4")

ret, frame = cap.read()
cap.release()

cv2.namedWindow("Select Lane Points")
cv2.setMouseCallback("Select Lane Points", mouse_callback)

while True:
    temp = frame.copy()
    scale = 0.9
    h, w = frame.shape[:2]
    new_w = int(scale * w)
    new_h = int(scale * h)
    temp = cv2.resize(temp, (new_w, new_h), interpolation=cv2.INTER_AREA)
    for i in range(len(points) - 1):
        cv2.line(temp, points[i], points[i + 1], (0, 255, 0), 2)
    for p in points:
        cv2.circle(temp, p, 4, (0, 0, 255), -1)

    cv2.imshow("Select Lane Points", temp)

    key = cv2.waitKey(1)
    if key == ord("q"):
        break

cv2.destroyAllWindows()

print("Final polyline points:", points)
