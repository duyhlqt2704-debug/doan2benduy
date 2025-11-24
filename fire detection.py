import cv2
from ultralytics import YOLO

# 🔹 Load model (bạn có thể đổi sang 'yolov8n.pt', 'yolov8s.pt', ...)
model = YOLO(r"best2.pt")
CLS_NAMES = ['fire','smoke']
CONF_THRES = 0.1


# 🔹 Mở webcam (0 = default camera)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(source=frame, conf=CONF_THRES, imgsz=320, verbose=False)
    # results là list, cho 1 frame => results[0]
    r = results[0]

    for det in r.boxes:
        cls = int(det.cls.cpu().numpy())
        conf = float(det.conf.cpu().numpy())
        if conf < CONF_THRES:
            continue
        x1, y1, x2, y2 = map(int, det.xyxy[0].cpu().numpy())
        label = f"{CLS_NAMES[cls]} {conf:.2f}"
        color = (0,0,255) if cls==0 else (255,0,0)  # fire:red, smoke:blue (optional)
        cv2.rectangle(frame, (x1,y1),(x2,y2), color, 2)
        cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow('Fire & Smoke Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
