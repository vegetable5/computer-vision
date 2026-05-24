import numpy as np
import imutils
import cv2

# --- Config ---
PROTOTXT  = "MobileNetSSD_deploy.prototxt.txt"
MODEL     = "MobileNetSSD_deploy.caffemodel"
VIDEO     = "Video_0.mp4"   # set to 0 for webcam
CONFIDENCE_THRESHOLD = 0.5
SMOOTH_ALPHA  = 0.4  # lower = smoother, more lag
CONFIRM_FRAMES = 3   # frames to confirm appear/disappear

CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
    "dog", "horse", "motorbike", "person", "pottedplant", "sheep",
    "sofa", "train", "tvmonitor"
]
PERSON_IDX = CLASSES.index("person")


def iou(a, b):
    xa = max(a[0], b[0]); ya = max(a[1], b[1])
    xb = min(a[2], b[2]); yb = min(a[3], b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0


class Track:
    def __init__(self, box):
        self.box     = np.array(box, dtype=float)
        self.hits    = 1
        self.misses  = 0
        self.visible = False

    def update(self, box):
        self.box = SMOOTH_ALPHA * np.array(box) + (1 - SMOOTH_ALPHA) * self.box
        self.hits  += 1
        self.misses = 0
        if self.hits >= CONFIRM_FRAMES:
            self.visible = True

    def mark_missed(self):
        self.misses += 1
        self.hits = 0
        if self.misses >= CONFIRM_FRAMES:
            self.visible = False

    def is_dead(self):
        return self.misses >= CONFIRM_FRAMES * 2

    def draw(self, frame):
        if not self.visible:
            return
        x1, y1, x2, y2 = self.box.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        y_text = y1 - 10 if y1 - 10 > 10 else y1 + 20
        cv2.putText(frame, "Person", (x1, y_text),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)


net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL)
cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    raise IOError("Cannot open video source.")

tracks = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = imutils.resize(frame, width=800)
    (h, w) = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5
    )
    net.setInput(blob)
    detections = net.forward()

    raw_boxes = []
    for i in np.arange(0, detections.shape[2]):
        conf = detections[0, 0, i, 2]
        cls  = int(detections[0, 0, i, 1])
        if conf < CONFIDENCE_THRESHOLD or cls != PERSON_IDX:
            continue
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        raw_boxes.append(box.astype(int).tolist())

    matched = [False] * len(raw_boxes)
    for track in tracks:
        best_iou, best_j = 0, -1
        for j, box in enumerate(raw_boxes):
            score = iou(track.box.astype(int).tolist(), box)
            if score > best_iou:
                best_iou, best_j = score, j
        if best_j >= 0 and best_iou > 0.3:
            track.update(raw_boxes[best_j])
            matched[best_j] = True
        else:
            track.mark_missed()

    for j, box in enumerate(raw_boxes):
        if not matched[j]:
            tracks.append(Track(box))

    tracks = [t for t in tracks if not t.is_dead()]

    for track in tracks:
        track.draw(frame)

    cv2.imshow("Person Detector", frame)
    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        break

cap.release()
cv2.destroyAllWindows()