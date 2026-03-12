from ultralytics import YOLO

class YOLODetector:

    def __init__(self, model="yolov8n.pt"):
        self.model = YOLO(model)

        self.allowed_classes = {
            0: "person",
            2: "car",
            3: "motorcycle",
            5: "bus",
            7: "truck",
            1: "bicycle"
        }

    def detect(self, frame):

        results = self.model(frame, verbose=False)

        detections = []

        for r in results:
            for box in r.boxes:

                cls = int(box.cls[0])

                if cls in self.allowed_classes:

                    x1,y1,x2,y2 = box.xyxy[0].tolist()

                    detections.append({
                        "bbox":[int(x1),int(y1),int(x2),int(y2)],
                        "class": self.allowed_classes[cls]
                    })

        return detections