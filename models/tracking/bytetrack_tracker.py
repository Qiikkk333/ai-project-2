from ultralytics import YOLO


class SimpleTracker:

    def __init__(self, model="yolov8n.pt"):

        self.model = YOLO(model)

        self.class_map = {
            0: "person",
            1: "bicycle",
            2: "car",
            3: "motorcycle",
            5: "bus",
            7: "truck",
            25:"umbrella"
        }


    def update(self, frame):

        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )

        tracks = []

        for r in results:

            boxes = r.boxes

            if boxes.id is None:
                continue

            for box, track_id, cls in zip(boxes.xyxy, boxes.id, boxes.cls):

                x1, y1, x2, y2 = box.tolist()

                class_id = int(cls)

                if class_id not in self.class_map:
                    continue

                tracks.append({
                    "id": int(track_id),
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "class": self.class_map[class_id]
                })

        return tracks