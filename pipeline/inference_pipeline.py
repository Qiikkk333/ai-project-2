import cv2
import torch
import numpy as np
from torchvision import transforms
import yaml

from events.temporal_memory import PersonMemory
from models.tracking.bytetrack_tracker import SimpleTracker
from models.action.vit_action_model import ActionViT
from models.appearance.color_extractor import extract_color
from events.event_engine import EventEngine


# ---------- LOAD ZONES ----------
with open("configs/zones.yaml", "r") as f:
    zone_config = yaml.safe_load(f)

zones = {}

for name, data in zone_config["zones"].items():
    zones[name] = np.array(data["points"])


# ---------- CONSTANTS ----------
VEHICLE_CLASSES = {"car","truck","bus","motorcycle","bicycle"}


# ---------- VIT TRANSFORM ----------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])


class InferencePipeline:

    def __init__(self):

        self.tracker = SimpleTracker()

        self.prev_zone = {}
        self.entry_side = {}
        self.prev_position = {}

        self.action_model = ActionViT()
        self.event_engine = EventEngine()
        self.memory = PersonMemory()

        self.last_actions = {}
        self.last_colors = {}

        self.seen_ids = set()

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.action_model.to(self.device)


    def process_frame(self, frame, frame_id):

        tracks = self.tracker.update(frame)

        if len(tracks) == 0:
            return frame


        # ---------- FIRST PASS: COLLECT UMBRELLAS ----------
        umbrella_boxes = []

        for t in tracks:
            if t["class"] == "umbrella":
                umbrella_boxes.append(t["bbox"])


        # ---------- SECOND PASS: PROCESS OBJECTS ----------
        for t in tracks:

            if t["class"] == "umbrella":
                continue

            pid = t["id"]
            obj_class = t["class"]

            x1, y1, x2, y2 = t["bbox"]

            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            frame_width = frame.shape[1]


            # ---------- SAFE BOUNDARIES ----------
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)


            # ---------- UMBRELLA OVERLAP ----------
            if obj_class == "person":

                for ub in umbrella_boxes:

                    ux1, uy1, ux2, uy2 = ub

                    overlap = not (
                        x2 < ux1 or x1 > ux2 or
                        y2 < uy1 or y1 > uy2
                    )

                    if overlap:
                        obj_class = "person_U"
                        break


            # ---------- ZONE DETECTION (VEHICLES ONLY) ----------
            zone = "none"

            if obj_class in VEHICLE_CLASSES:

                for name, polygon in zones.items():

                    if cv2.pointPolygonTest(polygon, (center_x, center_y), False) >= 0:
                        zone = name
                        break


            # ---------- ENTRY SIDE DETECTION ----------
            if obj_class in VEHICLE_CLASSES and pid not in self.entry_side:

                if center_x < frame_width * 0.25:
                    self.entry_side[pid] = "LEFT_ENTRY"

                elif center_x > frame_width * 0.75:
                    self.entry_side[pid] = "RIGHT_ENTRY"

                else:
                    self.entry_side[pid] = "CENTER_ENTRY"


            # ---------- VEHICLE ROUTE EVENTS ----------
            if obj_class in VEHICLE_CLASSES:

                previous = self.prev_zone.get(pid)

                if previous is not None and previous != zone:

                    entry = self.entry_side.get(pid,"UNKNOWN")

                    if zone == "left_path":
                        print(f"EVENT: VEHICLE_FROM_{entry}_TURNED_LEFT | ID {pid}")

                    elif zone == "right_path":
                        print(f"EVENT: VEHICLE_FROM_{entry}_TURNED_RIGHT | ID {pid}")

                    elif zone == "straight_path":
                        print(f"EVENT: VEHICLE_FROM_{entry}_WENT_STRAIGHT | ID {pid}")

                self.prev_zone[pid] = zone


            # ---------- CROPPING ----------
            if obj_class == "person" or obj_class == "person_U":

                h = y2 - y1
                crop = frame[y1 + int(0.2*h):y2, x1:x2]

            else:

                crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                continue


            # ---------- ACTION RECOGNITION ----------
            if obj_class == "person" or obj_class == "person_U":

                tensor = transform(crop).unsqueeze(0).to(self.device)

                if frame_id % 10 == 0:

                    action = self.action_model.predict(tensor)
                    self.last_actions[pid] = action

                else:

                    action = self.last_actions.get(pid, "unknown")

            else:

                action = "vehicle"


            # ---------- VEHICLE COLOR ----------
            if obj_class in VEHICLE_CLASSES:

                if pid not in self.last_colors:

                    color = extract_color(crop)
                    self.last_colors[pid] = color

                else:

                    color = self.last_colors.get(pid, "unknown")

            else:

                color = None


            # ---------- TEMPORAL MEMORY ----------
            self.memory.update(pid, action, frame_id)


            # ---------- EVENT ENGINE ----------
            if pid not in self.seen_ids:

                self.seen_ids.add(pid)

                self.event_engine.process(
                    pid,
                    obj_class,
                    action,
                    color,
                    t["bbox"],
                    frame_id
                )


            # ---------- VISUALIZATION ----------
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

            if obj_class == "person" or obj_class == "person_U":
                label = f"{obj_class} ID {pid} {action}"

            else:
                label = f"{obj_class} ID {pid} {color} {zone}"

            cv2.putText(
                frame,
                label,
                (x1,y1-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0,255,0),
                2
            )


        return frame