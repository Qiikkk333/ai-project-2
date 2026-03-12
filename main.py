import cv2
import json

from pipeline.video_reader import VideoReader
from pipeline.inference_pipeline import InferencePipeline


video_path = "data/raw_videos/test3.mp4"

reader = VideoReader(video_path)
pipeline = InferencePipeline()

frame_id = 0

while True:

    ret, frame = reader.read()

    if not ret:
        break

    frame = pipeline.process_frame(frame, frame_id)

    cv2.imshow("SEIVR++", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    frame_id += 1

cv2.destroyAllWindows()

events = pipeline.event_engine.event_store.get_all()

print("\n===== STORED EVENTS =====\n")

for e in events:
    print(e)


# -------- SAVE EVENTS TO JSON --------
with open("events.json", "w") as f:
    json.dump(events, f, indent=4)

print("\n events.json saved successfully")