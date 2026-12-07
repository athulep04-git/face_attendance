import time
from datetime import datetime

import cv2

import config
from src.attendance_log import save_attendance_log
from src.excel_report import save_report
from src.face_engine import (detect_faces, draw_face_label, draw_message,
                             get_embedding, open_camera, recognizer)
from src.knn_model import KNNFaceModel, predict_face
from src.people import load_people

# Load the saved model and names.
if not config.KNN_MODEL_PATH.exists():
    raise RuntimeError("No trained model found. Run register.py and train.py first.")
knn_model = KNNFaceModel.load(config.KNN_MODEL_PATH)
people = knn_model.people
registered = load_people()

present = {}   # name -> (first time seen, best confidence)
recognition_streaks = {name: 0 for name in people}
candidate_seen_at = {}

camera = open_camera()
try:
    end_time = time.time() + config.SESSION_SECONDS
    stopped = False
    while time.time() < end_time and not stopped:
        ok, frame = camera.read()
        if not ok:
            continue

        recognized_this_frame = {}
        for face in detect_faces(frame):
            embedding = get_embedding(recognizer.alignCrop(frame, face))
            name, confidence = predict_face(knn_model, embedding, people, config.CONFIDENCE_THRESHOLD)
            color = (0, 170, 0) if name != "Unknown" else (0, 0, 255)
            draw_face_label(frame, face, f"{name} {confidence * 100:.1f}%", color)
            if name != "Unknown":
                recognized_this_frame[name] = max(
                    confidence, recognized_this_frame.get(name, 0.0))

        for name in people:
            if name not in recognized_this_frame:
                recognition_streaks[name] = 0
                candidate_seen_at.pop(name, None)
                continue

            confidence = recognized_this_frame[name]
            if name in present:
                if confidence > present[name][1]:
                    present[name] = (present[name][0], confidence)
                continue

            if recognition_streaks[name] == 0:
                candidate_seen_at[name] = datetime.now()
            recognition_streaks[name] += 1
            if recognition_streaks[name] >= config.RECOGNITION_CONFIRMATION_FRAMES:
                seen_at = candidate_seen_at[name]
                present[name] = (seen_at, confidence)
                print(f"Present: {name} at {seen_at:%Y-%m-%d %H:%M:%S} "
                      f"({confidence * 100:.1f}%)")

        seconds_left = int(end_time - time.time())
        draw_message(frame, f"Present: {len(present)}/{len(registered)}   |   {seconds_left}s left   |   q = stop")
        cv2.imshow("Attendance", frame)
        stopped = cv2.waitKey(1) & 0xFF == ord("q")
finally:
    camera.release()
    cv2.destroyAllWindows()

config.ATTENDANCE_DIR.mkdir(parents=True, exist_ok=True)
session_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
report_path = config.ATTENDANCE_DIR / f"attendance_{session_timestamp}.xlsx"
log_path = config.ATTENDANCE_DIR / f"attendance_log_{session_timestamp}.csv"
save_report(registered, present, report_path)
save_attendance_log(registered, present, log_path)

print("\nATTENDANCE SUMMARY")
print(f"Present: {len(present)} | Absent: {len(registered) - len(present)}")
print("Report saved to", report_path)
print("Attendance log saved to", log_path)
