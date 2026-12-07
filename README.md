# Face Attendance

Webcam face-recognition attendance using OpenCV (YuNet detection + SFace embeddings + KNN).

## Setup
```
pip install -r requirements.txt
```
Needs OpenCV 4.8+. The two ONNX models download automatically into `models/` on first run.

## Usage
1. Run `python register.py`, enter how many people, then each name and course. It captures up to 500 face images per person and saves them in `dataset/`.
2. After registration, the script automatically trains the model and starts attendance. The 3-minute session can be stopped early by pressing `q`; the Excel report and a timestamped CSV attendance log (including present/absent status) are saved to `attendance/`.
3. To run these stages separately later, use `python train.py` and `python attendance.py`.
4. A person is marked present only after the same identity is recognized for 15 consecutive frames.

## Tuning (config.py)
- `SESSION_SECONDS` – session length (default 180).
- `CONFIDENCE_THRESHOLD` – a face must score at least 70% to be recognised (default 0.70); raise it if wrong people are recognised, lower it if known people show as Unknown.
- `IMAGES_PER_PERSON` (default 500), `CAPTURE_GAP_SECONDS` (default 0.1), `RECOGNITION_CONFIRMATION_FRAMES` (default 15), `K_NEIGHBOURS`, `DETECTION_SCORE_THRESHOLD`, `CAMERA_INDEX`.

## Privacy
Face images (`dataset/`), the trained model (`models/`) and names/courses (`data/people.json`) are stored only on this computer. Delete these folders to remove all stored data. Get consent before registering anyone.
