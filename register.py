import subprocess
import sys
import time

import cv2

import config
from src.face_engine import (detect_faces, draw_face_label, draw_message,
                             open_camera, recognizer)
from src.people import add_person, load_people


def ask_int(prompt, minimum, default=None):
    while True:
        answer = input(prompt).strip()
        if answer == "" and default is not None:
            return default
        if answer.isdigit() and int(answer) >= minimum:
            return int(answer)
        print(f"Please enter a whole number of at least {minimum}.")


def ask_name(person_number, used_names):
    while True:
        raw = input(f"Name of person {person_number}: ").strip()
        name = "_".join(raw.split())
        if not name or not all(ch.isalnum() or ch in "_-" for ch in name):
            print("Use letters, numbers, spaces, '-' or '_' only.")
        elif name.lower() in (used.lower() for used in used_names):
            print("That name is already used. Please type a different name.")
        else:
            return name


def ask_course():
    while True:
        course = input("Course: ").strip()
        if course:
            return course
        print("Please enter a course.")


def capture_person(name, number_of_images, gap_seconds=config.CAPTURE_GAP_SECONDS,
                   timeout_seconds=config.CAPTURE_TIMEOUT_SECONDS):
    person_dir = config.DATASET_DIR / name
    person_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    window = f"Creating dataset for: {name} (press q to stop)"
    camera = open_camera()
    try:
        # Short warm-up so the camera can adjust exposure and focus.
        stopped = False
        warm_up_end = time.time() + config.WARMUP_SECONDS
        while time.time() < warm_up_end and not stopped:
            ok, frame = camera.read()
            if not ok:
                continue
            draw_message(frame, "Get ready... look at the camera.")
            cv2.imshow(window, frame)
            stopped = cv2.waitKey(1) & 0xFF == ord("q")

        started = last_saved = time.time()
        while saved < number_of_images and not stopped:
            if time.time() - started > timeout_seconds:
                print("Time limit reached for this person.")
                break
            ok, frame = camera.read()
            if not ok:
                continue

            faces = detect_faces(frame)
            if len(faces) == 0:
                message = "No face detected - face the camera, move closer, improve lighting."
            elif len(faces) > 1:
                message = "More than one face - only ONE person should be in view."
                for face in faces:
                    draw_face_label(frame, face, "", (0, 0, 255))
            else:
                if time.time() - last_saved >= gap_seconds:
                    aligned_face = recognizer.alignCrop(frame, faces[0])
                    saved += 1
                    cv2.imwrite(str(person_dir / f"{name}_{saved:03d}.jpg"), aligned_face)
                    last_saved = time.time()
                draw_face_label(frame, faces[0], f"{name}: {saved}/{number_of_images}", (0, 170, 0))
                message = f"Saved {saved}/{number_of_images} - slowly turn your head and change expression."

            draw_message(frame, message)
            cv2.imshow(window, frame)
            stopped = cv2.waitKey(1) & 0xFF == ord("q")
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print(f"{name}: saved {saved} face images.")
    if saved < 5:
        print(f"Warning: only {saved} images for {name}. Register again for better results.")
    return saved


if __name__ == "__main__":
    num_people = ask_int("How many people do you want to register? ", minimum=1)

    used_names = list(load_people())
    dataset_counts = {}
    for number in range(1, num_people + 1):
        print(f"\n--- Person {number} of {num_people} ---")
        person_name = ask_name(number, used_names + list(dataset_counts))
        course = ask_course()
        input(f"{person_name}: sit alone in front of the camera, then press Enter to start capturing...")
        dataset_counts[person_name] = capture_person(person_name, config.IMAGES_PER_PERSON)
        add_person(person_name, course)

    print("\nDATASET SUMMARY")
    for person_name, count in dataset_counts.items():
        print(f"{person_name:20s} {count} images")
    print("Saved in:", config.DATASET_DIR)
    print("\nTraining the model...")
    subprocess.run([sys.executable, str(config.BASE_DIR / "train.py")],
                   cwd=config.BASE_DIR, check=True)
    print("\nStarting attendance...")
    subprocess.run([sys.executable, str(config.BASE_DIR / "attendance.py")],
                   cwd=config.BASE_DIR, check=True)
