import csv


def save_attendance_log(registered, present, path):
    with path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["Name", "Course", "Status", "Timestamp", "Confidence"])
        for name, course in sorted(registered.items()):
            if name in present:
                seen_at, confidence = present[name]
                writer.writerow([
                    name,
                    course,
                    "Present",
                    seen_at.strftime("%Y-%m-%d %H:%M:%S"),
                    f"{confidence * 100:.1f}%",
                ])
            else:
                writer.writerow([name, course, "Absent", "", ""])
