from datetime import datetime

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill


def save_report(registered, present, path):
    # registered: {name: course}   present: {name: (time, confidence)}
    wb = Workbook()
    ws = wb.active
    ws.title = "Attendance"

    ws.append(["Name", "Course", "Status", "Time", "Confidence"])
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="305496")
        cell.alignment = Alignment(horizontal="center")

    for name, course in sorted(registered.items()):
        if name in present:
            seen_at, confidence = present[name]
            ws.append([name, course, "Present", seen_at.strftime("%Y-%m-%d %H:%M:%S"),
                       f"{confidence * 100:.1f}%"])
        else:
            ws.append([name, course, "Absent", "", ""])

    for column, width in zip("ABCDE", (22, 22, 12, 22, 14)):
        ws.column_dimensions[column].width = width

    wb.save(path)
