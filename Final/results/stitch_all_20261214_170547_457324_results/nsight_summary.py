"""Tóm tắt trace Nsight Systems thành nsight_summary.csv.

Trước khi chạy, xuất mỗi báo cáo sang SQLite:
    nsys export --type sqlite -o <tên>.sqlite <tên>.nsys-rep
Cách dùng: python nsight_summary.py <thư mục chứa các tệp .sqlite>
Mỗi trace gồm 1 lượt warm-up và 5 lượt đo; bảng lấy trung bình 5 lượt đo.
"""
import collections
import csv
import sqlite3
import sys
from pathlib import Path

rows = []
for version in range(1, 7):
    con = sqlite3.connect(Path(sys.argv[1]) / f"image1_3840x2160_v{version}.sqlite")
    names = dict(con.execute("SELECT id, value FROM StringIds"))
    events = [(s, e, names[n].split("<")[0], "K", 0) for s, e, n in con.execute(
        "SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL")]
    events += [(s, e, {1: "HtoD", 2: "DtoH"}.get(k, str(k)), "C", b) for s, e, b, k in con.execute(
        "SELECT start, end, bytes, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY")]
    events.sort()
    starts = []
    for i in [i for i, x in enumerate(events) if x[2] == "rgb_to_gray"][::2]:
        while i and events[i - 1][2] == "HtoD":
            i -= 1
        starts.append(events[i][0])
    assert len(starts) == 6
    total = collections.defaultdict(float)
    for begin, stop in zip(starts[1:], starts[2:] + [float("inf")]):
        window = [x for x in events if begin <= x[0] < stop]
        cursor, previous, busy = begin, None, 0
        for s, e, name, kind, _ in window:
            if s > cursor:
                gap = (s - cursor) / 1e6
                if previous == "DtoH" and name == "blend_pixels":
                    total["gap", "DtoH → blend_pixels"] += gap
            if e > cursor:
                busy += e - max(s, cursor)
                cursor, previous = e, name
        span = (cursor - begin) / 1e6
        total["timeline", "Độ dài một lượt"] += span
        total["timeline", "GPU bận"] += busy / 1e6
        total["timeline", "GPU rảnh"] += span - busy / 1e6
        copies = [x for x in window if x[2] == "HtoD" and x[4] > 1e6]
        blur = [x for x in window if x[2].startswith(("gaussian", "rgb_to_gray"))]
        total["timeline", "H2D ảnh chồng lấp với tiền xử lý"] += sum(
            max(0, min(c[1], k[1]) - max(c[0], k[0])) for c in copies for k in blur) / 1e6
        for s, e, name, kind, _ in window:
            total["kernel" if kind == "K" else "copy", name] += (e - s) / 1e6
    total.setdefault(("gap", "DtoH → blend_pixels"), 0.0)
    rows += [(f"V{version}", group, name, round(value / 5, 4)) for (group, name), value in total.items()]

with open(Path(__file__).with_name("nsight_summary.csv"), "w", newline="", encoding="utf-8-sig") as out:
    writer = csv.writer(out)
    writer.writerow(["Phiên bản", "Nhóm", "Tên", "ms mỗi lượt"])
    writer.writerows(rows)
