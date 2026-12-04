"""Xuất Hình 3.2, 4.3 và 4.4 từ các bảng trong báo cáo Word."""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

FOLDER = Path(__file__).resolve().parent
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
IMAGES = ("A", "B", "C")
COLORS = ("#26619C", "#BB4F22", "#16806D")


def read_tables(report):
    with ZipFile(report) as archive:
        document = ET.fromstring(archive.read("word/document.xml"))
    tables = {}
    for table in document.findall(".//w:tbl", NS):
        rows = [
            [
                "".join(t.text or "" for t in cell.findall(".//w:t", NS))
                for cell in row.findall("w:tc", NS)
            ]
            for row in table.findall("w:tr", NS)
        ]
        if rows:
            tables[tuple(rows[0])] = rows[1:]
    return tables


def number(text):
    return float(text.replace(",", "."))


def save(fig, name):
    for suffix in ("png", "svg"):
        fig.savefig(FOLDER / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cuda(rows):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    positions = range(len(rows))
    for column, offset, label, color in (
        (1, -0.19, "CUDA cơ sở", COLORS[0]),
        (2, 0.19, "CUDA theo block", COLORS[1]),
    ):
        bars = ax.bar(
            [i + offset for i in positions],
            [number(row[column]) for row in rows],
            width=0.38, label=label, color=color,
        )
        ax.bar_label(bars, labels=[row[column] for row in rows], padding=3, fontsize=9)
    ax.set_xticks(list(positions), [f"Ảnh {row[0]}" for row in rows])
    ax.set_ylabel("Trung vị compute_ms (ms)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    save(fig, "hinh_3_2_cuda_truoc_sau")


def plot_times(rows):
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    positions = range(len(rows))
    for column, (image, color) in enumerate(zip(IMAGES, COLORS), 1):
        ax.barh(
            [i + (column - 2) * 0.23 for i in positions],
            [number(row[column]) for row in rows],
            height=0.22, color=color, label=f"Ảnh {image}",
        )
    ax.set_yticks(list(positions), [row[0] for row in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Trung vị compute_ms (ms)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    save(fig, "hinh_4_3_thoi_gian_cpu_gpu")


def plot_speedup(rows):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.7), layout="constrained")
    for ax, runtime, resource in zip(axes, ("OpenMP", "MPI"), ("Số luồng", "Số tiến trình")):
        group = sorted(
            (row for row in rows if row[0].startswith(runtime + " ")),
            key=lambda row: int(row[0].split()[-1]),
        )
        counts = [int(row[0].split()[-1]) for row in group]
        for column, (image, color, marker, linestyle) in enumerate(
            zip(IMAGES, COLORS, ("o", "s", "^"), ("-", "--", ":")), 1
        ):
            speeds = [number(row[column].split("/", 1)[0].strip()) for row in group]
            ax.plot(counts, speeds, marker=marker, linestyle=linestyle,
                    color=color, label=f"Ảnh {image}")
        ax.set_title(runtime)
        ax.set_xlabel(resource)
        ax.set_xticks(counts)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
        ax.grid(alpha=0.22)
    axes[0].set_ylabel("Độ tăng tốc S(p) (lần)")
    axes[1].set_ylabel("Độ tăng tốc S(p) (lần)")
    axes[0].legend(frameon=False, loc="upper left")
    save(fig, "hinh_4_4_speedup_openmp_mpi")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bao-cao", type=Path, default=FOLDER.parent / "BAO_CAO_HPC_KMEANS_RGB.docx",
        help="Đường dẫn tới báo cáo Word chứa Bảng 3.1, 4.4 và 4.6.",
    )
    args = parser.parse_args()
    try:
        tables = read_tables(args.bao_cao)
        cuda = tables["Ảnh", "Cơ sở (ms)", "Theo block (ms)", "Tỷ số"]
        times = tables["Cấu hình", "A (ms)", "B (ms)", "C (ms)"]
        speedup = tables["Cấu hình", "A: S / E", "B: S / E", "C: S / E"]
        plot_cuda(cuda)
        plot_times(times)
        plot_speedup(speedup)
    except (OSError, BadZipFile, ET.ParseError, KeyError, ValueError) as exc:
        parser.exit(1, f"Không tạo được biểu đồ từ {args.bao_cao}: {exc}\n")
    print(f"Đã xuất 3 biểu đồ (PNG và SVG) vào {FOLDER}")


if __name__ == "__main__":
    main()
