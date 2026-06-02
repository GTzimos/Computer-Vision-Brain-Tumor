"""Generate plots from pytest results (test_results.xml + coverage.json)."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

XML_PATH = Path("results/test_results.xml")
COV_PATH = Path("results/coverage.json")
OUT_DIR  = Path("results/plots")

PLT_COLORS = {
    "passed":  "#2a9d8f",
    "failed":  "#e63946",
    "skipped": "#e9c46a",
    "config":  "#457b9d",
    "data":    "#f4a261",
    "utils":   "#2a9d8f",
}

plt.rcParams.update({
    "figure.dpi": 150,
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

FILE_LABEL = {
    "tests.test_config": "test_config.py",
    "tests.test_data":   "test_data.py",
    "tests.test_utils":  "test_utils.py",
}

FILE_COLOR = {
    "tests.test_config": PLT_COLORS["config"],
    "tests.test_data":   PLT_COLORS["data"],
    "tests.test_utils":  PLT_COLORS["utils"],
}


def load_data():
    tree = ET.parse(XML_PATH)
    root = tree.getroot()
    suite = root.find("testsuite") or root

    tests = []
    for case in suite.iter("testcase"):
        status = "passed"
        if case.find("failure") is not None:
            status = "failed"
        elif case.find("skipped") is not None:
            status = "skipped"
        tests.append({
            "file":   case.attrib["classname"],
            "name":   case.attrib["name"],
            "time":   float(case.attrib["time"]),
            "status": status,
        })

    with open(COV_PATH) as f:
        cov = json.load(f)

    return tests, suite.attrib, cov


# ─────────────────────────────────────────────
# 1. Summary — overall pass/fail donut + counts
# ─────────────────────────────────────────────
def plot_summary(tests: list, suite_attr: dict) -> None:
    passed  = sum(1 for t in tests if t["status"] == "passed")
    failed  = sum(1 for t in tests if t["status"] == "failed")
    skipped = sum(1 for t in tests if t["status"] == "skipped")
    total   = len(tests)
    total_time = float(suite_attr["time"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Test Suite Summary", fontsize=14, fontweight="bold")

    # Donut
    ax = axes[0]
    sizes  = [x for x in [passed, failed, skipped] if x > 0]
    labels = [l for l, x in zip(["Passed", "Failed", "Skipped"], [passed, failed, skipped]) if x > 0]
    colors = [PLT_COLORS["passed"], PLT_COLORS["failed"], PLT_COLORS["skipped"]][:len(sizes)]
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors,
        autopct="%1.0f%%", startangle=90,
        wedgeprops={"width": 0.55, "edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 11},
    )
    for at in autotexts:
        at.set_fontsize(12)
        at.set_fontweight("bold")
    ax.text(0, 0, f"{total}\ntests", ha="center", va="center",
            fontsize=13, fontweight="bold", color="#333333")
    ax.set_title("Overall Result", fontsize=11)

    # Stats table
    ax = axes[1]
    ax.axis("off")
    rows = [
        ["Total tests",    str(total)],
        ["Passed ✓",       str(passed)],
        ["Failed ✗",       str(failed)],
        ["Skipped",        str(skipped)],
        ["Total time",     f"{total_time:.2f}s"],
        ["Avg time/test",  f"{total_time/total*1000:.1f}ms"],
    ]
    col_labels = ["Metric", "Value"]
    tbl = ax.table(
        cellText=rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(12)
    tbl.scale(1.4, 2.0)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_facecolor("#457b9d")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f0f4f8")
        else:
            cell.set_facecolor("white")
        if c == 1 and r == 2 and failed > 0:
            cell.set_facecolor("#fde8ea")
        if c == 1 and r == 1 and passed == total:
            cell.set_facecolor("#e6f7f5")
    ax.set_title("Statistics", fontsize=11, pad=20)

    fig.tight_layout()
    out = OUT_DIR / "test_summary.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────
# 2. Per-file breakdown — pass counts + timing
# ─────────────────────────────────────────────
def plot_per_file(tests: list) -> None:
    files = list(FILE_LABEL.keys())
    file_tests = {f: [t for t in tests if t["file"] == f] for f in files}

    counts  = [len(file_tests[f]) for f in files]
    passed  = [sum(1 for t in file_tests[f] if t["status"] == "passed") for f in files]
    times   = [sum(t["time"] for t in file_tests[f]) * 1000 for f in files]
    labels  = [FILE_LABEL[f] for f in files]
    colors  = [FILE_COLOR[f] for f in files]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Results per Test File", fontsize=14, fontweight="bold")

    x = np.arange(len(files))
    w = 0.45

    # Test counts
    ax = axes[0]
    bars_total  = ax.bar(x - w/2, counts, width=w, color=[c + "55" for c in colors],
                         edgecolor=colors, linewidth=1.5, label="Total")
    bars_passed = ax.bar(x + w/2, passed, width=w, color=colors,
                         edgecolor="white", linewidth=0.5, label="Passed")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Number of Tests")
    ax.set_title("Tests per File", fontsize=11)
    ax.set_ylim(0, max(counts) + 3)
    ax.legend(fontsize=9)
    for bar, val in zip(bars_total, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                str(val), ha="center", va="bottom", fontsize=10, color="#555")
    for bar, val in zip(bars_passed, passed):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f"✓{val}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    # Execution time
    ax = axes[1]
    bars = ax.bar(labels, times, color=colors, edgecolor="white", linewidth=0.5, width=0.5)
    ax.set_ylabel("Execution Time (ms)")
    ax.set_title("Execution Time per File", fontsize=11)
    for bar, val in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}ms", ha="center", va="bottom", fontsize=10)

    fig.tight_layout()
    out = OUT_DIR / "test_per_file.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────
# 3. Individual test timing — horizontal bars
# ─────────────────────────────────────────────
def plot_test_timing(tests: list) -> None:
    tests_sorted = sorted(tests, key=lambda t: t["time"], reverse=True)
    names  = [t["name"].replace("[", "\n[") for t in tests_sorted]
    times  = [t["time"] * 1000 for t in tests_sorted]
    colors = [FILE_COLOR[t["file"]] for t in tests_sorted]

    fig, ax = plt.subplots(figsize=(11, 9))
    fig.suptitle("Individual Test Execution Times", fontsize=14, fontweight="bold")

    y = np.arange(len(names))
    bars = ax.barh(y, times, color=colors, height=0.65, edgecolor="white", linewidth=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Time (ms)")
    ax.invert_yaxis()

    for bar, val in zip(bars, times):
        ax.text(val + 0.2, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}ms", va="center", fontsize=8, color="#444")

    legend_patches = [
        mpatches.Patch(color=PLT_COLORS["config"], label="test_config.py"),
        mpatches.Patch(color=PLT_COLORS["data"],   label="test_data.py"),
        mpatches.Patch(color=PLT_COLORS["utils"],  label="test_utils.py"),
    ]
    ax.legend(handles=legend_patches, fontsize=9, loc="lower right")

    fig.tight_layout()
    out = OUT_DIR / "test_timing.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────
# 4. Code coverage
# ─────────────────────────────────────────────
def plot_coverage(cov: dict) -> None:
    files = {k: v for k, v in cov["files"].items() if v["summary"]["num_statements"] > 0}

    labels   = [Path(k).name for k in files]
    covered  = [v["summary"]["covered_lines"]  for v in files.values()]
    missing  = [v["summary"]["missing_lines"]  for v in files.values()]
    pct      = [v["summary"]["percent_covered"] for v in files.values()]
    total_pct = cov["totals"]["percent_covered"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"Code Coverage — {total_pct:.0f}% Overall", fontsize=14, fontweight="bold")

    x = np.arange(len(labels))
    w = 0.5

    # Stacked bar: covered vs missing
    ax = axes[0]
    ax.bar(x, covered, width=w, color="#2a9d8f", label="Covered", edgecolor="white")
    ax.bar(x, missing, width=w, bottom=covered, color="#e63946", alpha=0.7,
           label="Missing", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Lines")
    ax.set_title("Covered vs Missing Lines", fontsize=11)
    ax.legend(fontsize=9)
    for i, (c, m) in enumerate(zip(covered, missing)):
        total = c + m
        ax.text(i, total + 0.3, str(total), ha="center", fontsize=10, color="#555")

    # Coverage percentage
    ax = axes[1]
    bar_colors = ["#2a9d8f" if p == 100 else "#f4a261" if p >= 80 else "#e63946" for p in pct]
    bars = ax.bar(labels, pct, color=bar_colors, width=w, edgecolor="white")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Coverage %")
    ax.set_title("Coverage % per Module", fontsize=11)
    ax.axhline(100, color="#aaaaaa", linestyle="--", alpha=0.5)
    for bar, val in zip(bars, pct):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{val:.0f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")

    fig.tight_layout()
    out = OUT_DIR / "test_coverage.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tests, suite_attr, cov = load_data()

    print("Generating test plots...")
    plot_summary(tests, suite_attr)
    plot_per_file(tests)
    plot_test_timing(tests)
    plot_coverage(cov)

    print(f"\nAll test plots saved to: {OUT_DIR}/")
    print("  test_summary.png   — overall pass/fail donut + statistics")
    print("  test_per_file.png  — test counts & timing per file")
    print("  test_timing.png    — execution time per individual test")
    print("  test_coverage.png  — code coverage per module")


if __name__ == "__main__":
    main()
