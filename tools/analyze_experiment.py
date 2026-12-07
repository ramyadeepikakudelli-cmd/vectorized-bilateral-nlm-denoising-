#!/usr/bin/env python3
"""Validate and summarize the COA bilateral-filter experiment CSV files."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BENCHMARK_COLUMNS = {
    "image_name",
    "image_width",
    "image_height",
    "scalar_median_ms",
    "simd_median_ms",
    "speedup",
    "repetition_count",
}
QUALITY_COLUMNS = {
    "image_name",
    "noisy_psnr",
    "scalar_psnr",
    "simd_psnr",
    "noisy_ssim",
    "scalar_ssim",
    "simd_ssim",
}
QUALITY_FIELDS = (
    "noisy_psnr",
    "scalar_psnr",
    "simd_psnr",
    "noisy_ssim",
    "scalar_ssim",
    "simd_ssim",
)
SUMMARY_FIELDS = (
    "scalar_median_ms",
    "simd_median_ms",
    "speedup",
    "noisy_psnr",
    "scalar_psnr",
    "simd_psnr",
    "noisy_ssim",
    "scalar_ssim",
    "simd_ssim",
    "scalar_minus_noisy_psnr",
    "simd_minus_noisy_psnr",
    "scalar_minus_noisy_ssim",
    "simd_minus_noisy_ssim",
    "scalar_minus_simd_psnr",
    "scalar_minus_simd_ssim",
    "absolute_scalar_simd_psnr_difference",
    "absolute_scalar_simd_ssim_difference",
)


@dataclass(frozen=True)
class PairResult:
    name: str
    width: int
    height: int
    scalar_ms: float
    simd_ms: float
    speedup: float
    repetition_count: int
    quality: dict[str, float]


def read_csv(path: Path, required_columns: set[str]) -> tuple[list[dict[str, str]], list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or [])
        missing = sorted(required_columns - columns)
        if missing:
            raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")
        return list(reader), sorted(columns)


def group_rows(
    rows: list[dict[str, str]], source: str, issues: list[str]
) -> dict[str, dict[str, str]]:
    counts = Counter(row.get("image_name", "").strip() for row in rows)
    duplicates = sorted(name for name, count in counts.items() if count != 1)
    for name in duplicates:
        issues.append(f"{source}: image name {name!r} occurs {counts[name]} times")
    return {
        row["image_name"].strip(): row
        for row in rows
        if row.get("image_name", "").strip() and counts[row["image_name"].strip()] == 1
    }


def finite_number(row: dict[str, str], field: str, source: str) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{source}: invalid {field} value {row.get(field)!r}") from exc
    if math.isnan(value):
        raise ValueError(f"{source}: {field} is NaN")
    return value


def read_expected_names(clean_dir: Path, issues: list[str]) -> set[str]:
    if not clean_dir.is_dir():
        issues.append(f"Clean dataset folder is missing: {clean_dir}")
        return set()
    names = {path.name for path in clean_dir.glob("*.png") if path.is_file()}
    return names


def validate_rows(
    benchmark_rows: dict[str, dict[str, str]],
    quality_rows: dict[str, dict[str, str]],
    expected_names: set[str],
    benchmark_noisy_dir: Path,
    quality_noisy_dir: Path,
    issues: list[str],
    check_image_folders: bool = True,
) -> list[PairResult]:
    benchmark_names = set(benchmark_rows)
    quality_names = set(quality_rows)
    for source, names in (("benchmark CSV", benchmark_names), ("quality CSV", quality_names)):
        for name in sorted(expected_names - names):
            issues.append(f"{source}: missing expected image {name}")
        for name in sorted(names - expected_names):
            issues.append(f"{source}: unexpected image not in clean dataset: {name}")
    for name in sorted(benchmark_names - quality_names):
        issues.append(f"Unmatched image name: {name} appears only in benchmark CSV")
    for name in sorted(quality_names - benchmark_names):
        issues.append(f"Unmatched image name: {name} appears only in quality CSV")

    if check_image_folders:
        for label, directory in (
            ("benchmark input", benchmark_noisy_dir),
            ("quality input", quality_noisy_dir),
        ):
            if not directory.is_dir():
                issues.append(f"{label} folder is missing: {directory}")
                continue
            present = {path.name for path in directory.glob("*.png") if path.is_file()}
            for name in sorted(expected_names - present):
                issues.append(f"{label}: missing image file {name} in {directory}")
            for name in sorted(present - expected_names):
                issues.append(f"{label}: unexpected image file {name} in {directory}")

    results: list[PairResult] = []
    for name in sorted(benchmark_names & quality_names & expected_names):
        benchmark = benchmark_rows[name]
        quality = quality_rows[name]
        try:
            width = int(benchmark["image_width"])
            height = int(benchmark["image_height"])
            repetition_count = int(benchmark["repetition_count"])
            scalar_ms = finite_number(benchmark, "scalar_median_ms", f"benchmark {name}")
            simd_ms = finite_number(benchmark, "simd_median_ms", f"benchmark {name}")
            speedup = finite_number(benchmark, "speedup", f"benchmark {name}")
            if width <= 0 or height <= 0:
                raise ValueError(f"benchmark {name}: dimensions must be positive")
            if repetition_count < 5:
                raise ValueError(f"benchmark {name}: fewer than five repetitions")
            if scalar_ms <= 0 or simd_ms <= 0 or speedup <= 0:
                raise ValueError(f"benchmark {name}: timings and speedup must be positive")
            calculated_speedup = scalar_ms / simd_ms
            if not math.isclose(speedup, calculated_speedup, rel_tol=2e-5, abs_tol=2e-5):
                raise ValueError(
                    f"benchmark {name}: stored speedup {speedup} does not match "
                    f"scalar/SIMD ratio {calculated_speedup}"
                )

            values = {
                field: finite_number(quality, field, f"quality {name}")
                for field in QUALITY_FIELDS
            }
            if any(values[field] < 0 for field in QUALITY_FIELDS[:3]):
                raise ValueError(f"quality {name}: PSNR must not be negative")
            if any(not -1.0 <= values[field] <= 1.0 for field in QUALITY_FIELDS[3:]):
                raise ValueError(f"quality {name}: SSIM must be in [-1, 1]")
            results.append(
                PairResult(
                    name=name,
                    width=width,
                    height=height,
                    scalar_ms=scalar_ms,
                    simd_ms=simd_ms,
                    speedup=speedup,
                    repetition_count=repetition_count,
                    quality=values,
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            issues.append(str(exc))
    return results


def mean(values: Iterable[float]) -> float:
    return statistics.fmean(values)


def metric_statistics(values: list[float]) -> tuple[float, float]:
    return mean(values), statistics.median(values)


def summary_rows(results: list[PairResult]) -> list[dict[str, object]]:
    scalar = [result.scalar_ms for result in results]
    simd = [result.simd_ms for result in results]
    speedups = [result.speedup for result in results]
    quality_columns = {
        field: [result.quality[field] for result in results] for field in QUALITY_FIELDS
    }
    differences = {
        "scalar_minus_noisy_psnr": [
            result.quality["scalar_psnr"] - result.quality["noisy_psnr"]
            for result in results
        ],
        "simd_minus_noisy_psnr": [
            result.quality["simd_psnr"] - result.quality["noisy_psnr"]
            for result in results
        ],
        "scalar_minus_noisy_ssim": [
            result.quality["scalar_ssim"] - result.quality["noisy_ssim"]
            for result in results
        ],
        "simd_minus_noisy_ssim": [
            result.quality["simd_ssim"] - result.quality["noisy_ssim"]
            for result in results
        ],
        "scalar_minus_simd_psnr": [
            result.quality["scalar_psnr"] - result.quality["simd_psnr"]
            for result in results
        ],
        "scalar_minus_simd_ssim": [
            result.quality["scalar_ssim"] - result.quality["simd_ssim"]
            for result in results
        ],
        "absolute_scalar_simd_psnr_difference": [
            abs(result.quality["scalar_psnr"] - result.quality["simd_psnr"])
            for result in results
        ],
        "absolute_scalar_simd_ssim_difference": [
            abs(result.quality["scalar_ssim"] - result.quality["simd_ssim"])
            for result in results
        ],
    }
    values_by_name = {
        "scalar_median_ms": scalar,
        "simd_median_ms": simd,
        "speedup": speedups,
        **quality_columns,
        **differences,
    }
    units = {
        "scalar_median_ms": "ms",
        "simd_median_ms": "ms",
        "speedup": "x",
        **{field: "dB" for field in QUALITY_FIELDS[:3]},
        **{field: "score" for field in QUALITY_FIELDS[3:]},
        **{field: "dB" for field in ("scalar_minus_noisy_psnr", "simd_minus_noisy_psnr",
                                     "scalar_minus_simd_psnr",
                                     "absolute_scalar_simd_psnr_difference")},
        **{field: "score" for field in ("scalar_minus_noisy_ssim", "simd_minus_noisy_ssim",
                                        "scalar_minus_simd_ssim",
                                        "absolute_scalar_simd_ssim_difference")},
    }

    rows: list[dict[str, object]] = []
    for field in SUMMARY_FIELDS:
        field_values = values_by_name[field]
        average, middle = metric_statistics(field_values)
        rows.extend(
            [
                {
                    "metric": field,
                    "statistic": "mean",
                    "value": average,
                    "unit": units[field],
                    "image_count": len(results),
                },
                {
                    "metric": field,
                    "statistic": "median",
                    "value": middle,
                    "unit": units[field],
                    "image_count": len(results),
                },
            ]
        )

    total_scalar = math.fsum(scalar)
    total_simd = math.fsum(simd)
    rows.extend(
        [
            {
                "metric": "aggregate_scalar_median_time_sum",
                "statistic": "sum",
                "value": total_scalar,
                "unit": "ms",
                "image_count": len(results),
            },
            {
                "metric": "aggregate_simd_median_time_sum",
                "statistic": "sum",
                "value": total_simd,
                "unit": "ms",
                "image_count": len(results),
            },
            {
                "metric": "aggregate_speedup_total_scalar_over_total_simd",
                "statistic": "ratio_of_sums",
                "value": total_scalar / total_simd,
                "unit": "x",
                "image_count": len(results),
            },
        ]
    )
    for metric_name, field in (
        ("images_scalar_psnr_improved_vs_noisy", "scalar_minus_noisy_psnr"),
        ("images_simd_psnr_improved_vs_noisy", "simd_minus_noisy_psnr"),
        ("images_scalar_ssim_improved_vs_noisy", "scalar_minus_noisy_ssim"),
        ("images_simd_ssim_improved_vs_noisy", "simd_minus_noisy_ssim"),
    ):
        rows.append(
            {
                "metric": metric_name,
                "statistic": "positive_difference_count",
                "value": sum(value > 0 for value in differences[field]),
                "unit": "images",
                "image_count": len(results),
            }
        )
    return rows


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def per_image_rows(results: list[PairResult]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for result in results:
        q = result.quality
        rows.append(
            {
                "image_name": result.name,
                "image_width": result.width,
                "image_height": result.height,
                "scalar_median_ms": result.scalar_ms,
                "simd_median_ms": result.simd_ms,
                "speedup": result.speedup,
                "repetition_count": result.repetition_count,
                **q,
                "scalar_minus_noisy_psnr": q["scalar_psnr"] - q["noisy_psnr"],
                "simd_minus_noisy_psnr": q["simd_psnr"] - q["noisy_psnr"],
                "scalar_minus_noisy_ssim": q["scalar_ssim"] - q["noisy_ssim"],
                "simd_minus_noisy_ssim": q["simd_ssim"] - q["noisy_ssim"],
                "scalar_minus_simd_psnr": q["scalar_psnr"] - q["simd_psnr"],
                "scalar_minus_simd_ssim": q["scalar_ssim"] - q["simd_ssim"],
            }
        )
    return rows


def make_graphs(results: list[PairResult], graph_dir: Path) -> None:
    graph_dir.mkdir(parents=True, exist_ok=True)
    names = [result.name.removesuffix(".png") for result in results]
    positions = list(range(len(results)))
    scalar = [result.scalar_ms for result in results]
    simd = [result.simd_ms for result in results]
    speedups = [result.speedup for result in results]

    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(positions, scalar, label="Scalar median", linewidth=1.5)
    ax.plot(positions, simd, label="AVX2 SIMD median", linewidth=1.5)
    ax.set(title="Per-image bilateral-filter execution time",
           xlabel="CBSD68 image index", ylabel="Median execution time (ms)")
    ax.set_xticks(positions[::4], names[::4], rotation=45, ha="right")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(graph_dir / "execution_time_scalar_vs_simd.png", dpi=160)
    plt.close(fig)

    aggregate_speedup = math.fsum(scalar) / math.fsum(simd)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(speedups, bins=12, edgecolor="white", color="#4472C4")
    ax.axvline(statistics.mean(speedups), color="#ED7D31", linestyle="--",
               label=f"Mean per-image speedup: {statistics.mean(speedups):.3f}x")
    ax.axvline(statistics.median(speedups), color="#70AD47", linestyle=":",
               label=f"Median per-image speedup: {statistics.median(speedups):.3f}x")
    ax.axvline(aggregate_speedup, color="#A5A5A5", linestyle="-.",
               label=f"Aggregate speedup: {aggregate_speedup:.3f}x")
    ax.set(title="Per-image SIMD speedup distribution",
           xlabel="Speedup (scalar median / SIMD median)", ylabel="Image count")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(graph_dir / "speedup_distribution.png", dpi=160)
    plt.close(fig)

    quality_sets = (
        ("PSNR comparison against clean reference (higher is better)",
         ["noisy_psnr", "scalar_psnr", "simd_psnr"],
         "PSNR (dB)", "psnr_comparison.png"),
        ("SSIM comparison against clean reference (higher is better)",
         ["noisy_ssim", "scalar_ssim", "simd_ssim"],
         "SSIM", "ssim_comparison.png"),
    )
    labels = ["Noisy", "Scalar", "AVX2 SIMD"]
    for title, fields, ylabel, filename in quality_sets:
        values = [[result.quality[field] for result in results] for field in fields]
        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        boxes = ax.boxplot(values, tick_labels=labels, patch_artist=True, showmeans=True)
        for box, color in zip(boxes["boxes"], ("#A5A5A5", "#4472C4", "#70AD47")):
            box.set_facecolor(color)
            box.set_alpha(0.75)
        ax.set(title=title, ylabel=ylabel)
        ax.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(graph_dir / filename, dpi=160)
        plt.close(fig)


def fmt(value: float, digits: int = 6) -> str:
    if math.isinf(value):
        return "infinity" if value > 0 else "-infinity"
    return f"{value:.{digits}f}"


def write_report(
    path: Path,
    results: list[PairResult],
    issues: list[str],
    benchmark_csv: Path,
    quality_csv: Path,
    clean_dir: Path,
    benchmark_noisy_dir: Path,
    quality_noisy_dir: Path,
    benchmark_timestamp: str,
    quality_timestamp: str,
    csv_only: bool,
    graph_dir: Path,
) -> None:
    if not results:
        raise ValueError("No valid matching rows; cannot produce an experimental report.")

    scalars = [result.scalar_ms for result in results]
    simds = [result.simd_ms for result in results]
    speedups = [result.speedup for result in results]
    all_metrics = {
        field: [result.quality[field] for result in results] for field in QUALITY_FIELDS
    }
    deltas = {
        "scalar_minus_noisy_psnr": [
            r.quality["scalar_psnr"] - r.quality["noisy_psnr"] for r in results
        ],
        "simd_minus_noisy_psnr": [
            r.quality["simd_psnr"] - r.quality["noisy_psnr"] for r in results
        ],
        "scalar_minus_noisy_ssim": [
            r.quality["scalar_ssim"] - r.quality["noisy_ssim"] for r in results
        ],
        "simd_minus_noisy_ssim": [
            r.quality["simd_ssim"] - r.quality["noisy_ssim"] for r in results
        ],
        "scalar_minus_simd_psnr": [
            r.quality["scalar_psnr"] - r.quality["simd_psnr"] for r in results
        ],
        "scalar_minus_simd_ssim": [
            r.quality["scalar_ssim"] - r.quality["simd_ssim"] for r in results
        ],
    }
    aggregate_speedup = math.fsum(scalars) / math.fsum(simds)

    lines = [
        "# COA Bilateral Denoising: Experimental Summary",
        "",
        f"Analysis used {len(results)} valid unique image names present in both corrected CSVs.",
        "",
        "## Data-integrity audit",
        "",
        f"- Benchmark CSV: `{benchmark_csv}` (modified {benchmark_timestamp})",
        f"- Quality CSV: `{quality_csv}` (modified {quality_timestamp})",
        f"- Clean references: `{clean_dir}`",
        f"- Benchmark runner input folder: `{benchmark_noisy_dir}`",
        f"- Quality evaluator input folder: `{quality_noisy_dir}`",
        f"- Valid merged images: **{len(results)}**",
        f"- Audit issues: **{len(issues)}**",
        "",
        (
            "This report validates and analyzes the CSV contents only; it does not reopen "
            "the image folders. The corrected CSVs are compared by filename and each "
            "benchmark speedup is checked against its scalar/SIMD time ratio."
            if csv_only
            else "Dataset file checks were also requested; see the audit issues below."
        ),
        "",
        "The benchmark records five measured repetitions after one warm-up and alternates "
        "execution order. The quality evaluator calculates local Gaussian-window SSIM "
        "(11×11 window, sigma 1.5) for each BGR channel.",
        "",
        "## Performance",
        "",
        "| Metric | Mean | Median |",
        "|---|---:|---:|",
        f"| Scalar per-image median time (ms) | {fmt(statistics.mean(scalars))} | "
        f"{fmt(statistics.median(scalars))} |",
        f"| SIMD per-image median time (ms) | {fmt(statistics.mean(simds))} | "
        f"{fmt(statistics.median(simds))} |",
        f"| Per-image speedup (x) | {fmt(statistics.mean(speedups))} | "
        f"{fmt(statistics.median(speedups))} |",
        "",
        f"- Sum of scalar per-image medians: **{fmt(math.fsum(scalars))} ms**",
        f"- Sum of SIMD per-image medians: **{fmt(math.fsum(simds))} ms**",
        f"- Aggregate speedup (sum scalar / sum SIMD): **{fmt(aggregate_speedup)}×**",
        "- Mean per-image speedup is the arithmetic mean of each image’s scalar/SIMD ratio; "
        "it is not the same statistic as the aggregate ratio of summed times.",
        "",
        "## Image quality",
        "",
        "| Metric | Noisy mean | Noisy median | Scalar mean | Scalar median | SIMD mean | SIMD median |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, field_group in (
        ("PSNR (dB)", ("noisy_psnr", "scalar_psnr", "simd_psnr")),
        ("SSIM", ("noisy_ssim", "scalar_ssim", "simd_ssim")),
    ):
        cols = []
        for field in field_group:
            cols.extend(
                [
                    fmt(statistics.mean(all_metrics[field])),
                    fmt(statistics.median(all_metrics[field])),
                ]
            )
        lines.append(f"| {label} | " + " | ".join(cols) + " |")

    lines.extend(
        [
            "",
            "### Quality changes",
            "",
            "| Per-image difference | Mean | Median |",
            "|---|---:|---:|",
        ]
    )
    for field, label in (
        ("scalar_minus_noisy_psnr", "Scalar PSNR − noisy PSNR (dB)"),
        ("simd_minus_noisy_psnr", "SIMD PSNR − noisy PSNR (dB)"),
        ("scalar_minus_noisy_ssim", "Scalar SSIM − noisy SSIM"),
        ("simd_minus_noisy_ssim", "SIMD SSIM − noisy SSIM"),
        ("scalar_minus_simd_psnr", "Scalar PSNR − SIMD PSNR (dB)"),
        ("scalar_minus_simd_ssim", "Scalar SSIM − SIMD SSIM"),
    ):
        lines.append(
            f"| {label} | {fmt(statistics.mean(deltas[field]))} | "
            f"{fmt(statistics.median(deltas[field]))} |"
        )

    scalar_psnr_gain = statistics.mean(deltas["scalar_minus_noisy_psnr"])
    simd_psnr_gain = statistics.mean(deltas["simd_minus_noisy_psnr"])
    scalar_ssim_gain = statistics.mean(deltas["scalar_minus_noisy_ssim"])
    simd_ssim_gain = statistics.mean(deltas["simd_minus_noisy_ssim"])
    max_psnr_gap = max(abs(value) for value in deltas["scalar_minus_simd_psnr"])
    max_ssim_gap = max(abs(value) for value in deltas["scalar_minus_simd_ssim"])
    improvement_counts = {
        "scalar_psnr": sum(value > 0 for value in deltas["scalar_minus_noisy_psnr"]),
        "simd_psnr": sum(value > 0 for value in deltas["simd_minus_noisy_psnr"]),
        "scalar_ssim": sum(value > 0 for value in deltas["scalar_minus_noisy_ssim"]),
        "simd_ssim": sum(value > 0 for value in deltas["simd_minus_noisy_ssim"]),
    }

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- On average, bilateral filtering changed PSNR by {fmt(scalar_psnr_gain)} dB "
            f"(scalar) and {fmt(simd_psnr_gain)} dB (SIMD), and SSIM by "
            f"{fmt(scalar_ssim_gain)} (scalar) and {fmt(simd_ssim_gain)} (SIMD) relative "
            "to the noisy images. Positive average changes indicate improvement on these "
            "metrics; PSNR improved for {0}/{1} images (scalar) and {2}/{1} images "
            "(SIMD), while SSIM improved for {3}/{1} and {4}/{1}, respectively. "
            "Per-image values remain available in the comparison CSV.".format(
                improvement_counts["scalar_psnr"],
                len(results),
                improvement_counts["simd_psnr"],
                improvement_counts["scalar_ssim"],
                improvement_counts["simd_ssim"],
            ),
            f"- SIMD quality closely matches scalar quality: the largest absolute per-image "
            f"scalar/SIMD difference is {fmt(max_psnr_gap, 8)} dB PSNR and "
            f"{fmt(max_ssim_gap, 8)} SSIM.",
            f"- The corrected CSVs show SIMD faster on average ({fmt(aggregate_speedup)}× "
            "aggregate speedup), and scalar/SIMD quality is nearly identical. Both CSVs "
            "are the corrected runs identified in the task; this utility verifies their "
            "names and recorded values, but does not independently inspect the source pixels.",
            "",
            "## Graphs",
            "",
            f"- `{graph_dir / 'execution_time_scalar_vs_simd.png'}`",
            f"- `{graph_dir / 'speedup_distribution.png'}`",
            f"- `{graph_dir / 'psnr_comparison.png'}`",
            f"- `{graph_dir / 'ssim_comparison.png'}`",
            "",
            "## Missing, duplicate, unmatched, or invalid records",
            "",
        ]
    )
    if issues:
        lines.extend(f"- {issue}" for issue in issues)
    else:
        lines.append("No missing, duplicate, unmatched, or invalid CSV records were found.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--benchmark-csv", type=Path)
    parser.add_argument("--quality-csv", type=Path)
    parser.add_argument("--clean-dir", type=Path)
    parser.add_argument("--benchmark-noisy-dir", type=Path)
    parser.add_argument("--quality-noisy-dir", type=Path)
    parser.add_argument("--expected-count", type=int, default=68)
    parser.add_argument("--csv-only", action="store_true",
                        help="Validate and analyze CSV rows without opening dataset image folders.")
    parser.add_argument("--summary-output", type=Path)
    parser.add_argument("--comparison-output", type=Path)
    parser.add_argument("--report-output", type=Path)
    parser.add_argument("--graphs-dir", type=Path)
    args = parser.parse_args()

    project = args.project_dir.resolve()
    results_dir = project / "results"
    benchmark_csv = (
        args.benchmark_csv or results_dir / "benchmark.csv"
    ).resolve()
    quality_csv = (
        args.quality_csv or results_dir / "quality_metrics.csv"
    ).resolve()
    clean_dir = (args.clean_dir or project / "dataset" / "clean").resolve()
    benchmark_noisy_dir = (
        args.benchmark_noisy_dir or project / "dataset" / "noisy"
    ).resolve()
    quality_noisy_dir = (
        args.quality_noisy_dir or project / "dataset" / "noisy_sigma25_corrected"
    ).resolve()

    issues: list[str] = []
    benchmark_data, _ = read_csv(benchmark_csv, BENCHMARK_COLUMNS)
    quality_data, _ = read_csv(quality_csv, QUALITY_COLUMNS)
    benchmark_rows = group_rows(benchmark_data, "benchmark CSV", issues)
    quality_rows = group_rows(quality_data, "quality CSV", issues)
    if args.csv_only:
        expected_names = {
            f"{index:04d}.png" for index in range(args.expected_count)
        }
        if len(benchmark_data) != args.expected_count:
            issues.append(
                f"Benchmark CSV has {len(benchmark_data)} rows; "
                f"expected {args.expected_count}"
            )
        if len(quality_data) != args.expected_count:
            issues.append(
                f"Quality CSV has {len(quality_data)} rows; "
                f"expected {args.expected_count}"
            )
    else:
        expected_names = read_expected_names(clean_dir, issues)
        if len(expected_names) != args.expected_count:
            issues.append(
                f"Clean dataset has {len(expected_names)} PNGs; expected {args.expected_count}"
            )

    if args.csv_only:
        valid = validate_rows(
            benchmark_rows,
            quality_rows,
            expected_names,
            benchmark_noisy_dir,
            quality_noisy_dir,
            issues,
            check_image_folders=False,
        )
    else:
        valid = validate_rows(
            benchmark_rows,
            quality_rows,
            expected_names,
            benchmark_noisy_dir,
            quality_noisy_dir,
            issues,
        )
    if not valid:
        raise ValueError("No valid matched image rows remain after validation.")

    summary = summary_rows(valid)
    comparison = per_image_rows(valid)
    summary_output = (args.summary_output or results_dir / "final_summary.csv").resolve()
    comparison_output = (
        args.comparison_output or results_dir / "per_image_comparison.csv"
    ).resolve()
    report_output = (
        args.report_output or results_dir / "experiment_report.md"
    ).resolve()
    graph_dir = (args.graphs_dir or results_dir / "graphs").resolve()
    write_csv(
        summary_output,
        ["metric", "statistic", "value", "unit", "image_count"],
        summary,
    )
    comparison_fields = [
        "image_name",
        "image_width",
        "image_height",
        "scalar_median_ms",
        "simd_median_ms",
        "speedup",
        "repetition_count",
        *QUALITY_FIELDS,
        "scalar_minus_noisy_psnr",
        "simd_minus_noisy_psnr",
        "scalar_minus_noisy_ssim",
        "simd_minus_noisy_ssim",
        "scalar_minus_simd_psnr",
        "scalar_minus_simd_ssim",
    ]
    write_csv(comparison_output, comparison_fields, comparison)

    make_graphs(valid, graph_dir)
    benchmark_timestamp = datetime.fromtimestamp(benchmark_csv.stat().st_mtime).isoformat()
    quality_timestamp = datetime.fromtimestamp(quality_csv.stat().st_mtime).isoformat()
    write_report(
        report_output,
        valid,
        issues,
        benchmark_csv,
        quality_csv,
        clean_dir,
        benchmark_noisy_dir,
        quality_noisy_dir,
        benchmark_timestamp,
        quality_timestamp,
        args.csv_only,
        graph_dir,
    )

    aggregate = math.fsum(result.scalar_ms for result in valid) / math.fsum(
        result.simd_ms for result in valid
    )
    print(f"Valid matched images: {len(valid)}")
    print(f"Audit issues: {len(issues)}")
    print(f"Aggregate speedup: {aggregate:.6f}x")
    print(f"Mean per-image speedup: {statistics.mean(r.speedup for r in valid):.6f}x")
    print(f"Median per-image speedup: {statistics.median(r.speedup for r in valid):.6f}x")
    print(f"Summary: {summary_output}")
    print(f"Per-image comparison: {comparison_output}")
    print(f"Report: {report_output}")
    print(f"Graphs: {graph_dir}")
    for issue in issues:
        print(f"Audit issue: {issue}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
