"""Deterministic manuscript-figure renderer for the CLSA aging analysis.

This module is deliberately analysis-free.  It reads persisted CSV/Parquet
artifacts produced by ``epigenetics.ipynb`` and turns them into the manuscript
and slide exports.  Missing inputs are fatal and point to the notebook cell
that owns the artifact.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
from textwrap import fill
import warnings
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.axis import Tick
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox


SEED = 20260903
RETINAL = "#2F5597"
EPIGENETIC = "#D97706"
NULL = "#6B7280"
REFERENCE = "#111827"
LIGHT_GRAY = "#E5E7EB"
VERY_LIGHT_GRAY = "#F3F4F6"
WHITE = "#FFFFFF"
MINUS = "\N{MINUS SIGN}"
MM_PER_INCH = 25.4
FIXED_PDF_DATE = datetime(2026, 9, 14, tzinfo=timezone.utc)

VARIABLE_LABELS = {
    "GS_EXAM_AVG_COM": "Average grip strength",
    "GS_EXAM_MAX_COM": "Maximum grip strength",
    "GS_TRIAL1_MAX_COM": "Grip strength, trial 1",
    "GS_TRIAL2_MAX_COM": "Grip strength, trial 2",
    "GS_TRIAL3_MAX_COM": "Grip strength, trial 3",
    "ICQ_CATRCT_COM": "Ever had cataracts",
    "VIS_CATRCT_COM": "Cataracts on vision testing",
    "VA_ETDRS_BOTH_NB_COM": "Bilateral ETDRS acuity",
    "VA_ETDRS_L_NB_COM": "Left-eye ETDRS acuity",
    "VA_ETDRS_L_PO_NB_COM": "Left-eye pinhole ETDRS acuity",
    "VA_ETDRS_R_NB_COM": "Right-eye ETDRS acuity",
    "VA_ETDRS_R_PO_NB_COM": "Right-eye pinhole ETDRS acuity",
    "BAL_BEST_COM": "Standing balance",
    "TON_CRF_L_COM": "Left corneal resistance factor",
    "BLD_Hgb_COM": "Hemoglobin",
    "BLD_RBC_COM": "Red-cell count",
    "BLD_Hct_COM": "Hematocrit",
    "VIS_SGHT_COM": "Self-rated eyesight",
    "CR2_FAM_ML_COM": "Meal-preparation help",
    "INT_FRQWBSTS_MCQ": "Website-access frequency",
    "CR2_DEVC_WK_COM": "Walker use",
    "CR2_FAM_AC_COM": "Help with activities",
    "SDC_FTLG_DE_COM": "German first learned at home",
    "CR2_FAM_NONE_COM": "No nonprofessional assistance",
    "CR2_FRHC_COM": "Informal home care",
    "CR2_DRMC_COM": "Main-caregiver relationship",
    "GEN_OWNAG_COM": "Self-rated healthy aging",
    "PER_SYMPAGR_MCQ": "Sympathetic and warm self-view",
    "CR2_DTHC_COM": "Formal or informal home care",
    "NUT_CHSE_NB_COM": "Regular-cheese frequency",
}


@dataclass(frozen=True)
class Profile:
    name: str
    width_in: float
    max_height_in: float
    base_font: float
    tick_font: float
    axis_font: float
    panel_font: float
    annotation_font: float
    line_width: float
    marker_size: float
    dpi: int
    formats: tuple[str, ...]
    transparent: bool
    min_font: float


PROFILES: dict[str, Profile] = {
    "publication": Profile(
        "publication",
        180 / MM_PER_INCH,
        230 / MM_PER_INCH,
        7,
        7,
        8,
        9,
        7,
        0.75,
        2,
        600,
        ("pdf", "tif"),
        False,
        6,
    ),
    "slide": Profile(
        "slide",
        8.0,
        6.0,
        11,
        10,
        11,
        14,
        10,
        1.25,
        4,
        300,
        ("png",),
        True,
        9,
    ),
}


@dataclass
class Source:
    file: str
    cell: int


@dataclass
class PanelRecord:
    panel: str
    sources: list[Source]
    n: int | None = None
    statistics: dict[str, object] = field(default_factory=dict)
    output_paths: dict[str, list[str]] = field(default_factory=dict)
    axes: list[Axes] = field(default_factory=list, repr=False)


class MissingFigureInput(FileNotFoundError):
    """Raised instead of silently omitting an unavailable manuscript panel."""


_RESOLVED_FONT: str | None = None


def resolve_font() -> str:
    """Resolve the requested manuscript font once and log the choice."""
    global _RESOLVED_FONT
    if _RESOLVED_FONT is not None:
        return _RESOLVED_FONT
    available = {entry.name for entry in fm.fontManager.ttflist}
    for candidate in ("Arial", "Helvetica", "DejaVu Sans"):
        if candidate in available:
            _RESOLVED_FONT = candidate
            break
    else:
        _RESOLVED_FONT = "DejaVu Sans"
    print(f"CLSA figure font: {_RESOLVED_FONT}")
    return _RESOLVED_FONT


def _style(profile: Profile) -> dict[str, object]:
    return {
        "font.family": "sans-serif",
        "font.sans-serif": [resolve_font(), "Helvetica", "DejaVu Sans"],
        "font.size": profile.base_font,
        "axes.labelsize": profile.axis_font,
        "axes.titlesize": profile.axis_font
        if profile.name == "publication"
        else profile.base_font,
        "xtick.labelsize": profile.tick_font,
        "ytick.labelsize": profile.tick_font,
        "legend.fontsize": profile.base_font,
        "axes.linewidth": profile.line_width,
        "lines.linewidth": profile.line_width,
        "lines.markersize": profile.marker_size,
        "patch.linewidth": profile.line_width,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "figure.facecolor": "none" if profile.transparent else "white",
        "savefig.facecolor": "none" if profile.transparent else "white",
    }


def _statistics_root(outdir: Path) -> Path:
    override = os.environ.get("CLSA_STATISTICS_ROOT")
    return Path(override) if override else Path(outdir).parent / "03_statistics"


def _read(outdir: Path, source: Source, required: Iterable[str] = ()) -> pd.DataFrame:
    path = _statistics_root(outdir) / source.file
    if not path.is_file():
        raise MissingFigureInput(
            f"Missing persisted statistics file: {path}. "
            f"Notebook cell {source.cell} must produce {source.file}."
        )
    if path.suffix.lower() == ".parquet":
        # Select only the plotted age columns from governed inputs.
        if "01_private" in Path(source.file).parts:
            if not required:
                raise ValueError(f"Select explicit plot columns for {source.file}")
            frame = pd.read_parquet(path, columns=list(required))
        else:
            frame = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported statistics format: {path}")
    replacements = {
        chr(0x80): "EUR",
        chr(0x91): "'",
        chr(0x92): "'",
        chr(0x93): '"',
        chr(0x94): '"',
        chr(0x96): "-",
        chr(0x97): "-",
    }
    for column in frame.select_dtypes(include=["object", "string"]).columns:
        frame[column] = frame[column].map(
            lambda value: "".join(
                replacements.get(char, "" if 0x80 <= ord(char) <= 0x9F else char)
                for char in str(value)
            )
            if pd.notna(value)
            else value
        )
    absent = sorted(set(required) - set(frame.columns))
    if absent:
        raise ValueError(
            f"{path} is missing required columns {absent}; source cell {source.cell}."
        )
    return frame


def _profile_height(
    profile: Profile, publication_height_mm: float, slide_height_in: float
) -> float:
    requested = (
        publication_height_mm / MM_PER_INCH
        if profile.name == "publication"
        else slide_height_in
    )
    if requested > profile.max_height_in + 1e-9:
        raise ValueError(
            f"{profile.name} height {requested:.3f} exceeds cap {profile.max_height_in:.3f}"
        )
    return requested


def _figure(
    profile: Profile, publication_height_mm: float, slide_height_in: float
) -> Figure:
    return plt.figure(
        figsize=(
            profile.width_in,
            _profile_height(profile, publication_height_mm, slide_height_in),
        ),
        layout="constrained",
    )


def _panel_letter(ax: Axes, letter: str, profile: Profile) -> Text:
    return ax.text(
        -0.13,
        1.06,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=profile.panel_font,
        fontweight="bold",
        color=REFERENCE,
        clip_on=False,
    )


def _slide_title(ax: Axes, title: str, profile: Profile) -> None:
    if profile.name == "slide":
        ax.set_title(title, fontweight="bold", loc="left", x=0.04, pad=7)


def _manuscript_heading(ax: Axes, title: str, profile: Profile, *, serif=False) -> None:
    ax.set_title(
        title, fontsize=profile.axis_font, fontweight="bold",
        fontfamily="serif" if serif else "sans-serif", pad=7,
    )


def _safe_minus(value: object) -> str:
    return str(value).replace("-", MINUS)


def fmt(value: float, kind: str, panel: bool = True) -> str:
    value = float(value)
    if kind in {"years", "mae", "rmse", "beta"}:
        text = f"{value:.2f}" if panel else f"{value:.4f}"
    elif kind in {"r2", "r", "ccc", "slope", "delta_r2"}:
        text = f"{value:.3f}" if panel else f"{value:.4f}"
    elif kind in {"p", "q"}:
        if value < 0.001:
            text = f"{value:.1e}"
        else:
            text = f"{value:.3f}"
    elif kind == "percent":
        text = f"{100 * value:.1f}%"
    elif kind == "n":
        text = f"{int(value):,}"
    else:
        text = str(value)
    return _safe_minus(text)


def _q_label(value: float) -> str:
    return "q < 0.001" if float(value) < 0.001 else f"q = {fmt(value, 'q')}"


def _plot_header(ax: Axes, lines: Sequence[str], profile: Profile) -> None:
    """Reserve space above the plot for statistics that would hide data."""
    ax.set_title(
        "\n".join(lines), loc="left", pad=5,
        fontsize=profile.annotation_font, fontweight="normal",
    )


def _add_colorbar(fig: Figure, mappable, *, ax, **kwargs):
    colorbar = fig.colorbar(mappable, ax=ax, **kwargs)
    parents = (ax,) if isinstance(ax, Axes) else tuple(ax)
    colorbar.ax._clsa_colorbar_parents = parents
    return colorbar


def _equal_limits(
    *arrays: Sequence[float], pad_fraction: float = 0.03
) -> tuple[float, float]:
    merged = np.concatenate([np.asarray(a, dtype=float) for a in arrays])
    merged = merged[np.isfinite(merged)]
    low, high = float(np.min(merged)), float(np.max(merged))
    pad = max((high - low) * pad_fraction, 0.5)
    return low - pad, high + pad


def _density_scatter(
    fig: Figure,
    ax: Axes,
    x: Sequence[float],
    y: Sequence[float],
    profile: Profile,
    xlabel: str,
    ylabel: str,
    limits: tuple[float, float] | None = None,
    *, shared_bins: bool = False, gridsize: int | None = None,
) -> mpl.collections.PolyCollection:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if limits is None:
        limits = _equal_limits(x, y)
    hb = ax.hexbin(
        x,
        y,
        gridsize=gridsize or (42 if profile.name == "publication" else 36),
        extent=(*limits, *limits) if shared_bins else None,
        mincnt=1,
        cmap="viridis",
        linewidths=0,
        rasterized=True,
    )
    ax.plot(limits, limits, linestyle="--", color=REFERENCE, linewidth=0.75)
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return hb


def _forest(
    ax: Axes,
    labels: Sequence[str],
    estimate: Sequence[float],
    low: Sequence[float],
    high: Sequence[float],
    q_values: Sequence[float] | None,
    profile: Profile,
    xlabel: str,
    color: str,
    symmetric: bool = False,
    null_band: float | None = None,
) -> None:
    labels = list(labels)
    estimate = np.asarray(estimate, float)
    low = np.asarray(low, float)
    high = np.asarray(high, float)
    y = np.arange(len(labels))[::-1]
    if null_band is not None:
        ax.axvspan(-null_band, null_band, color=VERY_LIGHT_GRAY, zorder=0)
    ax.axvline(0, linestyle="--", color=REFERENCE, linewidth=0.75, zorder=1)
    ax.errorbar(
        estimate,
        y,
        xerr=np.vstack([estimate - low, high - estimate]),
        fmt="o",
        color=color,
        ecolor=color,
        capsize=2,
        markersize=profile.marker_size,
        zorder=2,
    )
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.5, len(labels) - 0.5)
    ax.set_xlabel(xlabel)
    if symmetric:
        limit = max(abs(low.min()), abs(high.max())) * 1.15
        ax.set_xlim(-limit, limit)
    if q_values is not None:
        x0, x1 = ax.get_xlim()
        width = x1 - x0
        ax.set_xlim(x0, x1 + width * 0.32)
        q_x = x1 + width * 0.29
        for pos, q in zip(y, q_values):
            ax.text(
                q_x,
                pos,
                _q_label(float(q)),
                va="center",
                ha="right",
                fontsize=profile.annotation_font,
                color=NULL,
            )


def _source_dict(sources: Sequence[Source]) -> list[dict[str, object]]:
    return [asdict(source) for source in sources]


def _finalize_axes(fig: Figure, profile: Profile) -> None:
    for ax in fig.axes:
        ax.tick_params(width=profile.line_width, length=2.5)
        for spine in ax.spines.values():
            spine.set_linewidth(profile.line_width)


def assert_text_legible(fig: Figure, profile: str) -> float:
    """Raise when any visible, non-empty text uses a too-small final point size."""
    prof = PROFILES[profile]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.canvas.draw()
    failures = [
        str(item.message) for item in caught
        if "Glyph" in str(item.message) or "constrained_layout not applied" in str(item.message)
    ]
    if failures:
        raise AssertionError("Figure layout warning: " + "; ".join(failures[:6]))
    renderer = fig.canvas.get_renderer()
    sizes: list[float] = []
    failures: list[str] = []
    for artist in fig.findobj(match=lambda obj: isinstance(obj, Text)):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        bbox = artist.get_window_extent(renderer=renderer)
        if bbox.width <= 0 or bbox.height <= 0:
            continue
        point_size = float(artist.get_fontsize())
        sizes.append(point_size)
        if point_size + 1e-6 < prof.min_font:
            failures.append(f"{artist.get_text()!r}: {point_size:.2f} pt")
    if failures:
        raise AssertionError(
            f"Text below {prof.min_font:g} pt in {profile}: " + "; ".join(failures[:12])
        )
    return min(sizes) if sizes else math.inf


def assert_axes_nonoverlap(fig: Figure) -> None:
    """Check the full plotting areas, including color scales."""
    fig.canvas.draw()
    axes = [ax for ax in fig.axes if ax.get_visible()]
    tolerance = fig.dpi / 72  # One point allows for shared boundaries.
    for first, second in combinations(axes, 2):
        intentional_overlay = (getattr(first, "_clsa_overlay_parent", None) is second
                               or getattr(second, "_clsa_overlay_parent", None) is first)
        if intentional_overlay and np.allclose(first.bbox.bounds, second.bbox.bounds):
            continue
        overlap = Bbox.intersection(first.bbox, second.bbox)
        if overlap is not None and min(overlap.width, overlap.height) > tolerance:
            raise AssertionError(f"Axes overlap: {first.get_label()} / {second.get_label()}")


@contextmanager
def _standalone_panel(fig: Figure, axes: Sequence[Axes]):
    """Keep a panel's color scales and exclude artists from neighboring panels."""
    keep = set(axes)
    for ax in fig.axes:
        parents = getattr(ax, "_clsa_colorbar_parents", ())
        if parents and keep.intersection(parents):
            keep.add(ax)
    hidden = [ax for ax in fig.axes if ax not in keep and ax.get_visible()]
    for ax in hidden:
        ax.set_visible(False)
    try:
        yield [ax for ax in fig.axes if ax in keep]
    finally:
        for ax in hidden:
            ax.set_visible(True)


def _group_bbox(fig: Figure, axes: Sequence[Axes], pad_in: float = 0.08):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(renderer) for ax in axes if ax.get_visible()]
    bbox = mpl.transforms.Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted())
    return bbox.expanded(
        1 + 2 * pad_in / max(bbox.width, 0.01), 1 + 2 * pad_in / max(bbox.height, 0.01)
    )


def assert_text_fits(fig: Figure) -> None:
    """Audit the visible, laid-out text against its canvas and nearby labels."""
    renderer = fig.canvas.get_renderer()
    excluded = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if not (ax.axison and axis.get_visible()):
                excluded.update(axis.findobj(Text))
                continue
            drawn_ticks = set(axis._update_ticks())
            for tick in axis.findobj(Tick):
                if tick not in drawn_ticks:
                    excluded.update((tick.label1, tick.label2))
    labels = []
    tolerance = fig.dpi * 1.5 / 72
    for artist in fig.findobj(Text):
        if artist in excluded or not artist.get_visible() or not artist.get_text().strip():
            continue
        # Annotation bounds also include any arrow. Check only its text here.
        box = (
            Text.get_window_extent(artist, renderer)
            if isinstance(artist, Annotation)
            else artist.get_window_extent(renderer)
        )
        if box.width > 0 and box.height > 0:
            labels.append((artist.get_text().replace("\n", " "), box))
    failures = [
        f"clipped {label!r}" for label, box in labels
        if box.x0 < -tolerance or box.y0 < -tolerance
        or box.x1 > fig.bbox.x1 + tolerance or box.y1 > fig.bbox.y1 + tolerance
    ]
    for (first, a), (second, b) in combinations(labels, 2):
        intersection = Bbox.intersection(a, b)
        if intersection and min(intersection.width, intersection.height) > tolerance:
            failures.append(f"{first!r} overlaps {second!r}")
    if failures:
        raise AssertionError("Figure text layout: " + "; ".join(failures[:8]))


def _json_clean(value):
    if isinstance(value, dict):
        return {str(key): _json_clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _record(
    panel: str, sources: Sequence[Source], axes: Sequence[Axes], n=None, **stats
) -> PanelRecord:
    clean = _json_clean(stats)
    return PanelRecord(
        panel, list(sources), None if n is None else int(n), clean, axes=list(axes)
    )


def _row(frame: pd.DataFrame, mask, source: Source, label: str) -> pd.Series:
    found = frame.loc[mask]
    if len(found) != 1:
        raise ValueError(
            f"Expected one {label} row in {source.file}; found {len(found)}"
        )
    return found.iloc[0]


def _build_01(profile: Profile, outdir: Path) -> tuple[Figure, list[PanelRecord]]:
    flow_source = Source("figure_01_cohort_flow.csv", 55)
    point_source = Source("figure_01_locked_validation_points.parquet", 41)
    metric_source = Source("locked_discovery_validation_metrics.csv", 41)
    points = _read(
        outdir,
        point_source,
        ["analysis_phase", "chronological_age", "retinal_age_locked"],
    )
    metrics = _read(
        outdir,
        metric_source,
        ["analysis", "n", "mae", "r2", "pearson_r", "calibration_slope", "ccc"],
    )
    flow = _read(outdir, flow_source, ["stage", "label", "n"]).sort_values(
        "stage", kind="stable"
    )
    if len(flow) != 5:
        raise ValueError(f"{flow_source.file} must contain exactly five cohort stages")
    fig = _figure(profile, 97, 4.8)
    grid = fig.add_gridspec(1, 2, width_ratios=[0.34, 0.66], wspace=0.06)
    ax_flow = fig.add_subplot(grid[0, 0])
    sub = grid[0, 1].subgridspec(4, 2, height_ratios=[0.13, 1, 0.045, 0.37])
    heading = fig.add_subplot(sub[0, :])
    ax_discovery = fig.add_subplot(sub[1, 0])
    ax_validation = fig.add_subplot(sub[1, 1])
    density_axis = fig.add_subplot(sub[2, :])
    footer = fig.add_subplot(sub[3, :])
    for ax, label, title in [
        (ax_flow, "A", "Analytic Cohort Flow"),
        (heading, "B", "Retinal Age Validation"),
    ]:
        ax.set_axis_off()
        ax.text(0, 0.98, label, transform=ax.transAxes, va="top",
                fontfamily="serif", fontsize=profile.panel_font, fontweight="bold")
        ax.text(0.53, 0.98, title, transform=ax.transAxes, va="top", ha="center",
                fontfamily="serif", fontsize=profile.axis_font, fontweight="bold")
    footer.set_axis_off()
    flow_labels = {
        "Quality-passing RETFound cohort": "Quality-passing\nRETFound cohort",
        "Baseline retinal-age cohort": "Baseline retinal-age\ncohort",
        "Locked validation": "Locked\nvalidation",
        "Complete three-clock subset": "Complete three-clock\nsubset",
    }
    boxes = [
        (
            flow_labels.get(str(row.label), str(row.label)),
            fmt(row.n, "n"),
        )
        for row in flow.itertuples()
    ]
    y_positions = [0.80, 0.59, 0.36, 0.36, 0.12]
    for idx, ((label, n), y) in enumerate(zip(boxes, y_positions)):
        x, width = (
            (0.08, 0.84)
            if idx not in (2, 3)
            else ((0.04, 0.43) if idx == 2 else (0.53, 0.43))
        )
        patch = FancyBboxPatch(
            (x, y),
            width,
            0.12,
            boxstyle="round,pad=0.012",
            transform=ax_flow.transAxes,
            facecolor="#FFF2D8" if idx == 4 else ("#EAF2FA" if idx < 2 else "#F3F6FA"),
            edgecolor="#A8C0D7",
            linewidth=profile.line_width,
        )
        ax_flow.add_patch(patch)
        ax_flow.text(
            x + width / 2,
            y + 0.06,
            f"{label}\n$n$ = {n}",
            transform=ax_flow.transAxes,
            ha="center",
            va="center",
            fontsize=profile.annotation_font,
        )
    for x0, x1, y0, y1 in [
        (0.5, 0.5, 0.79, 0.72),

    ]:
        ax_flow.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            xycoords="axes fraction",
            arrowprops={"arrowstyle": "-", "lw": profile.line_width, "color": RETINAL},
        )
    ax_flow.plot(
        [0.25, 0.25, 0.75, 0.75], [0.49, 0.54, 0.54, 0.49],
        transform=ax_flow.transAxes, color=RETINAL,
    )
    ax_flow.plot([0.5, 0.5], [0.54, 0.575], transform=ax_flow.transAxes, color=RETINAL)
    ax_flow.plot([0.5, 0.5], [0.25, 0.345], transform=ax_flow.transAxes, color=EPIGENETIC)
    followup_only = int(flow.iloc[0].n - flow.iloc[1].n)
    ax_flow.text(
        0.5, 0.04, f"{followup_only:,} had follow-up only",
        transform=ax_flow.transAxes, ha="center", va="bottom", fontsize=profile.annotation_font,
    )
    phases = [
        ("Discovery grouped OOF", ax_discovery, "Discovery (OOF)"),
        ("Locked validation", ax_validation, "Locked validation"),
    ]
    all_limits = _equal_limits(
        points["chronological_age"], points["retinal_age_locked"]
    )
    records = [
        _record(
            "A",
            [flow_source],
            [ax_flow],
            n=int(flow.iloc[-1]["n"]),
            cohorts=flow.to_dict("records"),
        )
    ]
    b_stats = {}
    density_artists = []
    summary_lines = []
    for phase, ax, short in phases:
        subset = points.loc[points["analysis_phase"].eq(phase)].sort_values(
            ["chronological_age", "retinal_age_locked"], kind="stable"
        )
        row = _row(
            metrics,
            metrics["analysis"].eq(f"{phase}: discovery-calibrated"),
            metric_source,
            phase,
        )
        metrics_separator = "\n" if profile.name == "slide" else "  ·  "
        summary_lines.append(
            f"{short}: $n$ {fmt(row.n, 'n')}  ·  MAE {fmt(row.mae, 'mae')} y  ·  "
            f"$R^2$ {fmt(row.r2, 'r2')}{metrics_separator}$r$ {fmt(row.pearson_r, 'r')}  ·  "
            f"Slope {fmt(row.calibration_slope, 'slope')}  ·  CCC {fmt(row.ccc, 'ccc')}"
        )
        xlabel = "Chronological age (y)" if profile.name == "slide" else "Chronological age (years)"
        ylabel = "Calibrated retinal age (years)" if ax is ax_discovery or profile.name == "publication" else ""
        density_artists.append(
            _density_scatter(
                fig,
                ax,
                subset["chronological_age"],
                subset["retinal_age_locked"],
                profile,
                xlabel,
                ylabel,
                all_limits,
                shared_bins=True,
            )
        )
        _manuscript_heading(ax, short, profile)
        b_stats[phase] = {
            k: float(row[k])
            for k in ("n", "mae", "r2", "pearson_r", "calibration_slope", "ccc")
        }
    high = max(float(artist.get_array().max()) for artist in density_artists)
    for artist in density_artists:
        artist.set_clim(1, high)
    _add_colorbar(
        fig, density_artists[-1], ax=[ax_discovery, ax_validation],
        cax=density_axis, orientation="horizontal",
        label="Participants per hexbin",
    )
    footer.text(
        0, 0.63 if profile.name == "publication" else 0.91,
        "\n".join(summary_lines), transform=footer.transAxes,
        va="top", fontsize=profile.min_font + 0.5,
    )
    records.append(
        _record(
            "B",
            [point_source, metric_source],
            [heading, ax_discovery, ax_validation, footer],
            n=len(points),
            comparisons=b_stats,
        )
    )
    return fig, records


def _build_02(profile: Profile, outdir: Path) -> tuple[Figure, list[PanelRecord]]:
    point_source = Source(
        "../06_symmetric_calibration/01_private/three_clock_crossfitted_calibrated_predictions_private.parquet", 8
    )
    metric_source = Source(
        "../06_symmetric_calibration/02_statistics/three_clock_calibration_metrics.csv", 8
    )
    corr_source = Source("figure_02_acceleration_correlation_forest.csv", 21)
    metrics = _read(outdir, metric_source, [
        "stage", "clock", "prediction_column", "n", "mae", "predictive_r2", "calibration_slope",
    ])
    clocks = ("Retinal", "Horvath", "Hannum")
    stages = (
        ("As observed before symmetric calibration", "Before calibration"),
        ("Symmetric participant-cross-fitted calibration", "Cross-fitted calibration"),
    )
    points = _read(
        outdir, point_source, ["chronological_age", *metrics["prediction_column"].unique()],
    )
    if points.empty or not np.isfinite(points.to_numpy(dtype=float)).all():
        raise ValueError("Figure 2 requires complete, finite predictions on the common cohort")
    observed = points["chronological_age"].to_numpy(dtype=float)
    centered = observed - observed.mean()
    sst = float(centered @ centered)
    if sst <= 0:
        raise ValueError("Figure 2 requires variation in chronological age")

    corrs = _read(outdir, corr_source, [
        "measure", "n", "pearson_r", "pearson_ci_low", "pearson_ci_high",
    ])
    if "fdr_q_global" not in corrs and "pearson_fdr_q" in corrs:
        corrs = corrs.rename(columns={"pearson_fdr_q": "fdr_q_global"})
    if "fdr_q_global" not in corrs:
        raise ValueError(f"{corr_source.file} lacks the global Pearson-correlation FDR column")
    if not corrs["n"].eq(len(points)).all():
        raise ValueError("Figure 2 calibration and acceleration sources have different cohort sizes")

    fig = _figure(profile, 185, 6.0)
    outer = fig.add_gridspec(2, 1, height_ratios=[2.95, 1])
    matrix = outer[0].subgridspec(
        3, 5, height_ratios=[0.15, 1, 1], width_ratios=[0.085, 1, 1, 1, 0.055],
    )
    heading = fig.add_subplot(matrix[0, :])
    heading.set_axis_off()
    heading.text(0.01, 0.5, "A", transform=heading.transAxes, va="center",
                 fontfamily="serif", fontsize=profile.panel_font, fontweight="bold")
    heading.text(
        0.5, 0.5, "Chronological Age Before and After Calibration", ha="center", va="center",
        transform=heading.transAxes, fontfamily="serif", fontsize=profile.axis_font,
        fontweight="bold",
    )
    # Reuse the age range and hexbin resolution of the calibration notebook.
    limits = (float(points.min().min()), float(points.max().max()))
    # Reserve a column for the shared label so square hexbins and multiline
    # titles cannot compete with a rotated label when the plot area shrinks.
    y_label_axis = fig.add_subplot(matrix[1:, 0])
    y_label_axis.set_axis_off()
    y_label_axis.text(
        0.5, 0.5, "Estimated age (years)", transform=y_label_axis.transAxes,
        rotation=90, ha="center", va="center", fontsize=profile.axis_font,
    )
    density_axis = fig.add_subplot(matrix[1:, -1])
    axes = []
    density_artists = []
    a_stats = []
    for row_idx, (stage, heading_text) in enumerate(stages):
        for col_idx, clock in enumerate(clocks):
            ax = fig.add_subplot(matrix[row_idx + 1, col_idx + 1])
            row = _row(metrics, metrics.stage.eq(stage) & metrics.clock.eq(clock),
                       metric_source, f"{stage}: {clock}")
            estimated = points[row.prediction_column].to_numpy(dtype=float)
            errors = estimated - observed
            recomputed = (np.abs(errors).mean(), 1 - errors @ errors / sst, centered @ estimated / sst)
            if row.n != len(points) or not np.allclose(
                recomputed, [row.mae, row.predictive_r2, row.calibration_slope], rtol=0, atol=1e-6,
            ):
                raise ValueError(f"Figure 2 age predictions and metrics disagree for {stage}: {clock}")
            axes.append(ax)
            density_artists.append(
                _density_scatter(
                    fig, ax, observed, estimated, profile,
                    "Chronological age (years)" if row_idx == 1 and col_idx == 1 else "",
                    "",
                    limits, shared_bins=True, gridsize=38,
                )
            )
            ax.set_title(
                f"{clock}\n{heading_text}\n"
                f"MAE {row.mae:.2f} y   R² {row.predictive_r2:.3f}\n"
                f"Slope {row.calibration_slope:.3f}",
                fontsize=profile.annotation_font, fontweight="normal", pad=4,
            )
            a_stats.append({
                "stage": stage, "clock": clock, "n": int(row.n), "mae": float(row.mae),
                "predictive_r2": float(row.predictive_r2), "calibration_slope": float(row.calibration_slope),
            })
    high = max(float(artist.get_array().max()) for artist in density_artists)
    for artist in density_artists:
        artist.set_clim(1, high)
    _add_colorbar(fig, density_artists[-1], ax=axes, cax=density_axis,
                  label="Participants per hexbin")
    axf = fig.add_subplot(outer[1])
    order = [
        "epigenetic_age_acceleration_difference",
        "epigenetic_age_acceleration_residual",
        "epigenetic_ieaa",
        "epigenetic_eeaa",
    ]
    label_map = {
        str(row.measure): str(row.get("label", row.measure))
        for _, row in corrs.iterrows()
    }
    missing = sorted(set(order) - set(corrs["measure"]))
    if missing:
        raise ValueError(
            f"{corr_source.file} is missing the prespecified acceleration measures: {missing}"
        )
    ordered = corrs.set_index("measure").loc[order].reset_index()
    _forest(
        axf,
        [label_map.get(m, m) for m in ordered.measure],
        ordered.pearson_r,
        ordered.pearson_ci_low,
        ordered.pearson_ci_high,
        ordered.fdr_q_global,
        profile,
        "Pearson r with retinal age acceleration",
        EPIGENETIC,
        True,
        0.02,
    )
    _panel_letter(axf, "B", profile)
    _manuscript_heading(axf, "Acceleration correlations", profile)
    records = [
        _record(
            "A",
            [point_source, metric_source],
            [heading, y_label_axis, *axes],
            n=len(points),
            comparisons=a_stats,
        ),
        _record(
            "B",
            [corr_source],
            [axf],
            n=int(ordered.n.min()),
            correlations=ordered[["measure", "pearson_r", "fdr_q_global"]].to_dict(
                "records"
            ),
        ),
    ]
    return fig, records


def _phenotype_panels(
    profile: Profile, outdir: Path, *, significant_only: bool
) -> tuple[Figure, list[PanelRecord]]:
    source = Source("restricted_phenotypes/all_restricted_associations.csv", 38)
    frame = _read(
        outdir, source,
        ["outcome", "construct", "domain", "incremental_r2", "status",
         "standardized_coefficient", "significant_original_fdr", "fdr_q_global", "n"],
    )
    outcomes = [
        ("z_retinal_acceleration", "Retinal Acceleration"),
        ("z_epigenetic_mean_acceleration", "DNAm Acceleration"),
    ]
    selections = []
    for outcome, _ in outcomes:
        rows = frame.loc[frame.outcome.eq(outcome) & frame.status.eq("Eligible")]
        if significant_only:
            rows = rows.loc[rows.significant_original_fdr]
        else:
            rows = rows.nsmallest(12, ["fdr_q_global", "incremental_r2"])
        selections.append(rows.sort_values("incremental_r2", ascending=False))
    maximum = max([
        0.05, *(float(rows.incremental_r2.max()) for rows in selections if not rows.empty)
    ])
    fig = _figure(profile, 94 if significant_only else 160, 4.7)
    if significant_only:
        grid = fig.add_gridspec(2, 2, height_ratios=[1, 0.15], wspace=0.12)
        axes = [fig.add_subplot(grid[0, col]) for col in range(2)]
        legend_axes = [fig.add_subplot(grid[1, col]) for col in range(2)]
    else:
        axes = fig.subplots(1, 2, sharex=True, gridspec_kw={"wspace": 0.16})
        legend_axes = [None, None]
    sources = {
        "Ocular history": ("Ocular history", "#1E355C"),
        "Physical measurement or test": ("Physical measurement\nor test", RETINAL),
        "Laboratory": ("Laboratory", "#90AAD5"),
        "Internet use": ("Questionnaire: internet use,\nADL and function", EPIGENETIC),
        "ADL and function": ("Questionnaire: internet use,\nADL and function", EPIGENETIC),
    }
    records = []
    label_overrides = {
        "GS_EXAM_MAX_COM": "Maximum grip strength",
        "INT_FRQWBSTS_MCQ": "Website-access frequency",
        "SPR_FVC_T1_COM": "Forced vital capacity",
        "DXA_WB_RARM_BMD_COM": "Right-arm bone density",
        "TON_CRF_L_COM": "Left corneal resistance",
        "VA_ETDRS_BOTH_NB_COM": "Bilateral ETDRS acuity",
    }
    for ax, legend, (_, title), rows, letter in zip(axes, legend_axes, outcomes, selections, "AB"):
        if legend is not None:
            legend.set_axis_off()
        if not significant_only:
            title = {"A": "Retinal acceleration", "B": "Mean DNAm"}[letter]
        ax.set_title(title, loc="left", pad=8)
        _panel_letter(ax, letter, profile)
        ax.set_xlabel(
            "Incremental variance explained, ΔR² (%)"
            if significant_only and profile.name == "publication" else "ΔR² (%)"
        )
        ax.set_xlim(0, maximum * 119)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LIGHT_GRAY, linewidth=0.6)
        if rows.empty:
            ax.text(0.5, 0.5, "No eligible associations", transform=ax.transAxes,
                    ha="center", va="center", wrap=True)
            ax.set_yticks([])
        else:
            labels = [
                label_overrides.get(row.variable, row.construct)
                + (" (+)" if row.standardized_coefficient > 0 else " (−)")
                if pd.notna(row.standardized_coefficient)
                else label_overrides.get(row.variable, row.construct)
                for row in rows.itertuples()
            ]
            y = np.arange(len(rows))[::-1]
            values = 100 * rows.incremental_r2
            if legend is None:
                color = RETINAL if letter == "A" else EPIGENETIC
                ax.barh(y, values, color=np.where(rows.significant_original_fdr, color, NULL))
            else:
                domain_styles = [sources[domain] for domain in rows.domain]
                bars = ax.barh(y, values, color=[color for _, color in domain_styles])
                ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=profile.annotation_font)
                used = dict(domain_styles)
                labels_in_order = [label for label in dict(sources.values()) if label in used]
                legend.legend(
                    [Rectangle((0, 0), 1, 1, color=used[label]) for label in labels_in_order],
                    labels_in_order, loc="center" if letter == "A" else "center right",
                    ncols=2 if letter == "A" else 1, frameon=False,
                    fontsize=profile.annotation_font, handlelength=1.35, columnspacing=0.7,
                )
            ax.set_yticks(y, labels)
        records.append(
            _record(letter, [source], [ax, legend] if legend is not None else [ax],
                    n=int(rows.n.min()) if not rows.empty else None,
                    associations=rows.to_dict("records"))
        )
    return fig, records


def _build_03(profile: Profile, outdir: Path) -> tuple[Figure, list[PanelRecord]]:
    return _phenotype_panels(profile, outdir, significant_only=True)


def _build_04(profile: Profile, outdir: Path) -> tuple[Figure, list[PanelRecord]]:
    eye_src = Source("figure_04_inter_eye_points.parquet", 47)
    eye_met = Source("inter_eye_reliability.csv", 47)
    heat_src = Source("acuity_grip_cataract_quality_sensitivity.csv", 37)
    long_src = Source("figure_04_longitudinal_points.parquet", 53)
    long_met = Source("longitudinal_retinal_change_repeatability.csv", 53)
    null_src = Source("longitudinal_matched_null_distribution.csv", 53)
    null_met = Source("longitudinal_same_person_matched_null_test.csv", 53)
    eye = _read(outdir, eye_src, ["right_retinal_age", "left_retinal_age"])
    em = _read(
        outdir,
        eye_met,
        [
            "n_paired_participants",
            "pearson_r",
            "ccc",
            "mean_right_minus_left_years",
            "sd_right_minus_left_years",
            "mae_between_eyes_years",
        ],
    )
    heat = _read(outdir, heat_src, ["variable", "analysis", "fdr_q_within_analysis"])
    lp = _read(outdir, long_src, ["retinal_acceleration_bl", "retinal_acceleration_f1"])
    lm = _read(
        outdir,
        long_met,
        [
            "analysis",
            "n",
            "mean_followup_years",
            "acceleration_stability_r",
            "direction_correct_proportion",
        ],
    )
    null = _read(outdir, null_src)
    nm = _read(outdir, null_met)
    fig = _figure(profile, 195, 6.0)
    gs = fig.add_gridspec(2, 2)
    axes = np.asarray(
        [
            [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
            [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])],
        ]
    )
    erow = em.iloc[0]
    limits = _equal_limits(eye.right_retinal_age, eye.left_retinal_age)
    eye_annotation = [
        "Inter-eye agreement",
        f"$n$ = {fmt(erow.n_paired_participants, 'n')}; $r$ = {fmt(erow.pearson_r, 'r')}",
        f"MAE = {fmt(erow.mae_between_eyes_years, 'mae')} y; CCC = {fmt(erow.ccc, 'ccc')}",
        f"Right − left = {fmt(erow.mean_right_minus_left_years, 'years')} y; SD = {fmt(erow.sd_right_minus_left_years, 'years')} y",
    ]
    eye_density = _density_scatter(
        fig,
        axes[0, 0],
        eye.right_retinal_age,
        eye.left_retinal_age,
        profile,
        "Right-eye age" if profile.name == "slide" else "Right-eye retinal age (years)",
        "Left-eye age" if profile.name == "slide" else "Left-eye retinal age (years)",
        limits,
    )
    _plot_header(axes[0, 0], eye_annotation, profile)
    _add_colorbar(
        fig, eye_density, ax=axes[0, 0], fraction=0.045,
        pad=0.035, label="Participants per hexbin",
    )
    letter_a = _panel_letter(axes[0, 0], "A", profile)
    if profile.name == "slide":
        letter_a.set_position((-0.24, 1.06))
    analyses = [
        "primary_unadjusted",
        "primary_retinal_cataract_adjusted",
        "strict_quality_unadjusted",
        "strict_quality_cataract_adjusted",
    ]
    labels = ["Base", "+ cat.", "Strict", "Both"]
    all_vars = list(
        dict.fromkeys(
            heat.sort_values(["variable", "analysis"], kind="stable")["variable"]
        )
    )
    representative = [
        "ICQ_CATRCT_COM",
        "VIS_CATRCT_COM",
        "VA_ETDRS_BOTH_NB_COM",
        "GS_EXAM_MAX_COM",
        "GS_EXAM_AVG_COM",
    ]
    vars_order = [value for value in representative if value in all_vars]
    if not vars_order:
        raise ValueError(f"{heat_src.file} lacks the main robustness measures")
    matrix = heat.pivot_table(
        index="variable",
        columns="analysis",
        values="fdr_q_within_analysis",
        aggfunc="first",
    ).reindex(index=vars_order, columns=analyses)
    values = -np.log10(matrix.clip(lower=1e-300).to_numpy(float))
    masked = np.ma.masked_invalid(values)
    image = axes[0, 1].imshow(
        masked, aspect="auto", cmap="viridis", interpolation="nearest"
    )
    axes[0, 1].set_xticks(range(4), labels)
    axes[0, 1].set_yticks(
        range(len(vars_order)),
        [VARIABLE_LABELS.get(value, value) for value in vars_order],
    )
    axes[0, 1].set_xlabel("" if profile.name == "slide" else "Model specification")
    axes[0, 1].set_ylabel("")
    axes[0, 1].set_facecolor(LIGHT_GRAY)
    for r, c in zip(*np.where(np.isnan(values))):
        rect = Rectangle(
            (c - 0.5, r - 0.5),
            1,
            1,
            facecolor=LIGHT_GRAY,
            edgecolor=NULL,
            hatch="////",
            linewidth=profile.line_width,
        )
        axes[0, 1].add_patch(rect)
    cb = _add_colorbar(
        fig,
        image, ax=axes[0, 1], fraction=0.045, pad=0.035
    )
    cb.set_label(MINUS + "log10 q")
    letter_b = _panel_letter(axes[0, 1], "B", profile)
    if profile.name == "slide":
        letter_b.set_position((-0.24, 1.06))
    _plot_header(
        axes[0, 1],
        ["Primary: global FDR", "Others: within-specification FDR", "Hatched = not tested"],
        profile,
    )
    lrow = lm.loc[lm["analysis"].astype(str).str.startswith("All participants")].iloc[0]
    limits = _equal_limits(lp.retinal_acceleration_bl, lp.retinal_acceleration_f1)
    long_annotation = [
        "Longitudinal stability",
        f"$n$ = {fmt(lrow.n, 'n')}; $r$ = {fmt(lrow.acceleration_stability_r, 'r')}",
        f"Increasing = {fmt(lrow.direction_correct_proportion, 'percent')}",
        f"Mean follow-up = {fmt(lrow.mean_followup_years, 'years')} y",
    ]
    longitudinal_density = _density_scatter(
        fig,
        axes[1, 0],
        lp.retinal_acceleration_bl,
        lp.retinal_acceleration_f1,
        profile,
        "Baseline acceleration"
        if profile.name == "slide"
        else "Baseline retinal acceleration (years)",
        "Follow-up"
        if profile.name == "slide"
        else "Follow-up retinal acceleration (years)",
        limits,
    )
    _plot_header(axes[1, 0], long_annotation, profile)
    _add_colorbar(
        fig, longitudinal_density, ax=axes[1, 0], fraction=0.045,
        pad=0.035, label="Participants per hexbin",
    )
    letter_c = _panel_letter(axes[1, 0], "C", profile)
    if profile.name == "slide":
        letter_c.set_position((-0.24, 1.06))
    corr_col = next(
        (
            c
            for c in null.columns
            if "correlation" in c.lower()
            or c.lower() in {"r", "matched_r"}
            or c.lower().endswith("_r")
        ),
        None,
    )
    if corr_col is None:
        raise ValueError(f"{null_src.file} lacks a null-correlation column")
    nrow = nm.iloc[0]
    axes[1, 1].hist(null[corr_col].dropna(), bins=30, color=NULL, edgecolor=WHITE)
    observed = float(nrow["observed_same_participant_stability_r"])
    null_low = float(null[corr_col].min())
    null_high = float(null[corr_col].max())
    null_pad = max((null_high - null_low) * 0.08, 0.001)
    axes[1, 1].set_xlim(null_low - null_pad, null_high + null_pad)
    axes[1, 1].set_xlabel("Matched-null Pearson r")
    axes[1, 1].set_ylabel("Count")
    _plot_header(
        axes[1, 1],
        [
            f"Observed $r$ = {fmt(observed, 'r')} (off scale)",
            f"Null mean $r$ = {fmt(nrow.random_matched_r_mean, 'r')}",
            f"Empirical $p$ = {fmt(nrow.same_participant_r_empirical_p, 'p')}",
            f"$n$ = {fmt(nrow.n_matched_participants, 'n')}",
        ],
        profile,
    )
    letter_d = _panel_letter(axes[1, 1], "D", profile)
    if profile.name == "slide":
        letter_d.set_position((-0.24, 1.06))
    return fig, [
        _record(
            "A",
            [eye_src, eye_met],
            [axes[0, 0]],
            n=erow.n_paired_participants,
            metrics=erow.to_dict(),
        ),
        _record(
            "B",
            [heat_src],
            [axes[0, 1]],
            n=None,
            fdr_families={"primary": "global", "sensitivity": "within specification"},
        ),
        _record(
            "C", [long_src, long_met], [axes[1, 0]], n=lrow.n, metrics=lrow.to_dict()
        ),
        _record(
            "D",
            [null_src, null_met],
            [axes[1, 1]],
            n=nrow.n_matched_participants,
            metrics=nrow.to_dict(),
        ),
    ]


def _build_05(profile: Profile, outdir: Path) -> tuple[Figure, list[PanelRecord]]:
    prediction_src = Source("manuscript_figure5/03_statistics/bidirectional_scalar_age_prediction.csv", 5)
    clinical_src = Source("manuscript_figure5/03_statistics/separate_clock_associations.csv", 5)
    flow_src = Source("manuscript_figure5/03_statistics/cohort_flow.csv", 5)
    flow = _read(outdir, flow_src, ["stage", "outcome", "events"])
    prediction = _read(outdir, prediction_src, [
        "direction_label", "n", "delta_r2_beyond_age", "delta_r2_ci_low", "delta_r2_ci_high",
    ])
    clinical = _read(outdir, clinical_src, [
        "stage", "status", "metric", "outcome_label", "n", "events",
        "effect_ratio", "ci_low", "ci_high", "q_global", "outcome",
    ])
    metrics = {
        "retinal": ("Retinal", RETINAL, "o"),
        "horvath": ("Horvath", EPIGENETIC, "s"),
        "hannum": ("Hannum", "#007A62", "^"),
        "ieaa": ("IEAA", "#92468D", "D"),
        "eeaa": ("EEAA", "#376987", "v"),
    }
    supported = clinical.loc[clinical.status.eq("ok") & clinical.metric.isin(metrics)].copy()
    fig = _figure(profile, 173, 6.0)
    grid = fig.add_gridspec(2, 2, height_ratios=[0.85, 1.65], wspace=0.10)
    ax_a, ax_b = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ax_c, ax_d = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    for ax, letter, label in zip(
        [ax_a, ax_b, ax_c, ax_d], "ABCD",
        ["Bidirectional Prediction Beyond Chronological Age", "Disease Burden by Acceleration Measure",
         "Disease Prevalence by Biomarker", "Disease Incidence by Biomarker"],
    ):
        _panel_letter(ax, letter, profile)
        if ax in (ax_a, ax_b):
            label = label.replace(" Beyond ", "\nBeyond ").replace(" by ", "\nby ")
        if profile.name == "slide" and ax in (ax_c, ax_d):
            label = label.split(" by ")[0]
        _manuscript_heading(ax, label, profile, serif=True)
    ax_a.axvline(0, linestyle="--", color=REFERENCE, linewidth=0.75)
    prediction_labels = prediction.direction_label.str.replace("Both DNAm ages", "Both DNAm", regex=False)
    for position, row in enumerate(prediction.itertuples()):
        color = RETINAL if row.direction_label.startswith("Retinal") else EPIGENETIC
        ax_a.errorbar(
            100 * row.delta_r2_beyond_age, position,
            xerr=[[100 * (row.delta_r2_beyond_age - row.delta_r2_ci_low)],
                  [100 * (row.delta_r2_ci_high - row.delta_r2_beyond_age)]],
            fmt="o", color=color, capsize=2,
        )
    ax_a.set_yticks(range(len(prediction_labels)), prediction_labels)
    ax_a.set_ylim(len(prediction_labels) - 0.5, -0.5)
    extent = max(abs(prediction.delta_r2_ci_low).max(), abs(prediction.delta_r2_ci_high).max()) * 115
    ax_a.set(xlim=(-extent, extent), xlabel="ΔR² (percentage points; 95% CI)")
    burden = supported.loc[supported.stage.eq("burden")].set_index("metric").reindex(metrics)
    if burden.effect_ratio.isna().any():
        raise MissingFigureInput("Figure 5B requires all five displayed disease-burden estimates")
    ax_b.axvline(1, linestyle="--", color=NULL)
    for y, (key, (label, color, marker)) in enumerate(metrics.items()):
        row = burden.loc[key]
        ax_b.errorbar(row.effect_ratio, y, xerr=[[row.effect_ratio - row.ci_low],
                      [row.ci_high - row.effect_ratio]], fmt=marker, ms=3.5,
                      color=color, capsize=2, mfc=color if row.q_global < 0.05 else WHITE)
    ax_b.set_yticks(range(len(metrics)), [item[0] for item in metrics.values()])
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Count ratio per SD (95% CI)")
    handles = [
        mpl.lines.Line2D([], [], color=color, marker=marker, linestyle="none", markersize=4)
        for _, color, marker in metrics.values()
    ]
    disease = supported.loc[supported.stage.isin(["prevalent", "incident"])].copy()
    if disease.empty:
        raise MissingFigureInput("Figure 5C/D lack eligible disease estimates")
    disease[["coefficient", "lo", "hi"]] = np.log(disease[["effect_ratio", "ci_low", "ci_high"]])
    limit = 1.06 * max(abs(disease.lo.min()), abs(disease.hi.max()))
    records = [
        _record("A", [prediction_src], [ax_a], n=int(prediction.n.min()),
                prediction=prediction.to_dict("records")),
        _record("B", [clinical_src], [ax_b], n=int(burden.n.min()),
                associations=burden.reset_index().to_dict("records")),
    ]
    for ax, stage, letter in [(ax_c, "prevalent", "C"), (ax_d, "incident", "D")]:
        work = disease.loc[disease.stage.eq(stage)]
        if work.empty:
            raise MissingFigureInput(f"Figure 5{letter} lacks eligible {stage} disease estimates")
        labels = work[["outcome", "outcome_label", "events", "n"]].drop_duplicates().set_index("outcome")
        if not labels.index.is_unique:
            raise ValueError(f"Figure 5{letter} requires shared participants within each disease")
        order = ["diabetes", "hypertension", "heart_disease", "asthma_or_copd", "osteoporosis",
                 "low_back_pain", "arthritis_any", "cancer"]
        no_estimate = flow.loc[flow.stage.eq(stage)].set_index("outcome")["events"]
        order.extend(outcome for outcome in labels.index if outcome not in order)
        positions = {outcome: y for y, outcome in enumerate(order)}
        for y in range(len(order)):
            ax.axhline(y, color=LIGHT_GRAY, linewidth=0.6, zorder=0)
        ax.axvline(0, linestyle="--", color=NULL, linewidth=0.75)
        for offset, (key, (_, color, marker)) in zip(np.linspace(-0.30, 0.30, len(metrics)), metrics.items()):
            rows = work.loc[work.metric.eq(key)]
            ax.errorbar(rows.coefficient, rows.outcome.map(positions) + offset,
                        xerr=np.vstack([rows.coefficient - rows.lo, rows.hi - rows.coefficient]),
                        fmt="none", color=color, linewidth=0.65, capsize=0)
            for row in rows.itertuples():
                ax.plot(row.coefficient, positions[row.outcome] + offset, marker=marker,
                        ms=3.0, mec=color, mfc=color if row.q_global < 0.05 else WHITE)
        tick_labels = []
        for outcome in order:
            if outcome in labels.index:
                row = labels.loc[outcome]
                tick_labels.append(f"{row.outcome_label}\n{int(row.events)}/{int(row.n):,}")
            else:
                disease_label = "Asthma or COPD" if outcome == "asthma_or_copd" else outcome.replace("_", " ").capitalize()
                events = no_estimate.get(outcome, np.nan)
                tick_labels.append(f"{disease_label}\n{int(events)} events" if pd.notna(events) else disease_label)
                ax.text(0, positions[outcome], "Not estimated", ha="center", va="center",
                        fontsize=profile.annotation_font, color=NULL,
                        bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 1})
        ax.set_yticks(range(len(order)), tick_labels)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_xlim(-limit, limit)
        ax.set_xlabel("Log odds ratio per SD (95% CI)")
        ax.legend(
            handles, [item[0] for item in metrics.values()], loc="lower center",
            bbox_to_anchor=(0.5, 1.01), ncols=3, frameon=False,
            fontsize=profile.tick_font, columnspacing=1, handletextpad=0.3,
        )
        ax.set_title(ax.get_title(), pad=30 if profile.name == "publication" else 42)
        records.append(_record(letter, [clinical_src, flow_src], [ax], n=int(work.n.min()),
                               associations=work.drop(columns=["lo", "hi"]).to_dict("records")))
    return fig, records


def _table_panel(
    ax: Axes,
    frame: pd.DataFrame,
    profile: Profile,
    xlabel: str = "",
    max_rows: int = 14,
) -> None:
    numeric = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    if not numeric:
        ax.text(
            0.5,
            0.5,
            "No numeric results",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        return
    value = numeric[-1]
    label = next(
        (
            c
            for c in (
                "analysis",
                "age_bin_5y",
                "age_distribution_stratum",
                "outcome_label",
                "variable_label",
                "variable",
                "predictor",
                "term",
                "clock",
                "model",
                "group_level",
                "cohort",
            )
            if c in frame
        ),
        frame.columns[0],
    )
    plot = frame[[label, value]].dropna().head(max_rows).copy()
    y = np.arange(len(plot))[::-1]
    ax.barh(y, plot[value].astype(float), color=NULL)
    ax.set_yticks(y, plot[label].astype(str))
    ax.set_xlabel(xlabel or value.replace("_", " "))


def _heatmap_panel(
    fig: Figure,
    ax: Axes,
    frame: pd.DataFrame,
    index: str,
    columns: str,
    values: str,
    profile: Profile,
    label: str,
) -> None:
    matrix = (
        frame.pivot_table(index=index, columns=columns, values=values, aggfunc="first")
        .sort_index()
        .sort_index(axis=1)
    )
    im = ax.imshow(
        matrix.to_numpy(float), aspect="auto", cmap="viridis", interpolation="nearest"
    )
    ax.set_xticks(
        range(matrix.shape[1]),
        [fill(str(value), width=14, break_long_words=False) for value in matrix.columns],
    )
    ax.set_yticks(range(matrix.shape[0]), matrix.index.astype(str))
    ax.set_xlabel(columns.replace("_", " "))
    ax.set_ylabel("")
    cb = _add_colorbar(fig, im, ax=ax, orientation="horizontal", fraction=0.07, pad=0.16)
    cb.set_label(label)


def _build_s1(profile: Profile, outdir: Path) -> tuple[Figure, list[PanelRecord]]:
    point_source = Source("figure_S1_age_diagnostic_points.parquet", 12)
    metric_source = Source("model_standard_metrics.csv", 12)
    bin_source = Source("chronological_model_5y_age_bin_performance.csv", 12)
    points = _read(outdir, point_source, ["analysis", "target_age", "predicted_age"])
    metrics = _read(
        outdir,
        metric_source,
        ["analysis", "n", "mae", "r2", "pearson_r", "calibration_slope", "ccc"],
    )
    bins = _read(
        outdir,
        bin_source,
        ["target_mean", "mae", "mean_error", "calibration_slope"],
    ).sort_values("target_mean", kind="stable")
    fig = _figure(profile, 166, 6.0)
    grid = fig.add_gridspec(3, 6, height_ratios=[1, 1, 0.68])
    scatter_axes = [fig.add_subplot(grid[0, 2 * i : 2 * i + 2]) for i in range(3)]
    bland_axes = [fig.add_subplot(grid[1, 2 * i : 2 * i + 2]) for i in range(3)]
    bottom_axes = [fig.add_subplot(grid[2, :3]), fig.add_subplot(grid[2, 3:])]
    slope_axis = bottom_axes[1].twinx()
    slope_axis._clsa_overlay_parent = bottom_axes[1]
    slope_axis.spines["right"].set_visible(True)
    analysis_specs = [
        ("Retinal age", "Chronological age head: participant"),
        ("Horvath DNAm age", "Horvath DNAm age head: baseline participant"),
        ("Hannum epigenetic age", "Hannum epigenetic age head: baseline participant"),
    ]
    a_stats = {}
    hexbins = []
    for index, ((label, metric_label), scatter_ax, bland_ax) in enumerate(
        zip(analysis_specs, scatter_axes, bland_axes)
    ):
        work = (
            points.loc[points["analysis"].eq(label)]
            .dropna()
            .sort_values(["target_age", "predicted_age"], kind="stable")
        )
        row = _row(
            metrics, metrics["analysis"].eq(metric_label), metric_source, metric_label
        )
        limits = _equal_limits(work.target_age, work.predicted_age)
        hb = scatter_ax.hexbin(
            work.target_age,
            work.predicted_age,
            gridsize=34,
            mincnt=1,
            cmap="viridis",
            linewidths=0,
            rasterized=True,
        )
        hexbins.append(hb)
        scatter_ax.plot(limits, limits, "--", color=REFERENCE, linewidth=0.75)
        scatter_ax.set_xlim(limits)
        scatter_ax.set_ylim(limits)
        scatter_ax.set_aspect("equal", adjustable="box")
        scatter_ax.set_xlabel("Observed age (years)")
        scatter_ax.set_ylabel(
            "Predicted age (years)"
            if profile.name == "slide" and index == 0
            else ""
            if profile.name == "slide"
            else "Predicted age (years)"
        )
        heading = label.replace(" DNAm age", "").replace(" epigenetic age", "")
        lines = [heading, f"$n$ = {fmt(row.n, 'n')}; MAE = {fmt(row.mae, 'mae')} y"]
        if profile.name == "publication":
            lines.extend([
                f"$R^2$ = {fmt(row.r2, 'r2')}; $r$ = {fmt(row.pearson_r, 'r')}",
                f"Slope = {fmt(row.calibration_slope, 'slope')}; CCC = {fmt(row.ccc, 'ccc')}",
            ])
        _plot_header(scatter_ax, lines, profile)
        difference = work.predicted_age.to_numpy(float) - work.target_age.to_numpy(
            float
        )
        mean_age = (
            work.predicted_age.to_numpy(float) + work.target_age.to_numpy(float)
        ) / 2
        hexbins.append(bland_ax.hexbin(
            mean_age,
            difference,
            gridsize=34,
            mincnt=1,
            cmap="viridis",
            linewidths=0,
            rasterized=True,
        ))
        mean_difference = float(row["mean_error"])
        spread = 1.96 * float(row["sd_error"])
        bland_ax.axhline(mean_difference, color=REFERENCE, linewidth=profile.line_width)
        bland_ax.axhline(
            mean_difference + spread, color=NULL, linestyle="--", linewidth=0.75
        )
        bland_ax.axhline(
            mean_difference - spread, color=NULL, linestyle="--", linewidth=0.75
        )
        bland_ax.set_xlabel("Mean age (years)")
        bland_ax.set_ylabel(
            "Difference (years)"
            if profile.name == "slide" and index == 0
            else ""
            if profile.name == "slide"
            else "Predicted minus observed (years)"
        )
        a_stats[label] = row.to_dict()
        if index == 0:
            panel_a = _panel_letter(scatter_ax, "A", profile)
            if profile.name == "slide":
                panel_a.set_position((-0.30, 1.06))
    high = max(float(hb.get_array().max()) for hb in hexbins)
    for hb in hexbins:
        hb.set_clim(1, high)
    _add_colorbar(
        fig, hexbins[-1], ax=[*scatter_axes, *bland_axes],
        orientation="vertical", fraction=0.018, pad=0.02,
        label="Participants per hexbin",
    )
    bottom_axes[0].plot(bins.target_mean, bins.mae, marker="o", color=RETINAL)
    bottom_axes[0].set(xlabel="Mean age in bin (years)", ylabel="MAE (years)")
    _manuscript_heading(bottom_axes[0], "Age-bin error", profile)
    mean_line, = bottom_axes[1].plot(
        bins.target_mean, bins.mean_error, marker="o", color=RETINAL, label="Mean error",
    )
    slope_line, = slope_axis.plot(
        bins.target_mean, bins.calibration_slope, marker="s", color=NULL, label="Calibration slope",
    )
    bottom_axes[1].axhline(0, linestyle="--", color=RETINAL, linewidth=0.6)
    bottom_axes[1].set(xlabel="Mean age in bin (years)", ylabel="Mean error (years)")
    slope_axis.set_ylabel("Calibration slope")
    bottom_axes[1].set_title("Age-bin calibration", fontweight="bold", pad=20)
    bottom_axes[1].legend(
        handles=[mean_line, slope_line], frameon=False, loc="lower center",
        bbox_to_anchor=(0.5, 1.01), ncols=2, fontsize=profile.annotation_font,
    )
    panel_b = _panel_letter(bottom_axes[0], "B", profile)
    if profile.name == "slide":
        panel_b.set_position((-0.25, 1.06))
    return fig, [
        _record(
            "A",
            [point_source, metric_source],
            [*scatter_axes, *bland_axes],
            n=int(points.shape[0]),
            models=_json_clean(a_stats),
        ),
        _record(
            "B",
            [bin_source],
            [*bottom_axes, slope_axis],
            n=int(pd.to_numeric(bins["n"], errors="coerce").min()),
            age_bins=int(len(bins)),
        ),
    ]


def _build_s5(profile: Profile, outdir: Path) -> tuple[Figure, list[PanelRecord]]:
    return _phenotype_panels(profile, outdir, significant_only=False)


def _build_s11(profile: Profile, outdir: Path) -> tuple[Figure, list[PanelRecord]]:
    annual_source = Source("figure_S11_annualized_change.csv", 53)
    attrition_source = Source("figure_S11_attrition.csv", 53)
    identity_source = Source("longitudinal_same_person_matched_null_test.csv", 53)
    quality_source = Source("longitudinal_quality_adjusted_stability.csv", 53)
    annual = _read(outdir, annual_source, ["annualized_retinal_age_change"])
    attrition = _read(outdir, attrition_source, ["stage", "label", "n"]).sort_values(
        "stage", kind="stable"
    )
    identity = _read(
        outdir,
        identity_source,
        [
            "observed_same_participant_stability_r",
            "random_matched_r_mean",
            "same_participant_r_empirical_p",
        ],
    )
    quality = _read(
        outdir,
        quality_source,
        ["term", "coefficient", "ci_low", "ci_high", "p_value"],
    )
    fig = _figure(profile, 180, 4.6)
    axes = np.asarray(fig.subplots(2, 2))
    values = annual["annualized_retinal_age_change"].dropna().to_numpy(float)
    axes[0, 0].hist(values, bins=36, color=RETINAL, edgecolor=WHITE)
    axes[0, 0].axvline(0, color=REFERENCE, linestyle="--", linewidth=0.75)
    axes[0, 0].set_xlabel("Annualized retinal-age change (years/year)")
    axes[0, 0].set_ylabel("Participants")
    _panel_letter(axes[0, 0], "A", profile)
    _slide_title(axes[0, 0], "Annualized retinal-age change", profile)

    y = np.arange(len(attrition))[::-1]
    axes[0, 1].barh(y, attrition["n"], color=NULL)
    axes[0, 1].set_yticks(y, attrition["label"])
    axes[0, 1].set_xlabel("Participants")
    axes[0, 1].set_xlim(left=0)
    for position, value in zip(y, attrition["n"]):
        axes[0, 1].text(
            float(value),
            position,
            f" {int(value):,}",
            ha="left",
            va="center",
            fontsize=profile.annotation_font,
        )
    _panel_letter(axes[0, 1], "B", profile)
    _slide_title(axes[0, 1], "Longitudinal retention", profile)

    identity_row = identity.iloc[0]
    identity_values = [
        float(identity_row["observed_same_participant_stability_r"]),
        float(identity_row["random_matched_r_mean"]),
    ]
    axes[1, 0].barh([1, 0], identity_values, color=[RETINAL, NULL])
    axes[1, 0].axvline(0, color=REFERENCE, linestyle="--", linewidth=0.75)
    axes[1, 0].set_yticks([1, 0], ["Same participant", "Matched null"])
    axes[1, 0].set_xlabel("Baseline-follow-up acceleration r")
    _plot_header(
        axes[1, 0],
        ["Identity-matched control", f"Empirical $p$ = {fmt(identity_row.same_participant_r_empirical_p, 'p')}"],
        profile,
    )
    _panel_letter(axes[1, 0], "C", profile)

    term_labels = {
        "retinal_acceleration_bl": "Baseline acceleration",
        "followup_years": "Follow-up years",
        "quality_score_bl": "Baseline quality score",
        "quality_score_change": "Quality-score change",
        "quality_image_count_bl": "Baseline image count",
        "quality_image_count_change": "Image-count change",
        "Intercept": "Intercept",
    }
    quality = quality.copy()
    quality["label"] = quality["term"].map(term_labels).fillna(quality["term"])
    _forest(
        axes[1, 1],
        quality["label"],
        quality["coefficient"],
        quality["ci_low"],
        quality["ci_high"],
        None,
        profile,
        "Adjusted coefficient (95% CI)",
        RETINAL,
    )
    _panel_letter(axes[1, 1], "D", profile)
    _slide_title(axes[1, 1], "Quality-adjusted model", profile)
    if profile.name == "slide":
        axes[1, 1].set_title("", loc="left")
        axes[1, 1].set_title(
            "Quality-adjusted", fontweight="bold", loc="center", x=0.5, pad=7
        )
    return fig, [
        _record("A", [annual_source], [axes[0, 0]], n=len(annual), rows=len(annual)),
        _record(
            "B",
            [attrition_source],
            [axes[0, 1]],
            n=int(attrition.iloc[-1]["n"]),
            attrition=attrition.to_dict("records"),
        ),
        _record(
            "C",
            [identity_source],
            [axes[1, 0]],
            n=int(identity_row.get("n_matched_participants", 23502)),
            metrics=identity_row.to_dict(),
        ),
        _record(
            "D",
            [quality_source],
            [axes[1, 1]],
            n=int(pd.to_numeric(quality["n"], errors="coerce").min())
            if "n" in quality
            else None,
            coefficients=quality.to_dict("records"),
        ),
    ]


def _build_supplement(
    fid: str, profile: Profile, outdir: Path
) -> tuple[Figure, list[PanelRecord]]:
    specs = {
        "S1": [
            (Source("model_standard_metrics.csv", 12), "A"),
            (Source("chronological_model_5y_age_bin_performance.csv", 12), "B"),
        ],
        "S2": [
            (Source("table_1_methylation_included_vs_excluded.csv", 55), "A"),
            (Source("locked_demographic_performance.csv", 55), "B"),
        ],
        "S3": [
            (Source("chronological_model_tail_performance.csv", 12), "A"),
            (Source("three_age_paired_distance_tests.csv", 21), "B"),
            (Source("figure_02_acceleration_correlation_forest.csv", 21), "C"),
        ],
        "S4": [
            (Source("figure_S2_pca_loadings.csv", 5), "A"),
            (Source("figure_S2_profile_counts.csv", 5), "B"),
        ],
        "S6": [
            (Source("acuity_grip_cataract_quality_sensitivity.csv", 37), "A"),
            (Source("quality_threshold_performance_curve.csv", 45), "B"),
        ],
        "S7": [
            (Source("eye_specific_etdrs_associations.csv", 47), "A"),
            (
                Source("baseline_epigenetic_to_followup_retinal_associations.csv", 39),
                "B",
            ),
        ],
        "S8": [
            (Source("patient_clock_comorbidity_associations.csv", 28), "A"),
            (Source("comorbidity_incremental_prediction_metrics.csv", 30), "B"),
        ],
        "S9": [(Source("epigenetic_target_prediction_beyond_age.csv", 49), "A")],
        "S10": [(Source("restricted_phenotypes/figure_S10_restricted_associations.csv", 59), "A")],
        "S11": [
            (Source("longitudinal_retinal_change_repeatability.csv", 53), "A"),
            (Source("longitudinal_same_person_matched_null_test.csv", 53), "B"),
            (Source("longitudinal_quality_adjusted_stability.csv", 53), "C"),
        ],
    }
    entries = specs[fid]
    frames = [_read(outdir, s) for s, _ in entries]
    stack_for_slide = profile.name == "slide" and fid in {"S6", "S8"}
    ncols = (
        1 if fid in {"S3", "S7"} or stack_for_slide else (2 if len(entries) > 1 else 1)
    )
    nrows = math.ceil(len(entries) / ncols)
    height_mm = {"S2": 155, "S4": 110}.get(fid, min(220, 80 + 55 * nrows))
    height_slide = {"S2": 5.7, "S6": 5.3}.get(fid, min(4.6, 2.4 + 1.7 * nrows))
    fig = _figure(profile, height_mm, height_slide)
    if profile.name == "slide" and fid == "S6":
        gs = fig.add_gridspec(nrows, ncols, height_ratios=[0.64, 0.36])
    else:
        gs = fig.add_gridspec(nrows, ncols)
    records = []
    for idx, ((source, letter), frame) in enumerate(zip(entries, frames)):
        ax = fig.add_subplot(gs[idx // ncols, idx % ncols])
        _panel_letter(ax, letter, profile)
        title = {
            "S1": "Age-model diagnostics",
            "S2": "Selection and demographic performance",
            "S3": "Alternative cross-clock comparisons",
            "S4": "Three-clock decomposition",
            "S5": "Complete questionnaire associations",
            "S6": "Retinal sensitivity analyses",
            "S7": "Inter-eye and longitudinal specifications",
            "S8": "Exploratory comorbidity analyses",
            "S9": "Methylation prediction beyond age",
            "S10": "Epigenetic-definition robustness",
            "S11": "Longitudinal repeatability and quality",
        }[fid]
        if fid not in {"S2", "S4"}:
            _slide_title(ax, title, profile)
        # Preserve familiar scientific encodings where the persisted schema permits.
        if fid == "S2" and idx == 0:
            work = frame.loc[frame.standardized_difference.notna()].copy()
            work = work.loc[work.standardized_difference.abs().nlargest(14).index]
            labels = work.variable.str.replace("racial_background=", "Race: ", regex=False)
            labels = labels.str.replace("sex_labeled=", "Sex: ", regex=False)
            labels = labels.str.replace("ethnicity_spirometry_labeled=", "Spirom.: ", regex=False)
            y = np.arange(len(work))[::-1]
            ax.barh(y, work.standardized_difference, color=NULL)
            ax.set_yticks(y, labels.str.replace("_", " ", regex=False))
            ax.set_xlabel("Standardized difference")
            _slide_title(ax, "Methylation-subset selection", profile)
        elif fid == "S2" and idx == 1:
            work = frame.pivot(index=["group_variable", "group_level"], columns="phase", values="mae")
            labels = [
                f"Spirom.: {level}" if variable == "ethnicity_spirometry_labeled" else str(level)
                for variable, level in work.index
            ]
            y = np.arange(len(work))[::-1]
            for phase, marker, color in [
                ("Discovery grouped OOF", "o", RETINAL), ("Locked validation", "s", EPIGENETIC)
            ]:
                if phase in work:
                    ax.plot(work[phase], y, marker=marker, color=color, linestyle="none",
                            label="Discovery" if phase.startswith("Discovery") else "Locked")
            ax.set_yticks(y, labels)
            ax.set_xlabel("MAE (years)")
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                      frameon=False, fontsize=profile.tick_font)
            ax.set_xlim(left=0)
        elif fid == "S1" and idx == 0:
            work = frame.loc[
                frame["analysis"].astype(str).str.contains("participant", case=False)
            ].copy()
            work["short_label"] = (
                work["analysis"]
                .astype(str)
                .str.replace("Chronological age head: ", "Retinal: ", regex=False)
                .str.replace("baseline participant", "baseline", regex=False)
            )
            y = np.arange(len(work))[::-1]
            colors = [RETINAL] + [EPIGENETIC] * max(0, len(work) - 1)
            ax.barh(y, work["mae"], color=colors)
            ax.set_yticks(y, work["short_label"])
            ax.set_xlabel("MAE (years)")
        elif fid == "S1" and idx == 1:
            work = frame.sort_values("target_mean", kind="stable")
            ax.plot(
                work["target_mean"], work["mae"], marker="o", color=RETINAL, label="MAE"
            )
            ax.plot(
                work["target_mean"],
                work["mean_error"].abs(),
                marker="o",
                color=NULL,
                label="Absolute bias",
            )
            ax.set_xlabel("Mean chronological age in 5-year bin")
            ax.set_ylabel("Error (years)")
            ax.legend(frameon=False)
        elif fid == "S3" and idx == 0:
            _slide_title(ax, "Age-tail error", profile)
            work = frame.set_index("age_distribution_stratum").reindex(
                ["Lower 10% age tail", "Central 80%", "Upper 10% age tail"]
            )
            y = np.arange(len(work))[::-1]
            ax.barh(y, work["mean_error"], color=RETINAL)
            ax.axvline(0, linestyle="--", color=REFERENCE, linewidth=0.75)
            ax.set_yticks(y, work.index)
            ax.set_xlabel("Mean retinal-age error (years)")
        elif fid == "S3" and idx == 1:
            _slide_title(ax, "Alternative distance definitions", profile)
            work = frame.copy()
            clock_short = np.where(
                work["clock_label"].astype(str).str.contains("Horvath", case=False),
                "Horvath",
                "Hannum",
            )
            comparison_short = np.where(
                work["hypothesis"]
                .astype(str)
                .str.contains("< Retinal", case=False, regex=False),
                "vs retinal-chronological",
                "vs epigenetic-chronological",
            )
            labels = pd.Series(clock_short) + ": " + pd.Series(comparison_short)
            _forest(
                ax,
                labels,
                work["mean_distance_difference"],
                work["mean_difference_ci_low"],
                work["mean_difference_ci_high"],
                work["wilcoxon_fdr_q"],
                profile,
                "Paired distance difference (years)",
                NULL,
            )
        elif fid == "S3" and idx == 2:
            _slide_title(ax, "Alternative acceleration definitions", profile)
            work = frame.copy()
            q_col = "pearson_fdr_q" if "pearson_fdr_q" in work else "fdr_q_global"
            _forest(
                ax,
                work.get("label", work["measure"]).astype(str),
                work.pearson_r,
                work.pearson_ci_low,
                work.pearson_ci_high,
                work[q_col],
                profile,
                "Pearson r with retinal acceleration",
                EPIGENETIC,
                symmetric=True,
                null_band=0.02,
            )
        elif fid == "S4" and idx == 0:
            work = frame.copy()
            component_labels = {
                "Shared aging": "Shared aging",
                "Retinal vs epigenetic": "Retinal vs epigenetic",
                "Horvath vs Hannum": "Horvath vs Hannum",
            }
            if profile.name == "slide":
                component_labels = {
                    "Shared aging": "Shared aging",
                    "Retinal vs epigenetic": "Retinal vs\nDNAm",
                    "Horvath vs Hannum": "Horvath vs\nHannum",
                }
            x = np.arange(len(work))
            width = 0.24
            for offset, column, label, color in (
                (-width, "Retinal", "Retinal", RETINAL),
                (0, "Horvath", "Horvath", EPIGENETIC),
                (width, "Hannum", "Hannum", NULL),
            ):
                ax.bar(x + offset, work[column], width, label=label, color=color)
            ax.axhline(0, linestyle="--", color=REFERENCE, linewidth=0.75)
            ax.set_xticks(
                x,
                work["component_role"]
                .map(component_labels)
                .fillna(work["component_role"]),
                rotation=22 if profile.name == "publication" else 0,
                ha="right" if profile.name == "publication" else "center",
            )
            ax.set_ylabel("PCA loading")
            ax.legend(frameon=False, loc="upper right")
            _manuscript_heading(ax, "PCA loadings per model", profile)
        elif fid == "S4" and idx == 1:
            work = frame.copy()
            y = np.arange(len(work))[::-1]
            bars = ax.barh(y, work["participants"], color=NULL)
            ax.bar_label(bars, padding=3, fontsize=profile.annotation_font)
            ax.set_xlim(0, work.participants.max() * 1.14)
            ax.set_yticks(y, work["three_clock_profile"].astype(str))
            ax.set_xlabel("Participants")
            _manuscript_heading(ax, "Three-clock acceleration profiles", profile)
        elif fid == "S5":
            work = frame.loc[
                frame.get("manuscript_eligible", True).astype(bool)
                if "manuscript_eligible" in frame
                else slice(None)
            ].copy()
            work = work.sort_values(
                "incremental_r2", ascending=False, kind="stable"
            ).head(27)
            work["incremental_r2_percent"] = 100 * work.incremental_r2
            y = np.arange(len(work))[::-1]
            colors = np.where(
                work["outcome"].eq("z_retinal_acceleration"),
                RETINAL,
                np.where(work["fdr_q_global"].lt(0.05), EPIGENETIC, NULL),
            )
            ax.barh(y, work["incremental_r2_percent"], color=colors)
            ax.set_yticks(y, work["variable_label"].astype(str))
            ax.set_xlabel("Incremental $R^2$ (%)")
        elif (
            fid in {"S6", "S8", "S10"}
            and idx == 0
            and {"variable", "analysis", "fdr_q_within_analysis"}.issubset(
                frame.columns
            )
        ):
            work = frame.copy()
            work["display_variable"] = work["variable"].map(
                lambda value: VARIABLE_LABELS.get(str(value), str(value))
            )
            compact_labels = {
                "Average grip strength": "Grip: average",
                "Maximum grip strength": "Grip: maximum",
                "Grip strength, trial 1": "Grip: trial 1",
                "Grip strength, trial 2": "Grip: trial 2",
                "Grip strength, trial 3": "Grip: trial 3",
                "Ever had cataracts": "Cataract history",
                "Cataracts on vision testing": "Cataract on testing",
                "Bilateral ETDRS acuity": "Acuity: bilateral",
                "Left-eye ETDRS acuity": "Acuity: left",
                "Left-eye pinhole ETDRS acuity": "Acuity: left pinhole",
                "Right-eye ETDRS acuity": "Acuity: right",
                "Right-eye pinhole ETDRS acuity": "Acuity: right pinhole",
            }
            work["display_variable"] = work["display_variable"].replace(compact_labels)
            analysis_labels = {
                "primary_unadjusted": "Primary",
                "primary_retinal_cataract_adjusted": "+ cataract",
                "strict_quality_unadjusted": "Strict quality",
                "strict_quality_cataract_adjusted": "Both",
            }
            work["analysis_short"] = (
                work["analysis"].map(analysis_labels).fillna(work["analysis"])
            )
            work["minus_log10_q"] = -np.log10(
                work.fdr_q_within_analysis.clip(lower=1e-300)
            )
            _heatmap_panel(
                fig,
                ax,
                work,
                "display_variable",
                "analysis_short",
                "minus_log10_q",
                profile,
                MINUS + "log10 q",
            )
            ax.set_xlabel("")
            for tick in ax.get_xticklabels():
                tick.set_rotation(20)
                tick.set_ha("right")
            _slide_title(ax, "Association robustness", profile)
        elif fid == "S6" and idx == 1:
            work = frame.sort_values("retained_fraction", kind="stable")
            ax.plot(
                100 * work["retained_fraction"],
                work["mae"],
                marker="o",
                color=RETINAL,
            )
            ax.set_xlabel("Best-quality images retained (%)")
            ax.set_ylabel("MAE (years)")
            _slide_title(ax, "Image-quality threshold", profile)
        elif fid == "S7" and idx == 0:
            work = frame.copy()
            labels = work["eye"].map({"R": "Right", "L": "Left"}).fillna(work["eye"])
            measure_labels = work["variable"].map(
                lambda value: VARIABLE_LABELS.get(str(value), str(value))
            )
            labels = labels.astype(str) + " eye: " + measure_labels.astype(str)
            _forest(
                ax,
                labels,
                work["coefficient_years_per_sd"],
                work["ci_low"],
                work["ci_high"],
                work["fdr_q_value"],
                profile,
                "Retinal-age difference (years per SD ETDRS)",
                RETINAL,
            )
            _slide_title(ax, "Same-eye acuity models", profile)
        elif fid == "S7" and idx == 1:
            work = frame.copy()
            label_map = {
                "z_epigenetic_mean_acceleration": "Mean epi.",
                "z_horvath_acceleration": "Horvath",
                "z_hannum_acceleration": "Hannum",
                "shared_aging_pc": "Shared PC",
                "retina_vs_epigenetic_pc": "R–E PC",
            }
            work["Predictor"] = (
                work["predictor"].map(label_map).fillna(work["predictor"])
            )
            work["β"] = work["coefficient"].map(lambda value: fmt(value, "beta"))
            work["95% CI"] = work.apply(
                lambda row: f"{fmt(row.ci_low, 'beta')}–{fmt(row.ci_high, 'beta')}",
                axis=1,
            )
            work["p"] = work["p_value"].map(lambda value: fmt(value, "p"))
            work["q"] = work["fdr_q_value"].map(lambda value: fmt(value, "q"))
            ax.set_axis_off()
            table_artist = ax.table(
                cellText=work[["Predictor", "β", "95% CI", "p", "q"]].values,
                colLabels=["Predictor", "β", "95% CI", "p", "q"],
                loc="center",
                cellLoc="left",
                colLoc="left",
                colWidths=[0.25, 0.12, 0.30, 0.135, 0.135],
            )
            table_artist.auto_set_font_size(False)
            table_artist.set_fontsize(profile.annotation_font)
            table_artist.scale(1, 1.35)
            for (row_index, _), cell_artist in table_artist.get_celld().items():
                if row_index == 0:
                    cell_artist.set_facecolor(VERY_LIGHT_GRAY)
                    cell_artist.get_text().set_fontweight("bold")
            _slide_title(ax, "Longitudinal specifications", profile)
        elif fid == "S8" and idx == 0:
            predictors = {
                "z_retinal_acceleration": ("Retinal", RETINAL, 0.12),
                "z_epigenetic_mean_acceleration": ("Epigenetic", EPIGENETIC, -0.12),
            }
            work = frame.loc[
                frame["framework"].eq("mutually_adjusted_clocks")
                & frame["predictor"].isin(predictors)
            ].copy()
            outcomes = list(dict.fromkeys(work["outcome_label"].astype(str)))
            base_y = np.arange(len(outcomes))[::-1]
            ax.axvline(1, linestyle="--", color=REFERENCE, linewidth=0.75)
            for predictor, (label, color, offset) in predictors.items():
                rows = (
                    work.loc[work["predictor"].eq(predictor)]
                    .set_index("outcome_label")
                    .reindex(outcomes)
                )
                ax.errorbar(
                    rows["odds_ratio"],
                    base_y + offset,
                    xerr=np.vstack(
                        [
                            rows["odds_ratio"] - rows["ci_low"],
                            rows["ci_high"] - rows["odds_ratio"],
                        ]
                    ),
                    fmt="o",
                    color=color,
                    capsize=2,
                    label=label,
                )
            ax.set_yticks(base_y, outcomes)
            ax.set_xlabel("Adjusted odds ratio (95% CI)")
            ax.legend(
                frameon=True,
                facecolor=WHITE,
                edgecolor=LIGHT_GRAY,
                framealpha=0.92,
                ncols=2,
                loc="lower right",
                bbox_to_anchor=(1.0, 1.02),
            )
            s8_header = ["Clock–comorbidity associations"] if profile.name == "slide" else []
            if not work["significant_fdr_0_05"].fillna(False).any():
                s8_header.append("No associations met the FDR cutoff")
            if s8_header:
                _plot_header(ax, s8_header, profile)
        elif fid == "S8" and idx == 1:
            work = frame.loc[frame["delta_auc_vs_base"].notna()].copy()
            model_labels = {
                "base_plus_retinal_increment_vs_base": "Retinal",
                "base_plus_epigenetic_increment_vs_base": "DNAm",
                "base_plus_both_increment_vs_base": "Both",
                "base_plus_orthogonal_components_increment_vs_base": "PCs",
                "base_plus_direct_discordance_increment_vs_base": "Clock\ndifferences",
            }
            work["model_short"] = work["model"].map(model_labels).fillna(work["model"])
            _heatmap_panel(
                fig,
                ax,
                work,
                "outcome_label",
                "model_short",
                "delta_auc_vs_base",
                profile,
                "OOF ΔAUC versus base",
            )
            ax.set_xlabel("")
            _slide_title(ax, "Incremental discrimination", profile)
        elif fid == "S9":
            work = frame.copy()
            y = np.arange(len(work))[::-1]
            ax.axvline(0, linestyle="--", color=REFERENCE, linewidth=0.75)
            ax.errorbar(
                work["delta_r2_beyond_age"],
                y,
                xerr=np.vstack(
                    [
                        work["delta_r2_beyond_age"] - work["delta_r2_ci_low"],
                        work["delta_r2_ci_high"] - work["delta_r2_beyond_age"],
                    ]
                ),
                fmt="o",
                color=RETINAL,
                capsize=2,
            )
            ax.set_yticks(y, work["clock_label"].astype(str))
            ax.set_xlabel("Incremental $R^2$ beyond chronological age")
        elif fid == "S10" and {
            "variable_label",
            "outcome_label",
            "incremental_r2",
        }.issubset(frame.columns):
            work = frame.copy()
            if "publication_label" in work:
                work["variable_label"] = work["publication_label"]
            work["outcome_label"] = work["outcome_label"].replace(
                {
                    "Mean Horvath-Hannum acceleration": "Mean DNAm",
                    "Cross-fitted Horvath acceleration": "Horvath",
                    "Cross-fitted Hannum acceleration": "Hannum",
                    "Released acceleration difference": "Released difference",
                    "Released residual acceleration": "Released residual",
                }
            )
            work["incremental_r2_percent"] = 100 * work.incremental_r2
            _heatmap_panel(
                fig,
                ax,
                work,
                "variable_label",
                "outcome_label",
                "incremental_r2_percent",
                profile,
                "Incremental $R^2$ (%)",
            )
        elif fid == "S11" and idx == 0:
            work = frame.copy()
            labels = (
                work["analysis"]
                .astype(str)
                .str.replace(
                    "All participants with baseline and F1 retinal predictions",
                    "All participants",
                    regex=False,
                )
            )
            y = np.arange(len(work))[::-1]
            ax.barh(y, work["acceleration_stability_r"], color=RETINAL)
            ax.set_yticks(y, labels)
            ax.set_xlabel("Baseline-follow-up retinal acceleration r")
        elif fid == "S11" and idx == 1:
            row = frame.iloc[0]
            values = [
                row["observed_same_participant_stability_r"],
                row["random_matched_r_mean"],
            ]
            ax.barh([1, 0], values, color=[RETINAL, NULL])
            ax.axvline(0, linestyle="--", color=REFERENCE, linewidth=0.75)
            ax.set_yticks([1, 0], ["Same participant", "Matched null"])
            ax.set_xlabel("Baseline-follow-up acceleration r")
        elif {"coefficient", "ci_low", "ci_high"}.issubset(frame.columns):
            label = next(
                (
                    c
                    for c in ("variable_label", "predictor", "term", "outcome_label")
                    if c in frame
                ),
                frame.columns[0],
            )
            work = frame.dropna(subset=["coefficient", "ci_low", "ci_high"]).head(16)
            q = work["fdr_q_value"] if "fdr_q_value" in work else None
            _forest(
                ax,
                work[label].astype(str),
                work.coefficient,
                work.ci_low,
                work.ci_high,
                q,
                profile,
                "Estimate (95% CI)",
                RETINAL,
            )
        elif {"odds_ratio", "ci_low", "ci_high"}.issubset(frame.columns):
            label = next(
                (c for c in ("outcome_label", "predictor") if c in frame),
                frame.columns[0],
            )
            work = frame.dropna(subset=["odds_ratio", "ci_low", "ci_high"]).head(16)
            y = np.arange(len(work))[::-1]
            ax.axvline(1, linestyle="--", color=REFERENCE, linewidth=0.75)
            ax.errorbar(
                work.odds_ratio,
                y,
                xerr=np.vstack(
                    [work.odds_ratio - work.ci_low, work.ci_high - work.odds_ratio]
                ),
                fmt="o",
                color=NULL,
            )
            ax.set_yticks(y, work[label].astype(str))
            ax.set_xscale("log")
            ax.set_xlabel("Adjusted odds ratio (95% CI)")
        else:
            _table_panel(ax, frame, profile, max_rows=16)
        n = (
            int(frame.n.min())
            if "n" in frame and pd.to_numeric(frame.n, errors="coerce").notna().any()
            else None
        )
        records.append(_record(letter, [source], [ax], n=n, rows=int(len(frame))))
    for idx in range(len(entries), nrows * ncols):
        fig.add_subplot(gs[idx // ncols, idx % ncols]).set_axis_off()
    return fig, records


def _build_manuscript_s2(
    profile: Profile, outdir: Path
) -> tuple[Figure, list[PanelRecord]]:
    eye_src = Source("figure_04_inter_eye_points.parquet", 47)
    eye_met = Source("inter_eye_reliability.csv", 47)
    long_src = Source("figure_04_longitudinal_points.parquet", 53)
    long_met = Source("longitudinal_retinal_change_repeatability.csv", 53)
    sensitivity_src = Source("acuity_grip_cataract_quality_sensitivity.csv", 37)
    primary_src = Source("restricted_phenotypes/all_restricted_associations.csv", 38)
    primary = _read(outdir, primary_src)
    primary = primary.loc[primary.outcome.eq("z_retinal_acceleration")].set_index("variable")
    eye = _read(outdir, eye_src, ["right_retinal_age", "left_retinal_age"])
    agreement = _read(outdir, eye_met).iloc[0]
    longitudinal = _read(outdir, long_src, ["retinal_acceleration_bl", "retinal_acceleration_f1"])
    stability = _read(outdir, long_met)
    stability = stability.loc[stability.analysis.str.startswith("All participants")].iloc[0]
    effect = _read(outdir, sensitivity_src)
    variables = {
        "GS_EXAM_MAX_COM": "Maximum grip strength",
        "VA_ETDRS_BOTH_NB_COM": "Bilateral ETDRS acuity",
    }
    specifications = {
        "primary_unadjusted": "Primary",
        "primary_retinal_cataract_adjusted": "+ cataract adjustment",
        "strict_quality_unadjusted": "Strict image quality",
        "strict_quality_cataract_adjusted": "Strict quality + cataract",
    }
    fig = _figure(profile, 169, 6.0)
    grid = fig.add_gridspec(2, 1, height_ratios=[1.2, 1])
    top = grid[0].subgridspec(1, 2, wspace=0.10)
    ax_a, ax_b = (fig.add_subplot(top[0, col]) for col in range(2))
    ax_c = fig.add_subplot(grid[1])
    mean_age = (eye.right_retinal_age + eye.left_retinal_age) / 2
    difference = eye.right_retinal_age - eye.left_retinal_age
    a = ax_a.hexbin(mean_age, difference, gridsize=35, mincnt=1, cmap="viridis", rasterized=True)
    mean = agreement.mean_right_minus_left_years
    spread = 1.96 * agreement.sd_right_minus_left_years
    for limit, style in [(mean, "-"), (mean - spread, "--"), (mean + spread, "--")]:
        ax_a.axhline(limit, linestyle=style, color=REFERENCE, linewidth=0.75)
    ax_a.set(xlabel="Mean inter-eye age (years)\n"
             f"$n$ = {fmt(agreement.n_paired_participants, 'n')}; bias = {fmt(mean, 'years')} y\n"
             f"95% limits: {fmt(mean-spread, 'years')} to {fmt(mean+spread, 'years')} y",
             ylabel="Right − left age (years)")
    ax_a.xaxis.label.set_size(profile.annotation_font)
    x, y = longitudinal.retinal_acceleration_bl, longitudinal.retinal_acceleration_f1
    b = ax_b.hexbin(x, y, gridsize=35, mincnt=1, cmap="viridis", rasterized=True)
    bounds = _equal_limits(x, y)
    ax_b.plot(bounds, bounds, "--", color=REFERENCE, linewidth=0.75)
    ax_b.set(xlim=bounds, ylim=bounds,
             xlabel="Baseline acceleration (years)\n"
             f"$n$ = {fmt(stability.n, 'n')}; $r$ = {fmt(stability.acceleration_stability_r, 'r')}\n"
             f"Mean follow-up = {fmt(stability.mean_followup_years, 'years')} y",
             ylabel="Follow-up acceleration\n(years)" if profile.name == "slide"
             else "Follow-up acceleration (years)")
    ax_b.xaxis.label.set_size(profile.annotation_font)
    for plot, ax in [(a, ax_a), (b, ax_b)]:
        _add_colorbar(
            fig, plot, ax=ax, orientation="horizontal", fraction=0.06, pad=0.13,
            label="Participants per hexbin",
        )
    combined_rows = []
    for variable, label in variables.items():
        rows = effect.loc[effect.variable.eq(variable)].set_index("analysis").reindex(specifications).copy()
        rows["display_q"] = rows.fdr_q_within_analysis
        for field in ("standardized_coefficient", "coefficient_ci_low", "coefficient_ci_high"):
            rows.loc["primary_unadjusted", field] = primary.loc[variable, field]
        rows.loc["primary_unadjusted", "display_q"] = primary.loc[variable, "fdr_q_global"]
        rows["series_label"] = [f"{label} · {specifications[key]}" for key in rows.index]
        combined_rows.append(rows.reset_index())
    forest = pd.concat(combined_rows, ignore_index=True)
    _forest(
        ax_c, forest.series_label, forest.standardized_coefficient,
        forest.coefficient_ci_low, forest.coefficient_ci_high, forest.display_q,
        profile, "Standardized coefficient (95% CI)", RETINAL,
    )
    ax_c.axhline(3.5, color=LIGHT_GRAY, linewidth=0.7)
    ax_c.xaxis.label.set_text(
        "Standardized coefficient (95% CI)\n"
        "Primary: scan-wide FDR; sensitivity: within-specification FDR"
    )
    ax_c.xaxis.label.set_size(profile.annotation_font)
    for ax, letter, title in zip(
        (ax_a, ax_b, ax_c), "ABC",
        ("Inter-Eye\nRetinal-Age Agreement", "Same-Person\nLongitudinal Stability",
         "Association Estimates Across Specifications"),
    ):
        panel = _panel_letter(ax, letter, profile)
        if profile.name == "slide" and letter in "AB":
            panel.set_position((-0.065, 1.12))
        _manuscript_heading(ax, title, profile, serif=True)
    return fig, [
        _record("A", [eye_src, eye_met], [ax_a], n=int(agreement.n_paired_participants),
                metrics=agreement.to_dict()),
        _record("B", [long_src, long_met], [ax_b], n=int(stability.n), metrics=stability.to_dict()),
        _record("C", [sensitivity_src, primary_src], [ax_c],
                associations=forest.to_dict("records")),
    ]


def _build_s13(profile: Profile, outdir: Path) -> tuple[Figure, list[PanelRecord]]:
    source = Source("table_S4_bmi_sensitivity.csv", 10)
    fields = ["stage", "specification", "n", "estimable_associations",
              "nominal_p_lt_0_05", "global_q_lt_0_05"]
    frame = _read(outdir, source, fields)
    stages = (
        ("burden", "Observed disease count"),
        ("burden_complete", "All nine conditions recorded"),
    )
    specs = ("matched_without_bmi", "matched_with_bmi")
    fig = _figure(profile, 100, 4.1)
    grid = fig.add_gridspec(2, 2, height_ratios=[0.25, 1])
    header = fig.add_subplot(grid[0, :])
    header.set_axis_off()
    header.text(
        0.5, 0.85, "Disease-Burden Associations With and Without BMI",
        transform=header.transAxes, ha="center", va="center", fontfamily="serif",
        fontsize=profile.axis_font, fontweight="bold",
    )
    series = (
        ("nominal_p_lt_0_05", "Raw p < 0.05", "#D7E1EE"),
        ("global_q_lt_0_05", "FDR q < 0.05", RETINAL),
    )
    handles = [Rectangle((0, 0), 1, 1, facecolor=color, edgecolor=RETINAL, label=label)
               for _, label, color in series]
    header.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    records = []
    for i, (stage, title) in enumerate(stages):
        matched = pd.DataFrame([
            _row(frame, frame.stage.eq(stage) & frame.specification.eq(spec), source, f"{stage}: {spec}")
            for spec in specs
        ])
        if matched.n.nunique() != 1 or matched.estimable_associations.nunique() != 1:
            raise ValueError(f"Figure S13 requires equal sample sizes and test counts for {stage}")
        n = int(matched.n.iloc[0])
        tests = int(matched.estimable_associations.iloc[0])
        if n < 1 or tests != 7:
            raise ValueError(f"Figure S13 requires all seven acceleration definitions and a matched sample for {stage}")
        if not (matched.global_q_lt_0_05.le(matched.nominal_p_lt_0_05)
                & matched.nominal_p_lt_0_05.le(tests) & matched.global_q_lt_0_05.ge(0)).all():
            raise ValueError(f"Invalid significance counts for {stage}")

        ax = fig.add_subplot(grid[1, i])
        _panel_letter(ax, "AB"[i], profile).set_position((-0.09, 1.01))
        _manuscript_heading(ax, f"{title}\nSame participants in both models ($n$ = {n:,})", profile)
        for offset, (column, _, color) in zip((-0.17, 0.17), series):
            bars = ax.bar(np.arange(2) + offset, matched[column], width=0.30,
                          color=color, edgecolor=RETINAL)
            ax.bar_label(bars, padding=3, fontsize=profile.annotation_font)
        ax.set_ylim(0, tests + 0.6)
        ax.set_yticks(range(tests + 1))
        ax.set_xticks([0, 1], ["Without BMI", "With BMI"])
        if i == 0:
            ax.set_ylabel("Associations below threshold (of 7)")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=LIGHT_GRAY)
        records.append(_record("AB"[i], [source], [header, ax], n=n,
                               results=matched[fields].to_dict("records")))
    return fig, records


BUILDERS: Mapping[str, Callable[[Profile, Path], tuple[Figure, list[PanelRecord]]]] = {
    "01": _build_01,
    "02": _build_02,
    "03": _build_03,
    "04": _build_04,
    "05": _build_05,
    **{
        f"S{i}": (lambda p, o, f=f"S{i}": _build_supplement(f, p, o))
        for i in range(1, 12)
    },
}
BUILDERS = {
    **BUILDERS,
    "S1": _build_s1,
    "S2": _build_manuscript_s2,
    "S3": lambda p, o: _build_supplement("S4", p, o),
    "S4": lambda p, o: _build_supplement("S2", p, o),
    "S5": _build_s5,
    "S11": _build_s11,
    "S12": lambda p, o: _build_supplement("S3", p, o),
    "S13": _build_s13,
}


def _normalize_figure_id(figure_id: str) -> str:
    value = str(figure_id).upper().replace("FIGURE", "").replace("_", "").strip()
    if value.startswith("S"):
        return "S" + str(int(value[1:]))
    return f"{int(value):02d}"


def _encode_local_file(fig: Figure, path: Path, profile: Profile, bbox=None) -> None:
    """Encode on a seekable local filesystem, never directly on /Volumes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    common = {
        "dpi": profile.dpi,
        "transparent": profile.transparent,
        "bbox_inches": bbox,
    }
    if path.suffix == ".pdf":
        common["metadata"] = {
            "Title": path.stem,
            "Author": "CLSA retinal aging study",
            "Creator": "CLSA deterministic figure renderer",
            "CreationDate": FIXED_PDF_DATE,
            "ModDate": FIXED_PDF_DATE,
        }
    elif path.suffix == ".png":
        common["metadata"] = {"Software": "CLSA deterministic figure renderer"}
    elif path.suffix == ".tif":
        common["pil_kwargs"] = {"compression": "tiff_lzw"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.savefig(path, **common)
    missing = [str(item.message) for item in caught if "Glyph" in str(item.message)]
    if missing:
        raise AssertionError(
            f"Missing glyph while saving {path}: " + "; ".join(missing[:6])
        )


def _save(fig: Figure, path: Path, profile: Profile, bbox=None) -> None:
    """Encode locally, then publish with sequential writes supported by UC Volumes.

    LZW TIFF encoding updates/seeks within its header. Unity Catalog's mounted
    filesystem need not support those operations. Keep the original filename
    during local encoding so PDF/PNG metadata and deterministic bytes stay the
    same. Existing outputs are touched only after successful local encoding.
    """
    path = Path(path)
    preferred = Path("/local_disk0/tmp")
    local_root = (
        preferred if preferred.is_dir() and os.access(preferred, os.W_OK) else None
    )
    with tempfile.TemporaryDirectory(
        prefix="clsa-figure-export-", dir=local_root
    ) as staging:
        local_path = Path(staging) / path.name
        _encode_local_file(fig, local_path, profile, bbox)
        if path.suffix.lower() in {".tif", ".tiff"}:
            from PIL import Image

            with Image.open(local_path) as encoded:
                encoded.load()
                if encoded.tag_v2.get(259) != 5:
                    raise AssertionError(f"TIFF is not LZW compressed: {path}")
                dpi = encoded.info.get("dpi", ())
                if len(dpi) != 2 or any(
                    abs(float(value) - profile.dpi) > 0.1 for value in dpi
                ):
                    raise AssertionError(
                        f"TIFF DPI does not match {profile.dpi}: {path}"
                    )
        path.parent.mkdir(parents=True, exist_ok=True)
        with local_path.open("rb") as source, path.open("wb") as destination:
            shutil.copyfileobj(source, destination, length=8 * 1024 * 1024)
        if path.stat().st_size != local_path.stat().st_size:
            raise OSError(f"Published figure size mismatch: {path}")


def _pdf_text_check(path: Path, axis_labels: Sequence[str]) -> None:
    candidates = [
        shutil.which("pdftotext"),
        "/Users/adogan/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/poppler/bin/pdftotext",
    ]
    binary = next((c for c in candidates if c and Path(c).is_file()), None)
    if binary is None:
        warnings.warn(
            "pdftotext unavailable; selectable-text check skipped", RuntimeWarning
        )
        return
    result = subprocess.run(
        [str(binary), str(path), "-"], capture_output=True, text=True, check=True
    )
    normalized = " ".join(result.stdout.split())
    expected = [lab for lab in axis_labels if lab and len(lab) > 2]
    # MathText is extracted with inserted spaces (for example R^2 -> R 2),
    # so test stable alphabetic label tokens rather than exact PDF spacing.
    expected_tokens = [
        token
        for label in expected
        for token in re.findall(r"[A-Za-z]{4,}", label.replace("$", " "))
    ]
    if not normalized:
        raise AssertionError(f"PDF selectable-text check failed for {path}; no text")
    if expected_tokens and not any(token in normalized for token in expected_tokens):
        raise AssertionError(
            f"PDF selectable-text check failed for {path}; expected one of {expected[:4]}"
        )


def _manifest_path(outdir: Path) -> Path:
    return Path(outdir) / "figure_manifest.json"


def _update_manifest(
    outdir: Path,
    fid: str,
    profile: Profile,
    fig: Figure,
    records: list[PanelRecord],
    paths: list[Path],
    smallest: float,
) -> None:
    path = _manifest_path(outdir)
    manifest = (
        json.loads(path.read_text())
        if path.is_file()
        else {"schema_version": 1, "seed": SEED, "figures": {}}
    )
    key = f"figure_{fid}"
    entry = manifest["figures"].setdefault(key, {"profiles": {}, "panels": {}})
    width, height = fig.get_size_inches()
    entry["profiles"][profile.name] = {
        "paths": [str(p) for p in paths if "/panels/" not in str(p)],
        "width_in": float(width),
        "height_in": float(height),
        "width_mm": float(width * MM_PER_INCH),
        "height_mm": float(height * MM_PER_INCH),
        "smallest_font_pt": smallest,
        "settings": asdict(profile),
        "font": resolve_font(),
    }
    prior_panels = entry["panels"]
    entry["panels"] = {}
    for record in records:
        output_paths = prior_panels.get(record.panel, {}).get("output_paths", {}).copy()
        output_paths[profile.name] = record.output_paths.get(profile.name, [])
        entry["panels"][record.panel] = {
            "sources": _source_dict(record.sources),
            "n": record.n,
            "statistics": record.statistics,
            "output_paths": output_paths,
        }
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )


def _flatten_numeric(value, path: tuple[str, ...] = ()):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _flatten_numeric(item, (*path, str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _flatten_numeric(item, (*path, str(index)))
    elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, bool
    ):
        if math.isfinite(float(value)):
            yield path, float(value)


def _number_manifest_check(records: list[PanelRecord], outdir: Path) -> None:
    """Compare manifest-bound numeric values with persisted source tables."""
    payload = [
        {"n": r.n, "statistics": r.statistics, "sources": _source_dict(r.sources)}
        for r in records
    ]
    encoded = json.dumps(payload, allow_nan=False, sort_keys=True, default=str)
    if json.loads(encoded) != json.loads(
        json.dumps(json.loads(encoded), sort_keys=True)
    ):
        raise AssertionError("Manifest numeric round-trip failed")
    derived_roots = {
        "cohort_counts",
        "fdr_families",
        "support_threshold",
        "age_bins",
        "rows",
    }
    for record in records:
        source_numbers: list[float] = []
        for source in record.sources:
            if "01_private" in Path(source.file).parts:
                continue  # The builder checks predictions against the aggregate metrics.
            frame = _read(outdir, source)
            for column in frame.columns:
                values = pd.to_numeric(frame[column], errors="coerce").dropna()
                source_numbers.extend(values.astype(float).tolist())
        source_array = np.asarray(source_numbers, dtype=float)
        for path, value in _flatten_numeric(record.statistics):
            if path and path[0] in derived_roots:
                continue
            if source_array.size == 0 or not np.any(
                np.isclose(source_array, value, rtol=0, atol=5e-5)
            ):
                raise AssertionError(
                    f"Panel {record.panel} manifest value {'.'.join(path)}={value:.6g} "
                    "does not match any persisted source value at four-decimal precision"
                )


def verify_manifest_against_sources(outdir: Path) -> None:
    """Re-read the provenance record and validate its numeric payload."""
    path = _manifest_path(Path(outdir))
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest = json.loads(path.read_text())
    for figure in manifest.get("figures", {}).values():
        for panel_name, panel in figure.get("panels", {}).items():
            record = PanelRecord(
                panel=panel_name,
                sources=[Source(**source) for source in panel.get("sources", [])],
                n=panel.get("n"),
                statistics=panel.get("statistics", {}),
            )
            _number_manifest_check([record], Path(outdir))


def render_figure(figure_id: str, profile: str, outdir: Path) -> list[Path]:
    """Render one figure and all of its panels from persisted statistics.

    Parameters
    ----------
    figure_id:
        ``1`` through ``5`` or ``S1`` through ``S13``.
    profile:
        ``publication`` or ``slide``.
    outdir:
        The notebook's ``figure_root``.  Statistics are read from sibling
        ``03_statistics`` unless ``CLSA_STATISTICS_ROOT`` is set.
    """
    fid = _normalize_figure_id(figure_id)
    if profile not in PROFILES:
        raise ValueError("profile must be 'publication' or 'slide'")
    if fid not in BUILDERS:
        raise KeyError(f"Unknown figure id {figure_id!r}")
    prof = PROFILES[profile]
    outdir = Path(outdir)
    np.random.seed(SEED)
    random.seed(SEED)
    with mpl.rc_context(_style(prof)):
        fig, records = BUILDERS[fid](prof, outdir)
        _finalize_axes(fig, prof)
        smallest = assert_text_legible(fig, profile)
        # The first draw above resolves constrained layout. Freeze those final
        # positions before subsequent validation and cropped panel saves so a
        # second layout solve cannot collapse dense multi-panel supplements.
        fig.set_layout_engine("none")
        assert_axes_nonoverlap(fig)
        assert_text_fits(fig)
        _number_manifest_check(records, outdir)
        width, height = fig.get_size_inches()
        if width > prof.width_in + 1e-9 or height > prof.max_height_in + 1e-9:
            raise AssertionError(
                f"{profile} canvas exceeds profile dimensions: {width:.3f} x {height:.3f}"
            )
        stem = f"figure_{fid}"
        base = outdir / profile
        paths = []
        for suffix in prof.formats:
            path = base / f"{stem}.{suffix}"
            _save(fig, path, prof)
            paths.append(path)
        for record in records:
            panel_paths = []
            with _standalone_panel(fig, record.axes) as panel_axes:
                bbox = _group_bbox(fig, panel_axes)
                for suffix in prof.formats:
                    path = outdir / "panels" / profile / f"{stem}{record.panel}.{suffix}"
                    _save(fig, path, prof, bbox)
                    paths.append(path)
                    panel_paths.append(str(path))
            record.output_paths[profile] = panel_paths
        if profile == "publication":
            axis_labels = [ax.get_xlabel() for ax in fig.axes] + [
                ax.get_ylabel() for ax in fig.axes
            ]
            _pdf_text_check(base / f"{stem}.pdf", axis_labels)
        _update_manifest(outdir, fid, prof, fig, records, paths, smallest)
        plt.close(fig)
    return paths


def build_contact_sheet(outdir: Path) -> Path:
    """Merge the publication PDFs into a one-figure-per-page contact sheet."""
    from pypdf import PdfReader, PdfWriter

    outdir = Path(outdir)
    writer = PdfWriter()
    for fid in BUILDERS:
        path = outdir / "publication" / f"figure_{fid}.pdf"
        if not path.is_file():
            raise MissingFigureInput(f"Cannot build contact sheet; missing {path}")
        for page in PdfReader(path).pages:
            writer.add_page(page)
    destination = outdir / "contact_sheet.pdf"
    with destination.open("wb") as stream:
        writer.write(stream)
    return destination


def render_all(
    outdir: Path, *, on_render: Callable[[str, str], None] | None = None,
) -> pd.DataFrame:
    """Render all figures, build the contact sheet, and print the audit table."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    _manifest_path(outdir).write_text(
        json.dumps({"schema_version": 1, "seed": SEED, "figures": {}}) + "\n"
    )
    rows = []
    for fid in BUILDERS:
        for profile in ("publication", "slide"):
            if on_render is not None:
                on_render(fid, profile)
            render_figure(fid, profile, outdir)
    verify_manifest_against_sources(outdir)
    build_contact_sheet(outdir)
    manifest = json.loads(_manifest_path(outdir).read_text())
    for key, entry in manifest["figures"].items():
        for profile, data in entry["profiles"].items():
            rows.append(
                {
                    "figure_id": key.replace("figure_", ""),
                    "panel_count": len(entry["panels"]),
                    "profile": profile,
                    "width_in": data["width_in"],
                    "height_in": data["height_in"],
                    "width_mm": data["width_mm"],
                    "height_mm": data["height_mm"],
                    "smallest_font_pt": data["smallest_font_pt"],
                    "failed_checks": "",
                }
            )
    report = (
        pd.DataFrame(rows)
        .sort_values(["figure_id", "profile"], kind="stable")
        .reset_index(drop=True)
    )
    print(report.to_string(index=False))
    return report


__all__ = [
    "render_figure",
    "render_all",
    "build_contact_sheet",
    "assert_text_legible",
    "assert_axes_nonoverlap",
    "verify_manifest_against_sources",
    "MissingFigureInput",
]
