"""Audit and package the complete CLSA retinal-aging manuscript workflow.

This module contains filesystem-only helpers used by the Databricks master
runner. It never fits models and never reads restricted private participant
tables. The analysis notebooks remain responsible for statistical estimation;
the canonical figure renderer remains responsible for figure construction.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import traceback
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from typing import Iterable, Sequence
import zipfile

import pandas as pd


CANONICAL_FIGURE_IDS = (
    "01",
    "02",
    "03",
    "04",
    "05",
    "S1",
    "S2",
    "S3",
    "S4",
    "S5",
    "S6",
    "S7",
    "S8",
    "S9",
    "S10",
    "S11",
    "S12",
    "S13",
    "S14",
)
# Archive IDs are stable. This is the page order and numbering for the manuscript.
MAIN_FIGURE_IDS = ("02", "S3", "03", "05")
SUPPLEMENT_FIGURE_IDS = (
    "01", "S1", "S4", "S12", "S5", "S6", "S10", "S2", "S7", "S11", "04", "S14", "S13",
)
MANUSCRIPT_FIGURE_LABELS = {
    **{fid: f"Figure {i}" for i, fid in enumerate(MAIN_FIGURE_IDS, 1)},
    **{fid: f"Figure S{i}" for i, fid in enumerate(SUPPLEMENT_FIGURE_IDS, 1)},
}
CANONICAL_PROFILES = ("publication", "slide")
BMI_CATEGORY_COLUMN = "baseline_bmi_category"
BMI_REFERENCE = "Healthy weight"
BMI_CATEGORY_TERM = f"C({BMI_CATEGORY_COLUMN}, Treatment(reference={BMI_REFERENCE!r}))"
BMI_SPECIFICATION = "categorical_baseline_bmi_v2_four_levels"
BMI_TERMS = {
    "bmi", "body_mass_index", "baseline_bmi",
    BMI_CATEGORY_COLUMN, f"C({BMI_CATEGORY_COLUMN})", BMI_CATEGORY_TERM,
}


@dataclass(frozen=True)
class StatisticRequirement:
    file: str
    producing_cell: int


@dataclass
class StageRecord:
    stage: str
    status: str
    started_utc: str
    finished_utc: str
    elapsed_seconds: float
    detail: str = ""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PipelineAudit:
    """Checkpoint notebook 09 progress and exceptions in a unique governed directory."""

    def __init__(self, root: Path):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.directory = Path(root) / "audit" / stamp
        print(f"Notebook 09 audit: {self.directory}", flush=True)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.stage_path = self.directory / "pipeline_stage_log.csv"
        self.failure_path = self.directory / "pipeline_failure_diagnostic.md"
        self.status = "running"
        self.records: list[StageRecord] = []
        self.events: list[dict[str, object]] = []
        self.failures: list[dict[str, str]] = []
        self.checkpoint()

    def checkpoint(self) -> None:
        """Use sequential writes and report volume errors without masking the analysis."""
        fields = ["stage", "status", "started_utc", "finished_utc", "elapsed_seconds", "detail"]
        try:
            pd.DataFrame([asdict(r) for r in self.records], columns=fields).to_csv(
                self.stage_path, index=False,
            )
            (self.directory / "run_audit.json").write_text(
                json.dumps({
                    "run_id": self.directory.name,
                    "updated_utc": utc_now(),
                    "status": self.status,
                    "stages": [asdict(r) for r in self.records],
                    "events": self.events,
                }, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            if self.failures:
                first = self.failures[0]
                lines = [
                    "# Notebook 09 failure diagnostic", "",
                    f"Run: {self.directory.name}",
                    f"Run status: {self.status}",
                    f"First failed stage: {first['stage']}", "",
                    "See run_audit.json for input checks and attempted notebook paths.", "",
                ]
                for failure in self.failures:
                    lines.extend([
                        f"## {failure['stage']}", "",
                        f"{failure['time_utc']} · {failure['type']}", "",
                    ])
                    latest = next(
                        (event for event in reversed(self.events)
                         if event["stage"] == failure["stage"]),
                        None,
                    )
                    if latest:
                        step = {key: value for key, value in latest.items() if key != "message"}
                        lines.extend(["Last recorded step", "", "```json",
                                      json.dumps(step, indent=2), "```", ""])
                    lines.extend(["```text", failure["traceback"].rstrip(), "```", ""])
                self.failure_path.write_text("\n".join(lines), encoding="utf-8")
        except OSError as error:
            print(f"Could not save audit files in {self.directory}: {error}", flush=True)

    def event(self, stage: str, action: str, **facts: object) -> None:
        self.events.append({"time_utc": utc_now(), "stage": stage, "action": action, **facts})
        self.checkpoint()

    @contextmanager
    def stage(self, name: str, *, detail: str = "", continue_on_error: bool = False):
        record = StageRecord(name, "running", utc_now(), "", 0.0, detail)
        self.records.append(record)
        start = time.perf_counter()
        print(f"START {name}" + (f" · {detail}" if detail else ""), flush=True)
        self.checkpoint()
        try:
            yield record
        except BaseException as error:
            record.status = "failed"
            message = str(error)
            first_line = message.partition("\n")[0][:800]
            record.detail = f"{type(error).__name__}: {first_line}"
            self.failures.append({
                "stage": name,
                "time_utc": utc_now(),
                "type": type(error).__name__,
                "traceback": traceback.format_exc(),
            })
            fatal = not continue_on_error or not isinstance(error, Exception)
            if fatal:
                self.status = "failed"
            print(f"FAILED {name} · {record.detail}\nDetails: {self.failure_path}", flush=True)
            if fatal:
                raise
        else:
            record.status = "completed"
            print(f"COMPLETE {name}", flush=True)
        finally:
            record.finished_utc = utc_now()
            record.elapsed_seconds = time.perf_counter() - start
            self.checkpoint()

    def skip(self, name: str, detail: str) -> None:
        now = utc_now()
        self.records.append(StageRecord(name, "skipped", now, now, 0.0, detail))
        self.checkpoint()

    def finish(self) -> None:
        self.status = "failed" if self.failures else "completed"
        self.checkpoint()


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def require_current_three_clock_calibration(
    output_root: Path, primary_input: Path, retinal_oof_path: Path,
) -> dict[str, object]:
    """Validate the completed Figure 2 run against its current governed inputs."""
    manifest_path = output_root / "02_statistics" / "three_clock_calibration_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing calibration manifest: {manifest_path}. Enable run_symmetric_calibration in notebook 09."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("input_sha256"):
        raise ValueError(
            f"Calibration manifest predates input checksums: {manifest_path}. "
            "Run the updated notebook 09 with run_symmetric_calibration=true."
        )
    expected_input = (
        primary_input if primary_input.is_file()
        else primary_input.with_name("patient_three_clock_phenotypes_private.parquet")
    )
    if not expected_input.is_file():
        raise FileNotFoundError(f"Missing current three-clock source: {expected_input}")
    if manifest.get("input_path") != str(expected_input):
        raise ValueError(
            f"Calibration used {manifest.get('input_path')!r}; the current source is "
            f"{expected_input}. Enable run_symmetric_calibration in notebook 09."
        )
    if manifest["input_sha256"] != sha256_file(expected_input):
        raise ValueError(
            f"The three-clock source changed after calibration: {expected_input}. "
            "Enable run_symmetric_calibration in notebook 09."
        )
    if manifest.get("retinal_input_is_raw_oof") is not True:
        raise ValueError(
            "Calibration used a previously calibrated retinal-age input "
            f"({manifest.get('retinal_raw_merge_status', 'raw OOF provenance unavailable')}). "
            f"Figure 2 requires raw baseline predictions in {expected_input} or {retinal_oof_path}."
        )
    if (
        manifest.get("calibration_cross_fitted") is not True
        or manifest.get("shared_folds_across_clocks") is not True
        or manifest.get("folds") != 5
    ):
        raise ValueError("Figure 2 requires five common held-out calibration folds for all three clocks.")
    if str(manifest.get("retinal_raw_merge_status", "")).startswith("merged_from:"):
        if (
            manifest.get("retinal_oof_path") != str(retinal_oof_path)
            or not retinal_oof_path.is_file()
            or manifest.get("retinal_oof_sha256") != sha256_file(retinal_oof_path)
        ):
            raise ValueError(
                f"The raw retinal OOF source is missing or changed: {retinal_oof_path}. "
                "Enable run_symmetric_calibration in notebook 09."
            )
    return manifest


def discover_renderer_statistics(renderer_path: Path) -> list[StatisticRequirement]:
    """Extract every persisted Source(file, cell) used by the renderer."""

    renderer_path = Path(renderer_path)
    source = renderer_path.read_text(encoding="utf-8")
    matches = re.findall(
        r"Source\(\s*[\"']([^\"']+)[\"']\s*,\s*(\d+)\s*\)", source
    )
    requirements = sorted(
        {
            StatisticRequirement(file=file, producing_cell=int(cell))
            for file, cell in matches
        },
        key=lambda item: (item.file, item.producing_cell),
    )
    if not requirements:
        raise ValueError(f"No figure Source declarations found in {renderer_path}")
    return requirements


def audit_required_statistics(
    statistics_root: Path,
    requirements: Sequence[StatisticRequirement],
) -> pd.DataFrame:
    """Return a complete pre-render audit of canonical figure inputs."""

    statistics_root = Path(statistics_root)
    rows = []
    for requirement in requirements:
        path = statistics_root / requirement.file
        exists = path.is_file()
        rows.append(
            {
                "file": requirement.file,
                "producing_cell": requirement.producing_cell,
                "path": str(path),
                "exists": exists,
                "bytes": int(path.stat().st_size) if exists else 0,
                "sha256": sha256_file(path) if exists else "",
            }
        )
    return pd.DataFrame(rows)


def require_complete_statistics(audit: pd.DataFrame) -> None:
    missing = audit.loc[~audit["exists"].astype(bool)]
    if missing.empty:
        return
    details = "; ".join(
        f"{row.file} (main analysis cell {row.producing_cell})"
        for row in missing.itertuples(index=False)
    )
    raise FileNotFoundError(
        "Canonical manuscript statistics are incomplete. Missing: " + details
    )


def flatten_figure_manifest(manifest_path: Path) -> pd.DataFrame:
    """Convert the renderer provenance manifest to a figure/panel catalog."""

    manifest_path = Path(manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    for figure_key, figure in payload.get("figures", {}).items():
        figure_id = figure_key.replace("figure_", "")
        for panel, panel_data in figure.get("panels", {}).items():
            sources = panel_data.get("sources", [])
            for profile, paths in panel_data.get("output_paths", {}).items():
                rows.append(
                    {
                        "figure_id": figure_id,
                        "panel": panel,
                        "profile": profile,
                        "output_paths": "|".join(paths),
                        "n": panel_data.get("n"),
                        "source_files": "|".join(
                            source.get("file", "") for source in sources
                        ),
                        "source_cells": "|".join(
                            str(source.get("cell", "")) for source in sources
                        ),
                    }
                )
    return pd.DataFrame(rows)


def validate_figure_manifest(
    manifest_path: Path,
    *,
    expected_figure_ids: Sequence[str] = CANONICAL_FIGURE_IDS,
    expected_profiles: Sequence[str] = CANONICAL_PROFILES,
) -> pd.DataFrame:
    """Require every canonical figure and export profile to be present on disk."""

    manifest_path = Path(manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    figures = payload.get("figures", {})
    rows = []
    for figure_id in expected_figure_ids:
        key = f"figure_{figure_id}"
        figure = figures.get(key, {})
        for profile in expected_profiles:
            profile_data = figure.get("profiles", {}).get(profile, {})
            paths = [Path(value) for value in profile_data.get("paths", [])]
            exists = bool(paths) and all(path.is_file() for path in paths)
            rows.append(
                {
                    "figure_id": figure_id,
                    "profile": profile,
                    "manifest_entry": bool(profile_data),
                    "output_count": len(paths),
                    "all_outputs_exist": exists,
                    "paths": "|".join(str(path) for path in paths),
                }
            )
    result = pd.DataFrame(rows)
    failed = result.loc[
        ~result["manifest_entry"].astype(bool)
        | ~result["all_outputs_exist"].astype(bool)
    ]
    if not failed.empty:
        labels = ", ".join(
            f"{row.figure_id}/{row.profile}" for row in failed.itertuples(index=False)
        )
        raise FileNotFoundError(f"Incomplete canonical figure exports: {labels}")
    return result


def catalog_files(
    roots: Sequence[tuple[str, Path]],
    *,
    suffixes: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Catalog output files with size and hash without opening their contents."""

    allowed = {value.lower() for value in suffixes} if suffixes else None
    rows = []
    for category, root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for path in sorted(value for value in root.rglob("*") if value.is_file()):
            if allowed is not None and path.suffix.lower() not in allowed:
                continue
            rows.append(
                {
                    "category": category,
                    "root": str(root),
                    "relative_path": str(path.relative_to(root)),
                    "path": str(path),
                    "suffix": path.suffix.lower(),
                    "bytes": int(path.stat().st_size),
                    "sha256": sha256_file(path),
                }
            )
    return pd.DataFrame(rows)


def export_bmi_sensitivity_summary(
    run_root: Path, statistics_root: Path, figure5_root: Path,
) -> pd.DataFrame:
    """Publish the aggregate Table S4 and Figure S13 source from a completed BMI run."""
    run_root = Path(run_root)
    bmi_manifest = json.loads((run_root / "bmi_sensitivity_manifest.json").read_text())
    if bmi_manifest.get("bmi_specification") != BMI_SPECIFICATION:
        raise ValueError("Saved BMI models use an older specification. Set run_bmi_sensitivity=true.")
    if bmi_manifest["bmi_source_sha256"] != sha256_file(Path(bmi_manifest["bmi_source"])):
        raise ValueError("Baseline BMI source changed. Set run_bmi_sensitivity=true.")

    figure5 = json.loads((figure5_root / "analysis_manifest.json").read_text())
    if BMI_TERMS.intersection(figure5["covariate_terms"]):
        raise ValueError("The primary Figure 5 must omit BMI. Set run_figure5_analysis=true.")
    expected_sources = {Path(row["path"]).name: row["sha256"] for row in figure5["sources"]}
    specifications = ("full_without_bmi", "matched_without_bmi", "matched_with_bmi")
    summaries = []
    flows = {}
    counts = {}
    for specification in specifications:
        model_root = run_root / specification
        manifest = json.loads((model_root / "analysis_manifest.json").read_text())
        source_hashes = {Path(row["path"]).name: row["sha256"] for row in manifest["sources"]}
        bmi_terms = BMI_TERMS.intersection(manifest["covariate_terms"])
        expected_bmi_terms = {BMI_CATEGORY_TERM} if specification == "matched_with_bmi" else set()
        if source_hashes != expected_sources or bmi_terms != expected_bmi_terms:
            raise ValueError(f"BMI inputs or covariates differ for {specification}. Rerun BMI sensitivity.")
        stats = model_root / "03_statistics"
        flow = pd.read_csv(stats / "cohort_flow.csv")
        flows[specification] = flow
        separate = pd.read_csv(stats / "separate_clock_associations.csv")
        counts[specification] = (
            separate.loc[separate.stage.isin(["burden", "burden_complete"]),
                         ["stage", "metric", "n", "status"]]
            .sort_values(["stage", "metric"]).reset_index(drop=True)
        )
        burden_n = (separate.loc[separate.stage.isin(["burden", "burden_complete"])]
                    .groupby("stage")["n"].agg(["first", "nunique"]))
        if set(burden_n.index) != {"burden", "burden_complete"} or not burden_n["nunique"].eq(1).all():
            raise ValueError(f"BMI disease burden requires one common sample per stage in {specification}")
        summary = pd.read_csv(stats / "high_level_summary.csv")
        summary["specification"] = specification
        summary["n"] = summary["stage"].map(burden_n["first"]).astype("Int64")
        summary["source_run"] = run_root.name
        summary["bmi_specification"] = BMI_SPECIFICATION
        summaries.append(summary)

    pd.testing.assert_frame_equal(flows["matched_without_bmi"], flows["matched_with_bmi"])
    pd.testing.assert_frame_equal(counts["matched_without_bmi"], counts["matched_with_bmi"])
    result = pd.concat(summaries, ignore_index=True)
    destination = statistics_root / "table_S4_bmi_sensitivity.csv"
    with tempfile.TemporaryDirectory(prefix="clsa_bmi_summary_") as directory:
        local = Path(directory) / destination.name
        result.to_csv(local, index=False)
        shutil.copyfile(local, destination)
    return result


def read_matched_bmi_burden(run_root: Path) -> pd.DataFrame:
    """Read paired count ratios, intervals, and q values for all clock measures."""
    comparison = Path(run_root) / "compare_separate_clock_associations.csv"
    specs = ("matched_without_bmi", "matched_with_bmi")
    estimates = ("n", "status", "effect_ratio", "ci_low", "ci_high", "p_value", "q_global")
    fields = ["stage", "metric", *(f"{name}_{spec}" for spec in specs for name in estimates)]
    frame = pd.read_csv(comparison, usecols=fields)
    burden = frame.loc[frame.stage.isin(["burden", "burden_complete"]), fields]
    if set(burden.stage) != {"burden", "burden_complete"}:
        raise ValueError(f"Both disease-burden specifications are required in {comparison}")
    if not burden.n_matched_without_bmi.eq(burden.n_matched_with_bmi).all():
        raise ValueError(f"Matched BMI disease-burden sample sizes differ in {comparison}")
    return burden.sort_values(["stage", "metric"], kind="stable").reset_index(drop=True)


def canonical_slide_previews(
    figure_root: Path, figure_ids: Sequence[str] = CANONICAL_FIGURE_IDS,
) -> list[Path]:
    figure_root = Path(figure_root)
    paths = [
        figure_root / "slide" / f"figure_{figure_id}.png"
        for figure_id in figure_ids
    ]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing slide previews: " + ", ".join(str(path) for path in missing)
        )
    return paths


def build_governed_bundle(
    destination: Path,
    *,
    figure_root: Path,
    statistics_roots: Sequence[tuple[str, Path]],
    extra_files: Sequence[Path] = (),
    figure_files: Sequence[tuple[Path, str]] | None = None,
) -> pd.DataFrame:
    """Bundle figures and non-private statistics inside the governed volume.

    Directories or filenames containing ``private`` are excluded. The bundle is
    an internal governed artifact; it is not automatically copied to Git or a
    public location.
    """

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    allowed_statistics = {".csv", ".json", ".md", ".txt", ".parquet"}
    entries: list[tuple[Path, str, str]] = []

    figure_root = Path(figure_root)
    if figure_files is None:
        figure_files = [
            (path, str(path.relative_to(figure_root)))
            for path in sorted(figure_root.rglob("*"))
            if path.is_file()
        ]
    for path, relative_path in figure_files:
        if any("private" in part.lower() for part in path.parts):
            continue
        entries.append((path, f"figures/{relative_path}", "figure"))

    for label, root in statistics_roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for path in sorted(value for value in root.rglob("*") if value.is_file()):
            if path.suffix.lower() not in allowed_statistics:
                continue
            if any("private" in part.lower() for part in path.parts):
                continue
            entries.append(
                (path, f"statistics/{label}/{path.relative_to(root)}", "statistics")
            )

    for path in extra_files:
        path = Path(path)
        if path.is_file() and "private" not in path.name.lower():
            entries.append((path, f"run/{path.name}", "run"))

    seen = set()
    unique_entries = []
    for entry in entries:
        if entry[1] in seen:
            continue
        seen.add(entry[1])
        unique_entries.append(entry)

    rows = []
    driver_temp_root = Path("/local_disk0/tmp")
    local_temp_parent = driver_temp_root if driver_temp_root.is_dir() else None
    with tempfile.TemporaryDirectory(
        prefix="clsa_manuscript_bundle_",
        dir=local_temp_parent,
    ) as temporary_directory:
        local_bundle = Path(temporary_directory) / destination.name
        with zipfile.ZipFile(
            local_bundle,
            "w",
            compression=zipfile.ZIP_DEFLATED,
            allowZip64=True,
        ) as archive:
            for path, archive_path, category in unique_entries:
                archive.write(path, archive_path)
                rows.append(
                    {
                        "category": category,
                        "archive_path": archive_path,
                        "source_path": str(path),
                        "bytes": int(path.stat().st_size),
                        "sha256": sha256_file(path),
                    }
                )

        with zipfile.ZipFile(local_bundle, "r") as archive:
            corrupt_member = archive.testzip()
            if corrupt_member is not None:
                raise OSError(f"Local bundle validation failed at {corrupt_member}")

        staged_destination = destination.with_name(destination.name + ".partial")
        try:
            shutil.copyfile(local_bundle, staged_destination)
            if staged_destination.stat().st_size != local_bundle.stat().st_size:
                raise OSError(
                    "Bundle copy size mismatch: "
                    f"local={local_bundle.stat().st_size}, "
                    f"volume={staged_destination.stat().st_size}"
                )
            try:
                os.replace(staged_destination, destination)
            except OSError:
                # Some Unity Catalog FUSE configurations permit sequential
                # copies but not atomic replacement. The archive is already
                # closed and validated locally, so this fallback avoids the
                # seek-on-volume behavior that causes Errno 5 in ZipFile.
                shutil.copyfile(local_bundle, destination)
        finally:
            if staged_destination.exists():
                staged_destination.unlink()

        if destination.stat().st_size != local_bundle.stat().st_size:
            raise OSError(
                "Final bundle size mismatch: "
                f"local={local_bundle.stat().st_size}, "
                f"volume={destination.stat().st_size}"
            )
        if sha256_file(destination) != sha256_file(local_bundle):
            raise OSError("Final bundle checksum does not match the local archive")
    return pd.DataFrame(rows)


def write_run_manifest(
    path: Path,
    *,
    configuration: dict[str, object],
    stages: Sequence[StageRecord],
    required_statistics_count: int,
    figure_count: int,
    bundle_path: Path | None,
) -> None:
    payload = {
        "schema_version": 1,
        "created_utc": utc_now(),
        "configuration": configuration,
        "stages": [asdict(record) for record in stages],
        "required_statistics_count": int(required_statistics_count),
        "canonical_figure_count": int(figure_count),
        "bundle_path": str(bundle_path) if bundle_path else None,
        "governance": (
            "Outputs remain in the approved CLSA governed volume. Private participant "
            "tables are excluded from the bundle and must not be committed to Git."
        ),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
