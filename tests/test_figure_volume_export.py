"""Verify local encoding and forward-only publication to mounted volumes."""

import hashlib
import importlib
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RENDERER_ROOT = (
    ROOT
    if (ROOT / "clsa_figure_renderer.py").exists()
    else ROOT / "Age_Glaucoma/Algorithm Fairness"
)
sys.path.insert(0, str(RENDERER_ROOT))
renderer = importlib.import_module("clsa_figure_renderer")


class ForwardOnlyWriter:
    def __init__(self, stream):
        self.stream = stream

    def write(self, data):
        return self.stream.write(data)

    def seek(self, *args):
        raise OSError("Mounted volume does not support random writes")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stream.close()


class FigureVolumeExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.style = mpl.rc_context(renderer._style(renderer.PROFILES["publication"]))
        self.style.__enter__()
        self.addCleanup(self.style.__exit__, None, None, None)
        self.fig, self.ax = plt.subplots(figsize=(1.5, 1.1), layout="constrained")
        self.ax.plot([0, 1], [0, 1])
        self.ax.set_xlabel("Age")
        self.addCleanup(plt.close, self.fig)

    def test_export_rejects_clipped_and_overlapping_text(self):
        self.ax.set_axis_off()
        self.fig.set_layout_engine("none")
        self.fig.text(0.98, 0.6, "clipped label")
        self.fig.text(0.5, 0.7, "first label")
        self.fig.text(0.5, 0.7, "second label")
        self.fig.canvas.draw()
        with self.assertRaisesRegex(AssertionError, r"clipped.*overlaps"):
            renderer.assert_text_fits(self.fig)

    def test_colorbar_overlapping_plot_fails_layout_audit(self):
        self.fig.set_layout_engine("none")
        self.fig.add_axes(self.ax.get_position(), label="<colorbar>")
        with self.assertRaisesRegex(AssertionError, "Axes overlap"):
            renderer.assert_axes_nonoverlap(self.fig)

    def test_secondary_scale_may_share_only_its_own_plot_area(self):
        self.fig.set_layout_engine("none")
        slope_axis = self.ax.twinx()
        slope_axis._clsa_overlay_parent = self.ax
        renderer.assert_axes_nonoverlap(self.fig)
        self.fig.add_axes(self.ax.get_position(), label="<colorbar>")
        with self.assertRaisesRegex(AssertionError, "Axes overlap"):
            renderer.assert_axes_nonoverlap(self.fig)

    def test_figure_02_shared_age_label_clears_metric_titles(self):
        observed = np.linspace(42, 88, 60)
        centered = observed - observed.mean()
        variance = centered @ centered
        points = pd.DataFrame({"chronological_age": observed})
        rows = []
        for phase, stage in enumerate((
            "As observed before symmetric calibration",
            "Symmetric participant-cross-fitted calibration",
        )):
            for idx, clock in enumerate(("Retinal", "Horvath", "Hannum")):
                column = f"{clock}_{phase}"
                estimated = 61 + (0.70 - 0.02 * phase) * centered
                estimated = estimated + np.sin(observed) * (3 + idx)
                points[column] = estimated
                residual = estimated - observed
                rows.append({
                    "stage": stage, "clock": clock, "prediction_column": column,
                    "n": len(observed), "mae": np.abs(residual).mean(),
                    "predictive_r2": 1 - residual @ residual / variance,
                    "calibration_slope": centered @ estimated / variance,
                })
        frames = {
            "three_clock_crossfitted_calibrated_predictions_private.parquet": points,
            "three_clock_calibration_metrics.csv": pd.DataFrame(rows),
            "figure_released_acceleration_correlations.csv": pd.DataFrame({
                "measure": ["epigenetic_age_acceleration_difference",
                            "epigenetic_age_acceleration_residual", "epigenetic_ieaa",
                            "epigenetic_eeaa"],
                "label": ["Released age-acceleration difference",
                          "Released age-acceleration residual", "IEAA", "EEAA"],
                "n": len(observed), "pearson_r": 0.01,
                "pearson_ci_low": -0.04, "pearson_ci_high": 0.06, "pearson_fdr_q": 0.96,
            }),
        }
        with patch.object(renderer, "_read", side_effect=lambda _, src, cols: frames[Path(src.file).name]):
            for name, profile in renderer.PROFILES.items():
                with self.subTest(profile=name), mpl.rc_context(renderer._style(profile)):
                    fig, panels = renderer._build_02(profile, self.root)
                    self.addCleanup(plt.close, fig)
                    renderer.assert_text_legible(fig, name)
                    fig.set_layout_engine("none")
                    renderer.assert_axes_nonoverlap(fig)
                    renderer.assert_text_fits(fig)
                    shared, = [
                        (axis, text) for axis in panels[0].axes for text in axis.texts
                        if text.get_text() == "Estimated age (years)"
                    ]
                    label_axis, label = shared
                    self.assertFalse(label_axis.axison)
                    label_box = label.get_window_extent(fig.canvas.get_renderer())
                    title_boxes = [
                        axis.title.get_window_extent(fig.canvas.get_renderer())
                        for axis in panels[0].axes if axis.get_title()
                    ]
                    self.assertEqual(len(title_boxes), 6)
                    self.assertTrue(all(box.x0 > label_box.x1 for box in title_boxes))

    def test_figure_03_phenotype_labels_fit_with_fallback_font(self):
        traits = [
            ("z_retinal_acceleration", "cataracts", "Ever had cataracts", "Ocular history"),
            ("z_retinal_acceleration", "balance", "Best standing-balance time", "Physical measurement or test"),
            ("z_retinal_acceleration", "GS_EXAM_MAX_COM", "Maximum grip strength across trials",
             "Physical measurement or test"),
            ("z_retinal_acceleration", "red_cells", "Red blood cell count", "Laboratory"),
            ("z_epigenetic_mean_acceleration", "INT_FRQWBSTS_MCQ", "Website-access frequency", "Internet use"),
            ("z_epigenetic_mean_acceleration", "meals", "Help with meal preparation", "ADL and function"),
        ]
        frame = pd.DataFrame(traits, columns=["outcome", "variable", "construct", "domain"])
        frame = frame.assign(
            incremental_r2=np.linspace(0.0495, 0.0088, len(frame)),
            status="Eligible", standardized_coefficient=np.nan,
            significant_original_fdr=True, fdr_q_global=0.01, n=1406,
        )
        with (
            patch.object(renderer, "_read", return_value=frame),
            patch.object(renderer, "resolve_font", return_value="DejaVu Sans"),
        ):
            for name, profile in renderer.PROFILES.items():
                with self.subTest(profile=name), mpl.rc_context(renderer._style(profile)):
                    fig, panels = renderer._build_03(profile, self.root)
                    self.addCleanup(plt.close, fig)
                    renderer.assert_text_legible(fig, name)
                    fig.set_layout_engine("none")
                    renderer.assert_axes_nonoverlap(fig)
                    renderer.assert_text_fits(fig)
                    self.assertEqual([panel.axes[0].get_xlabel() for panel in panels], ["ΔR² (%)"] * 2)

    def test_standalone_panel_keeps_color_scale_and_excludes_neighbor(self):
        from pypdf import PdfReader

        figure, (left, right) = plt.subplots(1, 2, layout="constrained")
        self.addCleanup(plt.close, figure)
        left.set_title("Target panel")
        right.set_title("Neighbor panel")
        image = left.imshow([[3, 4], [1, 2]])
        colorbar = renderer._add_colorbar(figure, image, ax=left, label="Density")
        figure.canvas.draw()
        figure.set_layout_engine("none")
        destination = self.root / "panel.pdf"
        with renderer._standalone_panel(figure, [left]) as panel_axes:
            self.assertEqual(panel_axes, [left, colorbar.ax])
            self.assertFalse(right.get_visible())
            bbox = renderer._group_bbox(figure, panel_axes)
            renderer._save(figure, destination, renderer.PROFILES["publication"], bbox)
        self.assertTrue(right.get_visible())
        content = PdfReader(destination).pages[0].extract_text()
        self.assertIn("Target panel", content)
        self.assertIn("Density", content)
        self.assertNotIn("Neighbor panel", content)

    def test_lzw_tiff_600_dpi_on_forward_only_destination(self):
        destination = self.root / "volume/publication/figure_01.tif"
        path_open = Path.open

        def forward_only(path, mode="r", *args, **kwargs):
            stream = path_open(path, mode, *args, **kwargs)
            return (
                ForwardOnlyWriter(stream)
                if path == destination and mode == "wb"
                else stream
            )

        with (
            patch.object(Path, "open", forward_only),
            patch.object(
                renderer, "_encode_local_file", wraps=renderer._encode_local_file
            ) as encoder,
        ):
            renderer._save(self.fig, destination, renderer.PROFILES["publication"])
        encoded_path = encoder.call_args.args[1]
        self.assertNotEqual(encoded_path, destination)
        self.assertEqual(encoded_path.name, destination.name)
        self.assertFalse(encoded_path.exists())
        with Image.open(destination) as image:
            image.load()
            self.assertEqual(image.tag_v2[259], 5)
            self.assertEqual(
                tuple(round(value) for value in image.info["dpi"]), (600, 600)
            )

    def test_encode_failure_preserves_existing_destination(self):
        destination = self.root / "figure_01.tif"
        destination.write_bytes(b"previous-valid-output")
        with patch.object(
            renderer, "_encode_local_file", side_effect=OSError("encoder failed")
        ):
            with self.assertRaisesRegex(OSError, "encoder failed"):
                renderer._save(self.fig, destination, renderer.PROFILES["publication"])
        self.assertEqual(destination.read_bytes(), b"previous-valid-output")

    def test_png_bytes_are_unchanged_and_rerender_is_deterministic(self):
        profile = renderer.PROFILES["slide"]
        direct = self.root / "direct/figure_01.png"
        published = self.root / "volume/figure_01.png"
        self.fig.canvas.draw()
        self.fig.set_layout_engine("none")
        renderer._encode_local_file(self.fig, direct, profile)
        renderer._save(self.fig, published, profile)
        first_hash = hashlib.sha256(published.read_bytes()).hexdigest()
        self.assertEqual(direct.read_bytes(), published.read_bytes())
        renderer._save(self.fig, published, profile)
        self.assertEqual(first_hash, hashlib.sha256(published.read_bytes()).hexdigest())

    def test_vector_pdf_remains_selectable(self):
        from pypdf import PdfReader

        destination = self.root / "volume/figure_01.pdf"
        renderer._save(self.fig, destination, renderer.PROFILES["publication"])
        self.assertIn("Age", PdfReader(destination).pages[0].extract_text())

    def _exercise_last_cell(self, updated_module):
        destination = self.root / "volume/figure_01.tif"
        module = SimpleNamespace(_save=renderer._encode_local_file)
        if updated_module:
            module._encode_local_file = renderer._encode_local_file
        module.render_all = lambda outdir: module._save(
            self.fig, destination, renderer.PROFILES["publication"]
        )
        source = (RENDERER_ROOT / "epigenetics_last_cell_volume_safe.py").read_text()
        namespace = {
            "repo_root": self.root,
            "figure_root": destination.parent,
            "display": lambda result: None,
        }
        with (
            patch.object(importlib, "import_module", return_value=module),
            patch.object(importlib, "reload", return_value=module),
            patch.object(sys, "path", []),
        ):
            exec(compile(source, "last-cell", "exec"), namespace)
        with Image.open(destination) as image:
            image.load()
            self.assertEqual(image.tag_v2[259], 5)

    def test_replacement_last_cell_works_with_original_renderer(self):
        self._exercise_last_cell(updated_module=False)

    def test_replacement_last_cell_works_with_updated_renderer(self):
        self._exercise_last_cell(updated_module=True)


if __name__ == "__main__":
    unittest.main()
