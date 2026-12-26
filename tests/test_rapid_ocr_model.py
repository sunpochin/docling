# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy
import pytest
from docling_core.types.doc import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.labels import DocItemLabel
from PIL import Image

from docling.backend.image_backend import ImageDocumentBackend
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import Cluster, InputFormat, LayoutPrediction, Page
from docling.datamodel.document import ConversionResult, InputDocument
from docling.datamodel.pipeline_options import OcrMode, RapidOcrOptions
from docling.models.stages.ocr.rapid_ocr_model import (
    RapidOcrModel,
    _quad_to_bounding_rectangle,
)

pytestmark = pytest.mark.ml_ocr


def _capture_params(
    monkeypatch: pytest.MonkeyPatch,
    options: RapidOcrOptions,
    artifacts_path: Path,
    resolved_device: str = "cpu",
) -> dict[str, object]:
    """Build a RapidOcrModel with real rapidocr resolution but faked inference
    and downloading, returning the params dict handed to RapidOCR.

    artifacts_path is strictly offline, so the checkpoints are prefetched first.
    """
    import rapidocr

    captured: dict[str, object] = {}

    class FakeRapidOCR:
        def __init__(self, *, params):
            captured["params"] = params

    monkeypatch.setattr(rapidocr, "RapidOCR", FakeRapidOCR)
    monkeypatch.setattr(
        "docling.models.stages.ocr.rapid_ocr_model.decide_device",
        lambda device: resolved_device,
    )
    monkeypatch.setattr(
        "docling.models.stages.ocr.rapid_ocr_model.download_url_with_progress",
        lambda url, *, progress: BytesIO(b"dummy content"),
    )
    RapidOcrModel.download_models(
        backend=options.backend,
        lang=options.lang[0],
        local_dir=artifacts_path / RapidOcrModel._model_repo_folder,
    )

    RapidOcrModel(
        enabled=True,
        artifacts_path=artifacts_path,
        options=options,
        accelerator_options=AcceleratorOptions(device="cpu", num_threads=4),
    )
    return captured["params"]


@pytest.mark.parametrize(
    ("backend", "engine_key"),
    [
        ("onnxruntime", "EngineConfig.onnxruntime.intra_op_num_threads"),
        ("openvino", "EngineConfig.openvino.inference_num_threads"),
        ("paddle", "EngineConfig.paddle.cpu_math_library_num_threads"),
    ],
)
def test_rapidocr_num_threads_propagated_per_engine(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend: str,
    engine_key: str,
):
    params = _capture_params(monkeypatch, RapidOcrOptions(backend=backend), tmp_path)
    # num_threads must reach the engine actually in use, not only ONNXRuntime.
    assert params[engine_key] == 4


@pytest.mark.parametrize("backend", ["onnxruntime", "paddle", "torch"])
def test_rapidocr_gpu_device_uses_cuda_ep_cfg_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend: str,
):
    params = _capture_params(
        monkeypatch,
        RapidOcrOptions(backend=backend),
        tmp_path,
        resolved_device="cuda:2",
    )
    # The GPU device id must use the engine's real key; the legacy top-level
    # `gpu_id` key is not read by RapidOCR (see #3049 for the torch fix).
    assert f"EngineConfig.{backend}.cuda_ep_cfg.device_id" in params
    assert params[f"EngineConfig.{backend}.cuda_ep_cfg.device_id"] == 2
    assert params[f"EngineConfig.{backend}.use_cuda"] is True
    assert f"EngineConfig.{backend}.gpu_id" not in params


def test_rapidocr_pins_explicit_model_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    params = _capture_params(
        monkeypatch, RapidOcrOptions(backend="onnxruntime"), tmp_path
    )
    # Paths are always pinned now, so rapidocr never lazy-resolves models.
    assert params["Det.model_path"] is not None
    assert params["Rec.model_path"] is not None
    assert "Det.lang_type" not in params
    assert "Rec.lang_type" not in params


def test_quad_to_bounding_rectangle_horizontal_and_slanted() -> None:
    # Horizontal line: clockwise RapidOCR corners [tl, tr, br, bl] -> [bl, br, tr, tl]
    horiz = _quad_to_bounding_rectangle(
        [[110.0, 90.0], [350.0, 90.0], [350.0, 108.0], [110.0, 108.0]]
    )
    assert horiz.angle_360 == 0
    assert horiz.width == pytest.approx(240.0)
    assert horiz.height == pytest.approx(18.0)
    assert [(c.x, c.y) for c in horiz.to_polygon()] == [
        (110.0, 108.0),
        (350.0, 108.0),
        (350.0, 90.0),
        (110.0, 90.0),
    ]

    # Slanted climbing line from docling#6329
    slanted_up = _quad_to_bounding_rectangle(
        [[157.0, 641.0], [374.0, 563.0], [380.0, 581.0], [163.0, 658.0]]
    )
    assert slanted_up.angle_360 == 20
    assert slanted_up.width == pytest.approx(230.6, abs=0.5)
    assert slanted_up.height == pytest.approx(18.0, abs=0.5)
    bbox = slanted_up.to_bounding_box()
    assert (bbox.l, bbox.t, bbox.r, bbox.b) == (157.0, 563.0, 380.0, 658.0)

    # Slanted descending line
    slanted_down = _quad_to_bounding_rectangle(
        [[100.0, 100.0], [288.0, 168.0], [282.0, 185.0], [94.0, 117.0]]
    )
    assert slanted_down.angle_360 == 340


def test_quad_to_bounding_rectangle_upright_aspect_ratio_and_degenerate() -> None:
    # Upright margin note from docling#6329 (height >= 1.5 * width -> angle 270)
    upright = _quad_to_bounding_rectangle(
        [[32.0, 237.0], [49.0, 237.0], [49.0, 455.0], [32.0, 455.0]]
    )
    assert upright.angle_360 == 270
    assert upright.width == pytest.approx(218.0)
    assert upright.height == pytest.approx(17.0)
    bbox = upright.to_bounding_box()
    assert (bbox.l, bbox.t, bbox.r, bbox.b) == (32.0, 237.0, 49.0, 455.0)

    # Exact 1.5 threshold triggers quarter-turn alignment; 1.49 stays horizontal
    at_threshold = _quad_to_bounding_rectangle(
        [[0.0, 0.0], [20.0, 0.0], [20.0, 30.0], [0.0, 30.0]]
    )
    assert at_threshold.angle_360 == 270
    assert at_threshold.width == pytest.approx(30.0)
    assert at_threshold.height == pytest.approx(20.0)

    below_threshold = _quad_to_bounding_rectangle(
        [[0.0, 0.0], [100.0, 0.0], [100.0, 149.0], [0.0, 149.0]]
    )
    assert below_threshold.angle_360 == 0
    assert below_threshold.width == pytest.approx(100.0)
    assert below_threshold.height == pytest.approx(149.0)

    # Zero-area quad must not raise
    degenerate = _quad_to_bounding_rectangle(
        [[5.0, 5.0], [5.0, 5.0], [5.0, 5.0], [5.0, 5.0]]
    )
    assert degenerate.width == 0.0
    assert degenerate.height == 0.0


def _make_conv_and_page(
    width: int, height: int, cluster_bbox: BoundingBox
) -> tuple[ConversionResult, Page]:
    buf = BytesIO()
    Image.new("RGB", (width, height), "white").save(buf, format="PNG")
    buf.seek(0)
    in_doc = InputDocument(
        path_or_stream=buf,
        format=InputFormat.IMAGE,
        backend=ImageDocumentBackend,
        filename="page.png",
    )
    conv_res = ConversionResult(input=in_doc)
    assert isinstance(in_doc._backend, ImageDocumentBackend)
    page = Page(page_no=0)
    page._backend = in_doc._backend.load_page(0)
    page.size = Size(width=width, height=height)
    page.predictions.layout = LayoutPrediction(
        clusters=[Cluster(id=0, label=DocItemLabel.TEXT, bbox=cluster_bbox)]
    )
    return conv_res, page


def test_rapidocr_call_preserves_quad_angles_with_scale_and_offset() -> None:
    options = RapidOcrOptions(mode=OcrMode.LAYOUT_REGIONS, scale=3.0)
    model = RapidOcrModel(
        enabled=False,
        artifacts_path=None,
        options=options,
        accelerator_options=AcceleratorOptions(),
    )

    # Crops in 3x scaled coordinates (cropbox 100x200 starting at offset (20, 40) -> 300x600 crop)
    slanted_quad = [[30.0, 120.0], [210.0, 54.0], [216.0, 72.0], [36.0, 138.0]]
    upright_quad = [[12.0, 30.0], [30.0, 30.0], [30.0, 180.0], [12.0, 180.0]]

    def fake_reader(image, **kwargs):
        return SimpleNamespace(
            boxes=numpy.array([slanted_quad, upright_quad], dtype=float),
            txts=("slanted line", "upright note"),
            scores=(0.95, 0.92),
        )

    model.enabled = True
    model.reader = cast(Any, fake_reader)

    crop_bbox = BoundingBox(
        l=20.0, t=40.0, r=120.0, b=240.0, coord_origin=CoordOrigin.TOPLEFT
    )
    conv_res, page = _make_conv_and_page(300, 400, crop_bbox)
    (ocr_rect,) = model.get_ocr_rects(page)

    pages = list(model(conv_res, [page]))
    assert len(pages) == 1
    assert page.parsed_page is not None
    cells = page.parsed_page.textline_cells
    assert [c.text for c in cells] == ["slanted line", "upright note"]

    slanted_cell, upright_cell = cells
    assert slanted_cell.rect.angle_360 == 20
    assert slanted_cell.rect.width == pytest.approx(63.9, abs=0.2)
    assert slanted_cell.rect.height == pytest.approx(6.4, abs=0.2)
    slanted_bb = slanted_cell.rect.to_bounding_box()
    assert (slanted_bb.l, slanted_bb.t, slanted_bb.r, slanted_bb.b) == pytest.approx(
        (ocr_rect.l + 10.0, ocr_rect.t + 18.0, ocr_rect.l + 72.0, ocr_rect.t + 46.0)
    )

    assert upright_cell.rect.angle_360 == 270
    assert upright_cell.rect.width == pytest.approx(50.0)
    assert upright_cell.rect.height == pytest.approx(6.0)
    upright_bb = upright_cell.rect.to_bounding_box()
    assert (upright_bb.l, upright_bb.t, upright_bb.r, upright_bb.b) == pytest.approx(
        (ocr_rect.l + 4.0, ocr_rect.t + 10.0, ocr_rect.l + 10.0, ocr_rect.t + 60.0)
    )


def test_rapidocr_call_detect_orientation_rotates_slanted_quad() -> None:
    options = RapidOcrOptions(
        mode=OcrMode.FULL_PAGE,
        scale=1.0,
        detect_orientation=True,
    )
    model = RapidOcrModel(
        enabled=False,
        artifacts_path=None,
        options=options,
        accelerator_options=AcceleratorOptions(),
    )

    # First read (0°) has 3 low-score lines; 90° turned crop (size 200x100) has 3 confident lines,
    # including a ~20° slanted line in the turned frame -> 110° in page frame.
    slanted_in_turned = [[10.0, 40.0], [90.0, 11.0], [96.0, 28.0], [16.0, 57.0]]
    calls = 0

    def fake_reader(image, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            dummy_box = [[1.0, 1.0], [10.0, 1.0], [10.0, 5.0], [1.0, 5.0]]
            return SimpleNamespace(
                boxes=numpy.array([dummy_box, dummy_box, dummy_box], dtype=float),
                txts=("a", "b", "c"),
                scores=(0.2, 0.3, 0.4),
            )
        horiz_box = [[10.0, 70.0], [90.0, 70.0], [90.0, 85.0], [10.0, 85.0]]
        return SimpleNamespace(
            boxes=numpy.array([slanted_in_turned, horiz_box, horiz_box], dtype=float),
            txts=("slanted rotated", "body line one", "body line two"),
            scores=(0.95, 0.96, 0.97),
        )

    model.enabled = True
    model.reader = cast(Any, fake_reader)

    conv_res, page = _make_conv_and_page(
        100,
        200,
        BoundingBox(l=0.0, t=0.0, r=100.0, b=200.0, coord_origin=CoordOrigin.TOPLEFT),
    )
    list(model(conv_res, [page]))

    assert calls == 2
    assert page.parsed_page is not None
    slanted_cell, body_cell, _ = page.parsed_page.textline_cells
    assert slanted_cell.rect.angle_360 == 110
    assert body_cell.rect.angle_360 == 90
