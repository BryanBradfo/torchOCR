# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.0] - 2026-12-04

PaddleOCR's PP-OCRv6 recognizers, converted to PyTorch, become the default. One model reads 50 languages
with their accents, and with the same detector the pipeline gets better on every test set:

| End to end (hmean) | ICDAR-2015 | Total-Text | FUNSD |
| --- | --- | --- | --- |
| v0.5 (fine-tuned CRNN, beam search + character LM) | 0.665 | 0.585 | 0.722 |
| PP-OCRv6 small (5.3 M parameters) | 0.690 | 0.601 | 0.750 |
| PP-OCRv6 medium (19.2 M parameters) | **0.704** | **0.609** | **0.758** |

`min_text_score=0.9` for PP-OCRv6 was chosen on ICDAR-2015 training images, as 0.8 was for the CRNN.

### Added

- `SVTRLCNet`, PaddleOCR's PP-OCRv6 text-line recognizer (PP-LCNetV4 CNN, light SVTR encoder, CTC), with
  `SVTRLCNet_Small_Weights.PPOCR_V6` and `SVTRLCNet_Medium_Weights.PPOCR_V6` (Apache-2.0) and the builders
  `svtr_lcnet_v4_small` / `svtr_lcnet_v4_medium`. Word accuracy on ground-truth words: 0.832 / 0.862 on
  ICDAR-2015 and 0.860 / 0.878 on Total-Text, against 0.799 and 0.819 for the best CRNN. Outputs match
  PaddleOCR2Pytorch's port to within 2e-6. `scripts/convert_paddle_svtr.py` converts the PaddleOCR
  checkpoints and drops their training-only attention head.
- `PPLCNetV4` backbone (`torchocr.models.backbones`) and the `ppocrv6` charset (18708 characters: Chinese,
  Japanese, and the letters and accents of 46 Latin-script languages).
- `references/recognition/french_accents.py`: 2000 French accented words printed in five fonts. PP-OCRv6
  reads 0.995 of them exactly; the CRNNs at most 0.732, since their charset cannot write `â ç ê ë î ï ô ö ù û`.
- `references/end2end/evaluate.py --sweep`: score several `min_text_score` values in one pass.

### Changed

- `OCRPipeline.from_pretrained()` now uses `SVTRLCNet_Medium_Weights.PPOCR_V6` as its default recognizer
  (was `CRNN_ResNet34_VD_Weights.PPOCR_SERVER_V2`). With the default PP-OCRv3 detector, the default
  pipeline is Apache-2.0 throughout.
- `OCRPipeline` accepts recognizer crops of any height (it required 32); each model checks its own input.

### Removed

- The `convert` extra (`paddlepaddle`). All the `scripts/convert_paddle_*.py` converters now read
  `.pdparams` files without Paddle, through one shared reader that only accepts numpy arrays. All five
  published conversions were re-run with it and give the weights the models load.

## [0.5.0] - 2026-12-02

Page orientation, compared with docTR and Tesseract, and image decoding that no longer depends on
`torchvision.io`. On the 4999 DocLayNet test pages fed in all four orientations, at the same 0.25% budget
of upright pages wrongly turned (chosen on validation):

| Tool | Right angle (no threshold) | Turned pages set upright | CPU, one core |
| --- | --- | --- | --- |
| torchocr `PPLCNet_x1_0_Weights.PPOCR_DOC_ORIENTATION` | **98.5%** | **97.8%** | **14 ms** |
| docTR 1.1 | 90.8% | 31.2% | 32 ms |
| Tesseract 5.3.4 OSD (2x upscale) | 90.0% | 45.3% | 890 ms |

OCR benchmarks are unchanged (ICDAR-2015 0.665, Total-Text 0.585, FUNSD 0.722 end to end).

### Added
- Page orientation: `torchocr.PageOrientation` predicts whether a page is turned 0, 90, 180 or 270
  degrees and sets it upright; `OCRPipeline(orientation=...)` and
  `OCRPipeline.from_pretrained(correct_orientation=True)` run it before detection, and
  `DocumentTensor.rotation` records the angle. `torchocr.rotate_page` undoes a turn.
- `torchocr.models.PPLCNet` (PP-LCNet x1.0) with `PPLCNet_x1_0_Weights.PPOCR_DOC_ORIENTATION`, PaddleOCR's
  page-orientation classifier converted by `scripts/convert_paddle_pplcnet.py`. The converter reads
  `.pdparams` without Paddle, through an unpickler that only accepts numpy arrays. DocLayNet test
  (4999 pages × 4 orientations): accuracy 0.985; at `min_confidence=0.7`, chosen on DocLayNet
  validation, 0.24% of upright pages are turned and 97.5% of turned pages are set upright.
- `torchocr.transforms.ClassificationPreset` (resize the shorter side, center-crop, normalize) and
  `references/orientation/evaluate.py`.
- `references/orientation/evaluate.py --engine doctr|tesseract` compares page orientation with docTR and
  Tesseract OSD under the same protocol (thresholds chosen on DocLayNet validation); results in the
  benchmarks page.

### Changed
- Images are decoded with Pillow instead of `torchvision.io`, whose decoders torchvision 0.29
  deprecated. Decoded pixels are the same (end-to-end Total-Text unchanged at 0.585). `load_image`
  now also reads TIFF scans and encoded bytes, takes `mode` as a string (`"RGB"`, `"GRAY"`,
  `"UNCHANGED"`, ...; `ImageReadMode` still works), and **applies the EXIF orientation** of phone
  photos by default (`apply_exif_orientation=False` restores the previous behaviour). Datasets keep
  the stored pixels, which their annotations refer to.
- README: results on public test sets up front, when to use torchOCR rather than PaddleOCR or
  EasyOCR, real status badges, and the license of each family of pretrained weights.

### Fixed
- `import torchocr` no longer triggers PyMuPDF 2.x's `fitz` deprecation warning: PDFs are loaded
  through `import pymupdf` (requires `pymupdf>=1.24.3`).

## [0.4.1] - 2026-11-05

First release on PyPI (`pip install torchocr`). No library change since 0.4.0.

### Removed
- Random-initialization demos and smoke scripts from before the weights API (`scripts/infer.py`,
  `scripts/test_inference.py`, `scripts/test_full_ocr.py`, `scripts/test_converted_dbnet.py`,
  `examples/demo_inference.py`, `examples/demo_pdf.py`); `OCRPipeline.from_pretrained`, the test
  suite and the documentation gallery replace them. The PaddleOCR converters stay in `scripts/`.

### Changed
- Documentation deployed to https://bryanbradfo.github.io/torchOCR/ by `.github/workflows/docs.yml` on every
  merge into `main`; project URLs added to the package metadata.
- README and CONTRIBUTING: the building-blocks example uses pretrained weights end to end; the
  architecture table, test and documentation commands and branch naming are up to date.
- License declared as BSD-3-Clause (torchvision's license) in the README and the package metadata;
  `LICENSE` copyright holder is Bryan Chen.
- Tags `v*` publish the sdist and wheel to PyPI from GitHub Actions (`.github/workflows/release.yml`,
  trusted publishing, no stored token).

## [0.4.0] - 2026-10-26

Synthetic data, polygon-aware augmentation and a documentation site. Every number is reproducible with
`references/` and published with its checkpoint at https://huggingface.co/BryanBradfo/torchocr-weights.

| Test set (end-to-end hmean, image → text) | v0.2.0 | v0.3.0 | v0.4.0 |
| --- | --- | --- | --- |
| ICDAR-2015 (street scenes) | 0.578 | 0.649 | **0.665** |
| Total-Text (curved text) | — | 0.585 | **0.585** |
| FUNSD (scanned forms) | — | 0.715 | **0.722** |

v0.4.0 pairs `DBNet_ResNet18_VD_Weights.ICDAR2015` with the new
`CRNN_ResNet34_VD_Weights.MJSYNTH_ICDAR2015_TOTALTEXT_MLT19`, its beam-search decoder and
`min_text_score=0.8`. The 0.65 ICDAR-2015 target missed by v0.3.0 is reached; nothing was tuned on a
test set.

### Added
- `CRNN_ResNet34_VD_Weights.MJSYNTH_ICDAR2015_TOTALTEXT_MLT19`: the v0.3 scene recognizer trained 6
  more epochs with MJSynth synthetic words mixed in. Word accuracy (beam + LM) 0.799 on ICDAR-2015
  (was 0.791) and 0.819 on Total-Text (was 0.802). End to end with `DBNet_ResNet18_VD_Weights.ICDAR2015`
  and `min_text_score=0.8`: ICDAR-2015 **0.665** (was 0.649, target 0.65 reached), Total-Text 0.585
  (unchanged), FUNSD 0.722 (was 0.715).
- `references/recognition/parquet_to_lmdb.py` (Hugging Face Parquet corpora to LMDB, skipping
  undecodable images: 14 in MJSynth), per-epoch sampling of large corpora (`--lmdb PATH:N`), and
  `references/recognition/build_lm.py`.
- `torchocr.ops.reading_order`: sorts text regions into lines (top to bottom) and words (left to
  right), following slightly slanted lines.
- `torchocr.transforms.v2`: text polygons through `torchvision.transforms.v2` as `tv_tensors.KeyPoints`.
  `TextDetectionTarget` is now a pytree node, so `texts` and `ignore` stay aligned through any v2
  transform; `wrap_sample` wraps dataset samples, `RandomTextCrop` crops without cutting text
  (PaddleOCR's `EastRandomCropData`), `SanitizeTextPolygons` drops off-canvas regions and marks
  clipped ones don't-care.
- Sphinx documentation site (`docs/`, `pip install -e .[docs]`): getting started, API reference,
  a models page whose weights tables are generated from `weights.meta` at build time, benchmarks
  with known limits, and a sphinx-gallery of runnable examples (`gallery/`). CI builds it with
  warnings as errors.

### Changed
- Requires `torchvision>=0.23` (`tv_tensors.KeyPoints`).

### Fixed
- `DBPostProcessor` and therefore `OCRPipeline` return regions in reading order; they came out in
  contour order (roughly bottom to top), so `" ".join(document.text)` scrambled sentences.
- `load_image` returns 3-channel RGB by default (`mode=` to override); grayscale scans and RGBA
  screenshots used to be rejected by `OCRPipeline`.

## [0.3.0] - 2026-10-19

More data, a language model, and a document benchmark. Every number is reproducible with `references/`
and published with its checkpoint at https://huggingface.co/BryanBradfo/torchocr-weights.

| Test set (end-to-end hmean, image → text) | v0.2.0 | v0.3.0 |
| --- | --- | --- |
| ICDAR-2015 (street scenes) | 0.578 | **0.649** |
| Total-Text (curved text) | — | **0.585** |
| FUNSD (scanned forms) | — | **0.715** |

v0.3.0 pairs `DBNet_ResNet18_VD_Weights.ICDAR2015` with the new
`CRNN_ResNet34_VD_Weights.ICDAR2015_TOTALTEXT_MLT19`, its beam-search decoder and `min_text_score=0.8`.
The roadmap target of 0.65 on ICDAR-2015 is missed by 0.001; no setting was tuned on a test set to close it.

### Added

**Data**
- `torchocr.datasets.TotalText`: curved word polygons (3–19 vertices, padded by repeating the last
  vertex), tolerant of the release's malformed annotation lines; images read without EXIF rotation,
  which is what the annotations follow.
- `torchocr.datasets.FUNSD`: word boxes of 199 noisy scanned forms, the first *document* benchmark.
- `torchocr.datasets.LMDBWords`: word crops in the deep-text-recognition-benchmark LMDB layout (MJSynth,
  SynthText, IIIT5K, SVT, MLT crops…), with a label filter that never decodes images. Optional
  dependency: `pip install torchocr[lmdb]`.
- `load_target(index)` on the detection datasets: annotations without decoding the image.

**Decoding**
- `CTCBeamDecoder`: CTC prefix beam search with shallow fusion of an optional language model
  (~2 ms per word in pure Python).
- `CharNGramLM`: case-insensitive interpolated Witten-Bell character n-gram model with an end-of-word
  event; JSON save / load.
- `weights.meta["decoder"]` declares the decoder a recognizer was benchmarked with;
  `build_decoder(weights, charset, kind)` builds it and `hub.download_asset` fetches its language model
  (hash-checked).

**Weights**
- `CRNN_ResNet34_VD_Weights.ICDAR2015_TOTALTEXT_MLT19`: fine-tuned on 66k Latin scene words
  (ICDAR-2015, Total-Text, MLT-2019). Word accuracy 0.791 on ICDAR-2015 and 0.802 on Total-Text with
  its beam search and 6-gram character LM (0.750 / 0.775 greedy).

**Pipeline**
- `DocumentTensor.scores`: per-word recognition confidence.
- `OCRPipeline(min_text_score=...)` / `from_pretrained(..., decoder=, min_text_score=)`: drop regions
  read with low confidence (0.8 maximizes ICDAR-2015 *training*-split end-to-end hmean; +2.8 points on
  test).

**Training**
- `references/recognition/train.py` mixes full-image word sources (`--ic15`, `--totaltext`) with LMDB
  corpora (`--lmdb`), and gains `--amp` (bf16; an epoch went from 21 to 5 minutes) and `--resume`.
- `references/detection/train.py --totaltext`; `evaluate.py --dataset`;
  `references/end2end/evaluate.py --dataset {icdar2015,totaltext,funsd} --decoder --min-text-score`.

### Fixed
- `OCRPipeline` crops and recognizes words in bounded chunks (`recognizer_batch_size=64`): a dense form
  sent every word to the GPU at once and ran out of memory.

### Notes
- Training the ResNet18-VD detector on ICDAR-2015 + Total-Text for the same number of steps raised
  Total-Text hmean (0.696 → 0.758) but lowered ICDAR-2015 (0.809 → 0.784) and FUNSD (0.826 → 0.802);
  it was not published.
- No usable full-image ICDAR-2013 or MLT detection mirror was found; MLT-2019 contributes word crops.

## [0.2.0] - 2026-10-18

The first release with pretrained weights, benchmarks and an image-to-text pipeline. Every number
below is reproducible with `references/` and published with its checkpoint at
https://huggingface.co/BryanBradfo/torchocr-weights.

| ICDAR-2015 test | Converted PaddleOCR | Fine-tuned by torchocr |
| --- | --- | --- |
| Detection hmean (`DBNet` ResNet18-VD) | 0.414 | **0.809** |
| Recognition word accuracy (`CRNN` ResNet34-VD) | 0.665 | **0.738** |
| End-to-end hmean (`OCRPipeline`, image → text) | 0.219 | **0.578** |

Fine-tuned checkpoints are the last epoch; their post-processing threshold was calibrated on the
training split. Nothing was selected on the test set.

### Added

**Models and weights**
- torchvision-style weights API: `WeightsEnum` / `Weights` with `.url`, `.transforms()` and `.meta`
  (`task`, `backbone`, `num_params`, `source`, `license`, `postprocess`, `charset`, `_metrics`,
  `_docs`); per-architecture builders and `get_model`, `list_models`, `get_model_weights`,
  `get_weight`. Checkpoint names embed a SHA-256 prefix checked on download.
- Seven checkpoints: `DBNet_ResNet18_VD_Weights.{PPOCR_SERVER_V2, ICDAR2015}`,
  `DBNet_MobileNetV3_Large_05_Weights.{PPOCR_V3_CH, PPOCR_V3_EN, ICDAR2015}`,
  `CRNN_ResNet34_VD_Weights.{PPOCR_SERVER_V2, ICDAR2015}`.
- PaddleOCR-compatible architectures: `ResNetVd` and `MobileNetV3` backbones, DBFPN and RSEFPN
  necks, `DBNet(backbone="resnet18_vd" | "mobilenet_v3_large_05")`,
  `CRNN(backbone="resnet34_vd")`.
- Build-time converters `scripts/convert_paddle_{dbnet,dbnet_v3,crnn}.py` (opt-in `convert`
  extra). The PP-OCRv3 converter takes the exported `Student` network, byte-identical to PaddleOCR's
  `student.pdparams`; PaddleOCR2Pytorch's `Student2` choice costs about 10 hmean points.
- `torchocr.load_charset` / `load_ppocr_keys_v1` with the vendored PaddleOCR charset.

**Pipeline**
- `OCRPipeline.from_pretrained(detector_weights, recognizer_weights, device)`: per-stage presets,
  `DBPostProcessor(**meta["postprocess"])`, charset decoder; rotated regions in
  `DocumentTensor.polygons`, mapped back to input pixels.
- `DBPostProcessor`: PaddleOCR's contour flow (threshold → contours → rotated rectangle → score →
  `pyclipper` unclip) and `quadrilaterals()` for rotated quads in reading order.

**Ops and transforms**
- `torchocr.ops.crop_quads`: batched, differentiable perspective rectification of text quads, the
  OCR counterpart of `roi_align` (+8.6 word-accuracy points over axis-aligned crops). Also
  `order_quad_vertices`, `polygon_area`, `quad_to_box`.
- `torchocr.transforms`: `DetectionPreset`, `RecognitionPreset` (with `normalize()`),
  `MakeDBTargets` / `DBTargets`.

**Evaluation and data**
- `torchocr.metrics`: `DetectionHmean` (identical to PaddleOCR's evaluator to 4 decimals),
  `RecognitionAccuracy` (word accuracy, CER), `EndToEndHmean`.
- `torchocr.datasets.ICDAR2015` with the typed `TextDetectionTarget`.
- `references/`: `detection/{evaluate,calibrate,train,presets}.py`,
  `recognition/{evaluate,train}.py`, `end2end/evaluate.py`. Training resumes from atomic
  checkpoints with `--resume`.

**Graph capture**
- Every model FX-traces, `torch.export`s (DBNet with dynamic height/width in multiples of 32,
  CRNN with a dynamic batch) and `torch.compile`s (`fullgraph=True` for DBNet), checked by
  `tests/test_compile_export.py`. Compiled ResNet18-VD at 736x1280 on GPU: 25.0 → 20.3 ms.

**Project**
- CI on Python 3.10–3.13, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CREDITS.md`; 282 tests.

### Changed
- **Breaking:** `DBNet(weights=...)` / `CRNN(weights=...)` take a weights enum member, a member
  name, or a fully-qualified `"Cls.NAME"` string, from which the backbone is inferred. Requesting
  weights for a backbone without checkpoints (`resnet18`, `vgg`) raises `ValueError`;
  `CRNN.num_classes` is optional with weights and validated against them.
- **Breaking:** `OCRPipeline` crops with `crop_quads` (aspect-preserving, padded) instead of
  stretched axis-aligned `roi_align` crops; `crop_size` is `(height, max_width)`.
- Download failures emit a `UserWarning` and fall back to random init only on connectivity errors;
  hash mismatches and incompatible checkpoints raise.
- Shape checks moved to module-level `torch.fx.wrap` functions (still `ValueError`);
  `DBNetOutput` is registered with `torch.export.register_dataclass`.
- New runtime dependencies: `opencv-python-headless`, `pyclipper`, `shapely>=2.0`, `scipy`.

### Fixed
- Subnormal floats are zeroed on every weights load, conversion and training checkpoint:
  PaddleOCR's CRNN stores 6.3 M of them, which made CPU inference ~14x slower (54 s → 3.9 s per
  page) with bit-identical outputs.
- Paddle converters no longer hide load errors behind the removed `paddle.fluid` fallback.
- `scripts/infer.py` no longer requests weights that do not exist.

### Removed
- Synthetic `examples/sample_doc.jpg` / `demo_output.jpg`, replaced by real PaddleOCR demo images.
- `CLAUDE.md` from the public tree, superseded by `CONTRIBUTING.md`.

## [0.1.0] - 2026-04-25
### Added
- DBNet text detection architecture with ResNet-18 backbone.
- CRNN text recognition architecture with BiLSTM.
- `OCRPipeline` for end-to-end inference using `torchvision.ops.roi_align`.
- `DBLoss` and `CRNNLoss` modules for model training.
- PDF ingestion via PyMuPDF (`load_pdf`).
- Weight Hub for downloading pre-trained weights (with fallback to random init).
- Production inference CLI (`scripts/infer.py`) and demos.

[Unreleased]: https://github.com/BryanBradfo/torchOCR/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/BryanBradfo/torchOCR/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/BryanBradfo/torchOCR/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/BryanBradfo/torchOCR/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/BryanBradfo/torchOCR/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/BryanBradfo/torchOCR/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/BryanBradfo/torchOCR/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/BryanBradfo/torchOCR/releases/tag/v0.1.0
