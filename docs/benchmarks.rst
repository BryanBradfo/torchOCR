Benchmarks and limits
=====================

Every number here is reproducible with the scripts in ``references/`` and tied to a specific
hash-checked weights file. Fine-tuned checkpoints are the last training epoch; thresholds, beam
width, language-model weight and ``min_text_score`` were chosen on *training* splits, and each
test set was scored once.

End to end (image → text)
-------------------------

A word counts when its detected region matches a ground-truth word (ICDAR IoU protocol, > 0.5)
*and* is read correctly (case-insensitive, letters and digits, generic vocabulary). Pipeline:
``DBNet_ResNet18_VD_Weights.ICDAR2015`` and each recognizer below, with the ``min_text_score`` that
maximizes end-to-end hmean on the ICDAR-2015 *training* images (0.8 for the CRNN, 0.9 for PP-OCRv6;
``references/end2end/evaluate.py --split train --sweep``), then each test set scored once.

.. list-table::
   :header-rows: 1

   * - Test set
     - v0.3 CRNN
     - v0.4 CRNN (MJSynth)
     - PP-OCRv6 small
     - PP-OCRv6 medium
   * - ICDAR-2015 (incidental street scenes)
     - 0.649
     - 0.665
     - 0.690
     - **0.704**
   * - Total-Text (curved text)
     - 0.585
     - 0.585
     - 0.601
     - **0.609**
   * - FUNSD (scanned forms)
     - 0.715
     - 0.722
     - 0.750
     - **0.758**

The CRNNs are ``CRNN_ResNet34_VD_Weights.ICDAR2015_TOTALTEXT_MLT19`` and
``MJSYNTH_ICDAR2015_TOTALTEXT_MLT19``, fine-tuned by torchocr and decoded with beam search and a character
language model. PP-OCRv6 is ``SVTRLCNet_Small_Weights.PPOCR_V6`` / ``SVTRLCNet_Medium_Weights.PPOCR_V6``,
converted from PaddleOCR without fine-tuning and decoded greedily. PaddleOCR does not publish its training
data, so overlap with these test sets cannot be ruled out.

Per-model detection and recognition results are listed with each weights entry in
:doc:`models`.

Page orientation against other tools
------------------------------------

Each of the 4999 DocLayNet test pages is fed upright and turned 90, 180 and 270 degrees. Every tool
gets a threshold chosen on DocLayNet *validation*: the lowest one at which it turns at most 0.25% of
upright pages. Each tool then runs once on test with that threshold. "Without a threshold" is the
tool's raw answer. Reproduce with ``references/orientation/evaluate.py --engine {torchocr,doctr,tesseract}``.

.. list-table::
   :header-rows: 1

   * - Tool
     - Right angle (no threshold)
     - Upright pages wrongly turned / turned pages set upright, no threshold
     - Same, at the validation threshold
     - CPU, one core, per page
   * - torchocr ``PPLCNet_x1_0_Weights.PPOCR_DOC_ORIENTATION``
     - **98.5%**
     - 1.5% / 98.5%
     - 0.40% / **97.8%**
     - **14 ms**
   * - docTR 1.1 ``mobilenet_v3_small_page_orientation``
     - 90.8%
     - 10.0% / 91.1%
     - 0.68% / 31.2%
     - 32 ms
   * - Tesseract 5.3.4 OSD (``ocrmypdf --rotate-pages``), pages upscaled 2x
     - 90.0%
     - 7.4% / 89.1%
     - 0.18% / 45.3%
     - 890 ms

To stay as cautious with upright pages as torchocr, docTR and Tesseract must be so sure of
themselves that they leave most turned pages as they are. Tesseract needs ~300 dpi text, and DocLayNet pages
are ~100 dpi: on a 12-page validation sample it was right for 10 of 48 images at native size and 41
of 48 upscaled 2x, so it gets 2x. It also gives no answer for 2.6% of pages (too little text), which are kept as they
are. torchocr's published threshold (0.7, a little stricter than the 0.62 picked by this rule) gives
0.24% / 97.5%.

What the models are good at
---------------------------

- **Latin-script scene text** (street signs, shop fronts, product labels) and **scanned
  documents** in English and other Latin-script languages. The PP-OCRv6 recognizers write accented
  letters (0.995 of 2000 printed French accented words, ``references/recognition/french_accents.py``)
  and also read Chinese and Japanese.
- Word-level output: the detector finds words, not lines; the recognizer reads one word per crop.

Known limits
------------

- **Scripts**: PP-OCRv6 covers Chinese, Japanese and Latin scripts only (no Arabic, Cyrillic,
  Devanagari, Korean...). The torchocr CRNN fine-tunes were trained on Latin words only, and their
  charset cannot write ``â ç ê ë î ï ô ö ù û``.
- **Curved text** is read through a quadrilateral crop: end-to-end hmean is 0.609 on Total-Text
  against 0.704 on the mostly straight ICDAR-2015.
- **Long lines**: recognizer crops are squeezed to at most 320 pixels wide (as in PaddleOCR's training),
  so a line much longer than six times its height is read squeezed.
- **Documents**: the detector was trained on street scenes only. It still reaches 0.826
  detection hmean on FUNSD forms, but no checkpoint has seen a document during training.
- **Handwriting, vertical text, other domains** have not been benchmarked. ``min_text_score``
  drops low-confidence reads, so such inputs tend to give fewer words rather than wrong ones;
  measure on your own data before relying on it.
