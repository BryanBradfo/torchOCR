"""Evaluate a full OCRPipeline (image -> text) on ICDAR-2015, Total-Text or FUNSD.

Each test image goes through ``OCRPipeline.from_pretrained`` exactly as a
user would call it. A word counts when its region matches a ground-truth
word (ICDAR IoU protocol) *and* is read correctly (case-insensitive,
letters and digits only, generic vocabulary). Detection-only hmean of the
same run is reported alongside. ``--sweep`` scores several ``min_text_score``
values from one pass (the threshold only drops regions, by their score);
choose one on the *train* split, then run test once with it. Example::

    python references/end2end/evaluate.py --root ~/data/icdar2015 \\
        --detector DBNet_MobileNetV3_Large_05_Weights.ICDAR2015 \\
        --recognizer CRNN_ResNet34_VD_Weights.PPOCR_SERVER_V2
"""

import argparse
import json
import time

import torch

from torchocr import OCRPipeline
from torchocr.datasets import FUNSD, ICDAR2015, TotalText
from torchocr.metrics import DetectionHmean, EndToEndHmean


DATASETS = {"icdar2015": ICDAR2015, "totaltext": TotalText, "funsd": FUNSD}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="Dataset root directory.")
    parser.add_argument("--dataset", default="icdar2015", choices=sorted(DATASETS))
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--detector", default="DBNet_MobileNetV3_Large_05_Weights.ICDAR2015")
    parser.add_argument("--recognizer", default="CRNN_ResNet34_VD_Weights.PPOCR_SERVER_V2")
    parser.add_argument("--decoder", default="auto", choices=["auto", "greedy", "beam"])
    parser.add_argument("--min-text-score", type=float, help="Drop regions read with lower confidence.")
    parser.add_argument("--sweep", type=float, nargs="+", help="Also score these min_text_score values.")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N images (smoke test).")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = OCRPipeline.from_pretrained(args.detector, args.recognizer, device=args.device, decoder=args.decoder)
    pipeline.min_text_score = args.min_text_score
    dataset = DATASETS[args.dataset](args.root, split=args.split)
    num_images = min(len(dataset), args.limit or len(dataset))

    end2end, detection = EndToEndHmean(), DetectionHmean()
    swept = {threshold: EndToEndHmean() for threshold in args.sweep or []}
    start = time.perf_counter()
    for index in range(num_images):
        image, target = dataset[index]
        doc = pipeline(image)
        polygons = doc.polygons.cpu() if doc.polygons is not None else torch.zeros(0, 4, 2)
        end2end.update(polygons, target.polygons, target.ignore, doc.text, target.texts)
        detection.update(polygons, target.polygons, target.ignore)
        for threshold, metric in swept.items():
            keep = (doc.scores.cpu() >= threshold) if doc.scores is not None else torch.zeros(0, dtype=torch.bool)
            metric.update(polygons[keep], target.polygons, target.ignore,
                          [t for t, k in zip(doc.text, keep.tolist()) if k], target.texts)
    elapsed = time.perf_counter() - start

    e2e, det = end2end.compute(), detection.compute()
    print(json.dumps({
        "detector": args.detector,
        "recognizer": args.recognizer,
        "dataset": args.dataset,
        "split": args.split,
        "decoder": args.decoder,
        "min_text_score": args.min_text_score,
        "images": num_images,
        "end2end": {"precision": round(e2e.precision, 4), "recall": round(e2e.recall, 4),
                    "hmean": round(e2e.hmean, 4), "correct": e2e.num_matched},
        "detection_hmean": round(det.hmean, 4),
        "sweep": {str(t): round(m.compute().hmean, 4) for t, m in swept.items()},
        "seconds_per_image": round(elapsed / num_images, 4),
    }, indent=2))


if __name__ == "__main__":
    main()
