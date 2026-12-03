"""Read French words with accents, printed in common fonts: can the recognizer write é, è, ê, ç, ô, ...?

A synthetic check, not a scene-text benchmark. ``--words`` words that contain at least one character
outside a-z (accents, cedilla, ligatures) are drawn, with a fixed seed, from a French word list (Debian's
``wfrench`` package installs ``/usr/share/dict/french``). Each is printed in black on white at a random
size in a random font, then read by the recognizer. Accuracy is case-sensitive and accent-sensitive
(``word_accuracy``); ``without_accents`` compares the same answers with accents removed, which separates
"read the letters" from "wrote the accents". Each model uses the decoder its weights declare
(``--decoder auto``). No model was trained on these renderings. Example::

    python references/recognition/french_accents.py --weights SVTRLCNet_Small_Weights.PPOCR_V6
"""

import argparse
import json
import random
import unicodedata

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from torchocr import load_charset
from torchocr.decoders import build_decoder
from torchocr.metrics import RecognitionAccuracy
from torchocr.models import (
    CRNN,
    SVTRLCNet,
    SVTRLCNet_Medium_Weights,
    SVTRLCNet_Small_Weights,
    get_weight,
)

FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default="SVTRLCNet_Small_Weights.PPOCR_V6")
    parser.add_argument("--wordlist", default="/usr/share/dict/french")
    parser.add_argument("--words", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--decoder", default="auto", choices=["auto", "greedy", "beam"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def render(word: str, rng: random.Random) -> torch.Tensor:
    """``(3, H, W)`` uint8 RGB image of ``word``: random font and size, a small margin around the text."""
    font = ImageFont.truetype(rng.choice(FONTS), rng.randint(20, 40))
    left, top, right, bottom = font.getbbox(word)
    margin = rng.randint(2, 8)
    image = Image.new("RGB", (right - left + 2 * margin, bottom - top + 2 * margin), "white")
    ImageDraw.Draw(image).text((margin - left, margin - top), word, font=font, fill="black")
    return torch.from_numpy(np.array(image)).permute(2, 0, 1)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    with open(args.wordlist, encoding="utf-8") as f:
        candidates = sorted({w.strip() for w in f if any(not ("a" <= c.lower() <= "z") for c in w.strip())})
    words = rng.sample(candidates, args.words)

    weights = get_weight(args.weights)
    svtr = isinstance(weights, (SVTRLCNet_Small_Weights, SVTRLCNet_Medium_Weights))
    model = (SVTRLCNet if svtr else CRNN)(weights=weights).eval().to(args.device)
    preset = weights.transforms()
    charset = load_charset(weights.meta["charset"], weights.meta["num_classes"])
    decoder = build_decoder(weights, charset, args.decoder)

    exact, plain = RecognitionAccuracy(), RecognitionAccuracy()
    for start in range(0, len(words), 64):
        batch = words[start : start + 64]
        crops = torch.stack([preset(render(word, rng)) for word in batch]).to(args.device)
        texts = decoder(model(crops))
        exact.update(texts, batch)
        plain.update([strip_accents(t) for t in texts], [strip_accents(w) for w in batch])

    writable = set(charset)
    print(json.dumps({
        "weights": args.weights,
        "decoder": args.decoder,
        "words": len(words),
        "word_accuracy": round(exact.compute().word_accuracy, 4),
        "char_error_rate": round(exact.compute().char_error_rate, 4),
        "without_accents": round(plain.compute().word_accuracy, 4),
        "words_the_charset_cannot_write": sum(not set(w) <= writable for w in words),
    }, indent=2))


if __name__ == "__main__":
    main()
