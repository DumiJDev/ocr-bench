# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow", "numpy"]
# ///
"""Synthetic Portuguese page corpus. Deterministic: same seed, same pages."""
import pathlib
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parent.parent
FONTS = "/usr/share/fonts/truetype/dejavu/"
FACES = ["DejaVuSans.ttf", "DejaVuSerif.ttf", "DejaVuSansMono.ttf", "DejaVuSans-Bold.ttf", "DejaVuSerif-Italic.ttf"]
W, H = 1654, 2339  # A4 at 200 dpi
WORDS = (
    "o cliente efectuou um pagamento em Luanda durante a operação de transferência bancária "
    "relatório comissão não será aplicada às contas com saldo médio superior ao limite fixado pela "
    "administração segundo informação prestada na agência central da província de Benguela após "
    "verificação dos documentos originais entregues até ao último dia útil do mês corrente"
).split()


def font(face, size):
    return ImageFont.truetype(FONTS + face, size)


def sentence(r, n):
    words = [r.choice(WORDS) for _ in range(n)]
    if r.random() < 0.5:
        words.insert(r.randrange(n), f"{r.randint(1, 999)}.{r.randint(100, 999)},{r.randint(10, 99)} Kz")
    s = " ".join(words)
    return s[0].upper() + s[1:] + "."


def fit(d, text, f, width):
    while d.textlength(text, font=f) > width:
        text = text.rsplit(" ", 1)[0]
    return text


def lines(d, r, y, n, size, step, fill=0):
    for _ in range(n):
        f = font(r.choice(FACES), size)
        d.text((120, y), fit(d, sentence(r, 24), f, W - 240), font=f, fill=fill)
        y += step
    return y


def draw(kind, r):
    if kind == "small":
        im = Image.new("L", (600, 400), 255)
        d = ImageDraw.Draw(im)
        for i, t in enumerate(["Recibo nº 4821", "Valor: 1.250,50 Kz", "Data: 27/12/2026", "Obrigado pela visita"]):
            d.text((40, 40 + i * 70), t, font=font(FACES[i % 5], 28), fill=0)
        return im
    im = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(im)
    if kind == "sparse":
        lines(d, r, 200, 5, 28, 90)
    elif kind == "dense":
        lines(d, r, 140, 40, 25, 52)
    elif kind == "fineprint":
        lines(d, r, 120, 60, 14, 34)
    elif kind == "dark":
        y = 120
        for i in range(8):
            if i % 2 == 0:
                d.rectangle((80, y - 25, W - 80, y + 145), fill=r.randint(10, 60))
            lines(d, r, y, 2, 28, 70, fill=245 if i % 2 == 0 else 0)
            y += 230
    elif kind == "mixed":
        y = 110
        for _ in range(4):
            d.text((120, y), fit(d, sentence(r, 5), font(FACES[3], 48), W - 240), font=font(FACES[3], 48), fill=0)
            y = lines(d, r, y + 100, 4, r.choice([22, 26, 30]), 58)
            for t in (f'Ficheiro "extracto_{r.randint(1, 99)}" em C:\\dados\\{r.randint(2000, 2026)}',
                      f"IBAN AO06 {r.randint(1000, 9999)} {r.randint(1000, 9999)} {r.randint(1000, 9999)} (50%) & juros"):
                d.text((160, y), t, font=font(FACES[2], 24), fill=0)
                y += 58
            y += 40
    return im


def main():
    out = ROOT / "corpus"
    out.mkdir(exist_ok=True)
    pages = [(k, i) for k in ("sparse", "dense", "fineprint", "dark", "mixed") for i in range(6)] + [("blank", 0), ("small", 0)]
    for n, (kind, i) in enumerate(pages):
        r = random.Random(42_000 + n)
        im = draw(kind, r)
        if i % 2 == 1:  # scanner-like noise on half of the pages
            a = np.asarray(im, np.float32) + np.random.default_rng(42_000 + n).normal(0, 3, (im.height, im.width))
            im = Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8))
        im.save(out / f"{n:03d}-{kind}.png")
    print(len(pages), "pages")


if __name__ == "__main__":
    main()
