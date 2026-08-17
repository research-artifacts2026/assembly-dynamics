#!/usr/bin/env python3
"""Render the original three-stage PartMetric overview with deterministic labels."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "fig_method_background.png"
OUTPUT_PNG = ROOT / "fig_part_correspondence_method.png"
OUTPUT_PDF = ROOT / "fig_part_correspondence_method.pdf"


def font(size: int, bold: bool = False):
    names = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for name in names:
        if Path(name).exists():
            return ImageFont.truetype(name, size=size)
    return ImageFont.load_default()


def centered(draw, xy, text, face, fill="#263238"):
    box = draw.textbbox((0, 0), text, font=face)
    draw.text(
        (xy[0] - (box[2] - box[0]) / 2, xy[1]),
        text,
        font=face,
        fill=fill,
    )


def main():
    source = Image.open(SOURCE).convert("RGB")
    top, bottom = 155, 125
    canvas = Image.new("RGB", (source.width, source.height + top + bottom), "white")
    canvas.paste(source, (0, top))
    draw = ImageDraw.Draw(canvas)
    title = font(42, bold=True)
    label = font(29, bold=True)
    small = font(25)
    tag = font(20, bold=True)

    centered(draw, (source.width * 0.18, 26), "1  TRAIN WITH LABELS", title, "#D55E00")
    centered(draw, (source.width * 0.18, 82), "videos + masks + within-product part IDs", small)
    centered(draw, (source.width * 0.49, 26), "2  LEARN WHAT TO MATCH", title, "#0072B2")
    centered(draw, (source.width * 0.49, 82), "frozen patches  ->  selector g + projector h", small)
    centered(draw, (source.width * 0.80, 26), "3  TEST ON RGB ONLY", title, "#009E73")
    centered(draw, (source.width * 0.80, 82), "select local patches  ->  one-to-one matching", small)

    stop_text = "MASKS + PART IDs STOP HERE"
    stop_box = draw.textbbox((0, 0), stop_text, font=tag)
    stop_w = stop_box[2] - stop_box[0] + 30
    stop_x = source.width * 0.56
    draw.rounded_rectangle(
        (stop_x - stop_w / 2, 119, stop_x + stop_w / 2, 151),
        radius=12,
        fill="#D55E00",
    )
    centered(draw, (stop_x, 124), stop_text, tag, "white")

    y = source.height + top + 22
    centered(draw, (source.width * 0.28, y), "TRAINING: labels teach where and how to compare parts", label)
    centered(draw, (source.width * 0.77, y), "OUTPUT: D1 video-video   |   T1 video-manual", label)

    legend = [
        ("#0072B2", "example ID 1: tabletop"),
        ("#E58A00", "example ID 2: legs"),
        ("#009E73", "example ID 3: braces"),
        ("#D9DDE0", "gray: background / unselected"),
    ]
    legend_face = font(28, bold=True)
    widths = []
    for _, text in legend:
        box = draw.textbbox((0, 0), text, font=legend_face)
        widths.append(38 + (box[2] - box[0]) + 42)
    x = (source.width - sum(widths)) / 2
    legend_y = y + 56
    for (color, text), width in zip(legend, widths):
        draw.ellipse((x, legend_y, x + 26, legend_y + 26), fill=color, outline="#7A8790", width=1)
        draw.text((x + 38, legend_y - 6), text, font=legend_face, fill="#263238")
        x += width

    canvas.save(OUTPUT_PNG, optimize=True)
    canvas.save(OUTPUT_PDF, "PDF", resolution=300.0)
    print(OUTPUT_PNG)
    print(OUTPUT_PDF)


if __name__ == "__main__":
    main()
