"""Erzeugt pro GeoSeg-Potsdam-Maske ein Overlay mit Flaechenstatistik.

Ausfuehrung (im airs-Projektordner):
    python create_potsdam_overlays.py

Optional: python create_potsdam_overlays.py --help
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Die PNG-Ausgabe von GeoSeg/potsdam_test.py --rgb wird mit OpenCV
# gespeichert. Diese Werte sind deshalb BGR (NICHT RGB).
CLASSES = [
    ("Versiegelte Flaechen", (255, 255, 255)),
    ("Gebaeude",             (255,   0,   0)),
    ("Niedrige Vegetation", (255, 255,   0)),
    ("Baeume",               (  0, 255,   0)),
    ("Autos",                (  0, 204, 255)),
    ("Sonstiges",            (  0,   0, 255)),
]

# Fuer den Text in der Grafik verwenden wir Umlaute.
DISPLAY_NAMES = [
    "Versiegelte Flächen", "Gebäude", "Niedrige Vegetation",
    "Bäume", "Autos", "Sonstiges",
]


def load_font(size: int, bold: bool = False):
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold else
        ["C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for font in candidates:
        if Path(font).exists():
            return ImageFont.truetype(font, size=max(9, size))
    return ImageFont.load_default()


def read_mask(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Liefert eine farbige BGR-Maske und die Klassen-IDs (255 = unbekannt)."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Konnte Maske nicht lesen: {path}")

    if raw.ndim == 2:  # GeoSeg-Test ohne --rgb: Pixelwerte 0..5
        ids = raw.astype(np.uint8)
        colored = np.zeros((*ids.shape, 3), dtype=np.uint8)
        for class_id, (_, bgr) in enumerate(CLASSES):
            colored[ids == class_id] = bgr
        return colored, ids

    if raw.shape[2] == 4:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

    colored = raw[:, :, :3]
    ids = np.full(colored.shape[:2], 255, dtype=np.uint8)
    for class_id, (_, bgr) in enumerate(CLASSES):
        ids[np.all(colored == bgr, axis=2)] = class_id
    return colored, ids


def valid_extent(stem: str, h: int, w: int, original_dir: Path,
                 fallback_original_size: int, stride: int) -> tuple[int, int]:
    """Padding unten/rechts ausschliessen (Potsdam: 6000 -> 6144 px).

    GeoSeg benennt Validierungs-Patches so:
        top_potsdam_2_10_0_35.png
    Die letzte Zahl ist ein zeilenweise gezaehlter Patch-Index; davor
    steht die Augmentierungs-ID (bei Validierung immer 0).
    """
    try:
        tile_name, aug_str, index_str = stem.rsplit("_", 2)
        if not (aug_str.isdigit() and index_str.isdigit() and tile_name.startswith("top_potsdam_")):
            return h, w
        if int(aug_str) != 0:
            return h, w  # Nicht die uebliche Validierungsaufteilung
        patch_index = int(index_str)
    except ValueError:
        return h, w

    original_w = original_h = fallback_original_size
    rgb_original = original_dir / f"{tile_name}_RGB.tif"
    if rgb_original.exists():
        with Image.open(rgb_original) as src:
            original_w, original_h = src.size

    padded_width = math.ceil(original_w / w) * w
    columns = len(range(0, padded_width, stride))
    x = (patch_index % columns) * stride
    y = (patch_index // columns) * stride
    valid_w = max(0, min(w, original_w - x))
    valid_h = max(0, min(h, original_h - y))
    return valid_h, valid_w


def fmt(value: float) -> str:
    return f"{value:.1f}".replace(".", ",")


def add_statistics_box(overlay_bgr: np.ndarray,
                       stats: list[tuple[int, float, float]]) -> np.ndarray:
    """Zeichnet eine halbtransparente Infobox oben rechts auf das Overlay."""
    h, w = overlay_bgr.shape[:2]
    scale = min(1.35, min(w / 1024.0, h / 1024.0))
    margin = max(8, int(20 * scale))
    panel_w = min(w - 2 * margin, int(525 * scale))
    row_h = max(17, int(40 * scale))
    panel_h = int(88 * scale) + row_h * len(CLASSES)
    x0 = w - margin - panel_w
    y0 = margin
    x1, y1 = x0 + panel_w, y0 + panel_h

    # Semi-transparent box, then text/legend on top.
    image = Image.fromarray(cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    panel = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw_panel = ImageDraw.Draw(panel)
    draw_panel.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=max(10, int(15 * scale)),
        fill=(14, 23, 35, 225), outline=(255, 255, 255, 85), width=1,
    )
    image = Image.alpha_composite(image, panel)
    draw = ImageDraw.Draw(image)

    title_font = load_font(int(26 * scale), bold=True)
    row_font = load_font(int(18 * scale))
    draw.text((x0 + 20 * scale, y0 + 15 * scale),
              "Flächenanteile", font=title_font, fill="white")
    line_y = y0 + int(62 * scale)
    draw.line((x0 + 20 * scale, line_y, x1 - 20 * scale, line_y),
              fill=(255, 255, 255, 90), width=1)

    for idx, percent, square_m in stats:
        mid_y = y0 + int(85 * scale) + idx * row_h
        swatch = max(10, int(18 * scale))
        sx = int(x0 + 20 * scale)
        sy = int(mid_y - swatch / 2)
        bgr = CLASSES[idx][1]
        rgb = (bgr[2], bgr[1], bgr[0])
        draw.rectangle((sx, sy, sx + swatch, sy + swatch),
                       fill=rgb, outline=(180, 190, 205, 255), width=1)
        text_y = int(mid_y - 12 * scale)
        draw.text((x0 + 52 * scale, text_y), DISPLAY_NAMES[idx],
                  font=row_font, fill=(245, 247, 252, 255))

        pct_text = f"{fmt(percent)} %"
        area_text = f"{fmt(square_m)} m²"
        pct_right = x1 - 145 * scale
        area_right = x1 - 18 * scale
        pct_w = draw.textbbox((0, 0), pct_text, font=row_font)[2]
        area_w = draw.textbbox((0, 0), area_text, font=row_font)[2]
        draw.text((pct_right - pct_w, text_y), pct_text,
                  font=row_font, fill="white")
        draw.text((area_right - area_w, text_y), area_text,
                  font=row_font, fill="white")

    return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def main():
    parser = argparse.ArgumentParser(description="GeoSeg: Overlays mit Klassenanteilen und Flaechenstatistik")
    parser.add_argument("--masks", type=Path, default=Path("fig_results/potsdam/unetformer_demo"))
    parser.add_argument("--images", type=Path, default=Path("data/potsdam/test/images_1024"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--original-images", type=Path, default=Path("data/potsdam/test_images"))
    parser.add_argument("--pixel-size", type=float, default=0.05,
                        help="Bodenaufloesung in m/Pixel (ISPRS Potsdam: 0.05)")
    parser.add_argument("--original-size", type=int, default=6000,
                        help="Fallback-Bildkantenlaenge in Pixeln (Potsdam: 6000)")
    parser.add_argument("--stride", type=int, default=1024,
                        help="Schrittweite des Potsdam-Patch-Splits (standardmaessig 1024)")
    args = parser.parse_args()
    output_dir = args.output or args.masks / "overlays"
    output_dir.mkdir(parents=True, exist_ok=True)

    mask_paths = sorted(args.masks.glob("*.png"))
    if not mask_paths:
        raise SystemExit(f"Keine PNG-Masken gefunden in: {args.masks.resolve()}")

    count = 0
    with (output_dir / "flaechenstatistik.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["Datei", "Klasse", "Anteil (%)", "Flaeche (m2)"])

        for mask_path in mask_paths:
            original_path = next(
                (p for ext in (".tif", ".tiff", ".png", ".jpg")
                 if (p := args.images / (mask_path.stem + ext)).exists()),
                None,
            )
            if original_path is None:
                print(f"[UEBERSPRUNGEN] Kein Originalbild zu {mask_path.name}")
                continue
            original = cv2.imread(str(original_path), cv2.IMREAD_COLOR)
            if original is None:
                print(f"[UEBERSPRUNGEN] Konnte {original_path} nicht lesen")
                continue

            colored, ids = read_mask(mask_path)
            if colored.shape[:2] != original.shape[:2]:
                print(f"[UEBERSPRUNGEN] Groessen unterscheiden sich: {mask_path.name}")
                continue

            h, w = ids.shape
            valid_h, valid_w = valid_extent(mask_path.stem, h, w,
                                            args.original_images,
                                            args.original_size, args.stride)
            if valid_h == 0 or valid_w == 0:
                print(f"[UEBERSPRUNGEN] Kein gueltiger Bildbereich: {mask_path.name}")
                continue
            valid_ids = ids[:valid_h, :valid_w]
            pixels = valid_h * valid_w
            pixel_area = args.pixel_size ** 2
            stats = []
            for class_id, (name, _) in enumerate(CLASSES):
                n = int(np.count_nonzero(valid_ids == class_id))
                percent = 100.0 * n / pixels
                area = n * pixel_area
                stats.append((class_id, percent, area))
                writer.writerow([mask_path.name, DISPLAY_NAMES[class_id], fmt(percent), fmt(area)])

            unknown = int(np.count_nonzero(valid_ids == 255))
            if unknown:
                print(f"[WARNUNG] {mask_path.name}: {unknown} unbekannte Maskenpixel")

            overlay = cv2.addWeighted(original, 0.65, colored, 0.35, 0)
            # Gepaddete Bildraender grau markieren und NICHT in Statistik rechnen.
            if valid_h < h:
                overlay[valid_h:, :] = (50, 50, 50)
            if valid_w < w:
                overlay[:, valid_w:] = (50, 50, 50)

            annotated = add_statistics_box(overlay, stats)
            output_path = output_dir / f"{mask_path.stem}_overlay.png"
            if not cv2.imwrite(str(output_path), annotated):
                raise OSError(f"Schreiben fehlgeschlagen: {output_path}")
            count += 1
            if count % 25 == 0:
                print(f"{count} Overlays erstellt...")

    print(f"Fertig: {count} Overlays in {output_dir.resolve()}")
    print(f"CSV-Tabelle: {(output_dir / 'flaechenstatistik.csv').resolve()}")


if __name__ == "__main__":
    main()
