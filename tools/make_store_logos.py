"""Store logos of PySegment, drawn from the program icon (same shapes as rsw/resources/rsw.png).

    pip install cairosvg;  python tools/make_store_logos.py      # writes docs/store/logos/*.png
"""
from pathlib import Path

import cairosvg

OUT = Path(__file__).resolve().parents[1] / "docs" / "store" / "logos"
NAVY = "#182943"
MARK = """<ellipse cx="256.5" cy="260.5" rx="153.5" ry="133.5" fill="none" stroke="#708eae" stroke-width="14"/>
<circle cx="291.5" cy="245.5" r="60" fill="#182943"/><circle cx="291.5" cy="245.5" r="68" fill="none" stroke="#f03c3c" stroke-width="16"/>
<circle cx="291.5" cy="245.5" r="56" fill="#ffaa28"/>
<g fill="#5ac8ff"><rect x="120" y="410" width="23" height="31"/><rect x="156" y="360" width="23" height="81"/>
<rect x="192" y="390" width="23" height="51"/><rect x="228" y="330" width="23" height="111"/></g>"""


def svg(width: int, height: int, body: str) -> bytes:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
            f"{body}</svg>").encode()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    icon = f'<rect x="16" y="16" width="481" height="481" rx="92" fill="{NAVY}"/>{MARK}'
    cairosvg.svg2png(svg(300, 300, f'<g transform="translate(-6 -6) scale(0.608)">{icon}</g>'),
                     write_to=str(OUT / "app_tile_icon_300x300.png"))
    # 1:1 box art: the mark (centre 256.5, 280.5) on a full navy square, no transparent corners
    box = f'<rect width="2160" height="2160" fill="{NAVY}"/><g transform="translate(1080 1080) scale(4.6) translate(-256.5 -280.5)">{MARK}</g>'
    cairosvg.svg2png(svg(2160, 2160, box), write_to=str(OUT / "box_art_2160x2160.png"))
    font = 'font-family="Inter, Liberation Sans, Arial, sans-serif" text-anchor="middle"'
    poster = (f'<rect width="1440" height="2160" fill="{NAVY}"/>'
              f'<g transform="translate(720 820) scale(3.3) translate(-256.5 -280.5)">{MARK}</g>'
              f'<text x="720" y="1610" {font} font-size="190" font-weight="700" fill="#ffffff">PySegment</text>'
              f'<text x="720" y="1740" {font} font-size="64" fill="#b8c9dc">PET/CT and SPECT/CT workstation</text>'
              f'<text x="720" y="1830" {font} font-size="64" fill="#b8c9dc">for research</text>')
    cairosvg.svg2png(svg(1440, 2160, poster), write_to=str(OUT / "poster_art_1440x2160.png"))


if __name__ == "__main__":
    main()
