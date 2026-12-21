"""개별 그림 파일들을 실행하고 PNG 목차를 만든다."""
import argparse
import html
import json
import os
import subprocess
import sys
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", action="append")
    parser.add_argument("--output", type=Path, default=DIRECTORY.parent / "output/pyvista")
    parser.add_argument("--png", action="store_true", help="PNG 저장 (기본 동작)")
    args = parser.parse_args()
    records = json.loads((DIRECTORY / "figure_catalog.json").read_text())
    if args.figure:
        available = {r["id"] for r in records}
        missing = set(args.figure) - available - {n.split("_")[0] for n in available}
        if missing:
            parser.error(f"목록에 없는 그림 {sorted(missing)}")
        records = [r for r in records if r["id"] in args.figure
                   or r["id"].split("_")[0] in args.figure]
    args.output.mkdir(parents=True, exist_ok=True)
    for r in records:
        script = DIRECTORY / r["file"]
        image = args.output / script.with_suffix(".png").name
        env = dict(os.environ, PYVISTA_SCREENSHOT=str(image.resolve()))
        subprocess.run([sys.executable, str(script)], check=True, env=env)
    write_index(records, args.output)


def write_index(records, directory):
    cards = []
    for r in records:
        filename = Path(r["file"]).with_suffix(".png").name
        caption = html.escape(r["description"])
        cards.append(f'<figure><figcaption>{caption}</figcaption><a href="{filename}">'
                     f'<img src="{filename}" alt="{caption}" loading="lazy"></a></figure>')
    (directory / "index.html").write_text(
        '<!doctype html><html lang="ko"><meta charset="utf-8"><title>4–6장 그림</title>'
        '<style>body{max-width:1100px;margin:auto;font:18px system-ui}figure{margin:3rem 0}'
        'img{width:100%;height:auto}</style><h1>4–6장 PyVista 그림</h1>'+''.join(cards)+'</html>',
        encoding="utf-8")


if __name__ == "__main__":
    main()
