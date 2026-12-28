"""연습문제별 대화형 HTML과 오프라인 목차를 생성한다."""

import argparse
from html import escape
from importlib import import_module
from pathlib import Path

from plotly.offline import get_plotlyjs

HERE = Path(__file__).resolve().parent
CHAPTERS = ["벡터", "곡선의 국소적 이론", "곡선의 대역적 이론",
            "곡면의 국소적 이론", "곡면기하학", "곡면의 대역적 이론"]


def catalog():
    paths = HERE.glob("exercise_[0-9]*.py")
    for path in sorted(paths, key=lambda p: tuple(map(int, p.stem.split("_")[1:]))):
        yield import_module(f"{__package__}.{path.stem}" if __package__ else path.stem)


def review_notes():
    """검수표 한 곳에서 교재 쪽수, 입력 예시와 해설을 관리한다."""
    notes = {}
    for row in (HERE / "REVIEW.md").read_text(encoding="utf-8").splitlines():
        if row.startswith("| ["):
            link, page, _, example, note = row[2:-2].split(" | ")
            number = link.split("]")[0][1:]
            notes[number] = (int(page), example.strip("`"), note)
    return notes


def render(directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")
    cards = {i: [] for i in range(1, len(CHAPTERS)+1)}
    notes = review_notes()
    for module in catalog():
        name = Path(module.__file__).stem
        fig = module.build_figure()
        title = escape(module.TITLE)
        chapter = int(module.TITLE.split(".")[0])
        printed, example, note = notes[module.TITLE.split()[0]]
        source = escape(Path(module.__file__).read_text(encoding="utf-8"))
        question = escape(fig.layout.annotations[0].text)
        body = fig.to_html(full_html=False, include_plotlyjs="directory",
                           config={"displaylogo": False, "responsive": True})
        page = f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>body{{margin:2%;font:16px/1.6 sans-serif;color:#17384a}}
a,summary{{color:#006a71;cursor:pointer}}pre{{padding:18px;background:#f5f8fa;overflow:auto}}
article{{min-width:840px}}section{{overflow-x:auto}}
aside,details{{max-width:1000px;margin:12px auto;padding:14px 20px;background:#f5f8fa;border-radius:9px}}
aside code{{display:inline-block;color:#006a71;background:white;padding:4px 8px}}</style>
<body><a href="index.html#ch{chapter}">← {chapter}장 목록</a>　교재 {printed}쪽 · PDF {printed+6}쪽
<section><article>{body}</article></section>
<aside><strong>코드 활동</strong>　<code>{escape(example)}</code>
<br>먼저 결과를 예상하고, 파일 상단에서 해당 값을 바꾼 뒤 다시 실행해 비교하세요.
<br><code>python exercises/{name}.py</code></aside>
<details><summary>관찰 결과 확인하기</summary><p>{escape(note)}</p></details>
<details><summary>Python 코드 보기 · {name}.py</summary>
<p>저장소의 exercises/{name}.py에서 상수를 수정하고 다시 실행하세요. 공통 모듈이 필요합니다.</p>
<pre><code>{source}</code></pre></details></body></html>"""
        (directory / f"{name}.html").write_text(page, encoding="utf-8")
        cards[chapter].append(f'<a href="{name}.html"><strong>{title}</strong>{question}</a>')
    total = sum(map(len, cards.values()))
    index = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>미분기하학 연습문제</title><style>
body{max-width:1100px;margin:4% auto;padding:0 4%;color:#17384a;background:#f5f8fa;
font:16px/1.6 "Malgun Gothic",sans-serif;word-break:keep-all}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(310px,100%),1fr));gap:16px}
a{padding:22px;background:white;color:#365666;text-decoration:none;border:1px solid #d6e3ea;
border-radius:10px}a:hover,a:focus{border-color:#007781}strong{display:block;color:#006a71;
font-size:18px;margin-bottom:10px}p{margin-bottom:30px}
nav{display:flex;flex-wrap:wrap;gap:8px}nav a{padding:8px 15px}
h2{margin:36px 0 12px;font-size:21px}small{color:#46687c;font-weight:400}</style>
<h1>미분기하학 연습문제</h1>
<p>조건을 바꾸고 공간 그림을 돌려 보세요. 각 그림 아래에서 Python 코드를 확인할 수 있습니다.</p>
<nav>"""
    index += "".join(f'<a href="#ch{i}">{i}장 · {len(group)}문항</a>' for i, group in cards.items())
    index += "</nav>"
    for i, group in cards.items():
        index += f'<h2 id="ch{i}">{i}장　{CHAPTERS[i-1]}　<small>{len(group)}문항</small></h2>'
        index += "<main>" + "\n".join(group) + "</main>"
    index += "</html>"
    (directory / "index.html").write_text(index, encoding="utf-8")
    print(f"{total}문항 · {directory / 'index.html'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "html")
    render(parser.parse_args().output)
