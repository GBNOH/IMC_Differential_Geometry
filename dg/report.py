"""실습용 오프라인 HTML. 브라우저의 MathML과 Plotly를 사용한다."""
import argparse
from contextlib import redirect_stdout
from html import escape
from io import StringIO
from pathlib import Path
import sys
import tempfile
import webbrowser

import plotly.graph_objects as go
import sympy as sp


def _math(expr):
    return '<math display="block">' + sp.mathml(expr, printer="presentation") + '</math>'


def _number(x):
    if x.is_real and x.is_finite:
        return f"{float(x):.7g}"
    return str(x.evalf(7))


def explain(scene, rows, substitutions=None):
    """(단계 이름, SymPy 식) 목록을 그림에 첨부한다. 재호출하면 이어서 붙인다."""
    steps = getattr(scene.fig, "_dg_steps", [])
    values = {k: sp.Rational(str(x)) if isinstance(x, float) else sp.sympify(x)
              for k, x in (substitutions or {}).items()}
    where = ", ".join(f"{k} = {val}" for k, val in values.items())
    for label, expression, *operation in rows:
        if expression is None:
            steps.append((label, "", ""))
            continue
        expr = sp.sympify(expression)
        value = expr.subs(values)
        result = ""
        if not value.free_symbols and not expr.has(sp.Integral, sp.Derivative) and not isinstance(expr, sp.Equality):
            prefix = where + "   →   " if expr.free_symbols else ""
            if isinstance(value, sp.MatrixBase):
                if value.cols == 1:
                    result = "(" + ", ".join(map(_number, value)) + ")"
                else:
                    result = "  ".join("[" + ", ".join(map(_number, row)) + "]"
                                       for row in value.tolist())
            else:
                result = _number(value)
            result = prefix + result
        math = _math(expr)
        if operation:
            source, variable = operation
            equations = [_math(sp.Eq(sp.Derivative(x, variable, evaluate=False), dx,
                                     evaluate=False)) for x, dx in zip(source, expr)]
            math += ("<details><summary>성분별 미분 과정</summary>"
                     + "".join(equations) + "</details>")
        steps.append((label, math, result))
    scene.fig._dg_steps = steps


def page(fig, output="", task=""):
    title = escape(fig.layout.title.text or "미분기하학")
    steps = getattr(fig, "_dg_steps", [])
    cards = "".join(
        f'<section><b>{i:02}　{escape(label)}</b><div class="formula">{math}</div>'
        f'<code>{escape(result)}</code></section>'
        for i, (label, math, result) in enumerate(steps, 1))
    graph = go.Figure(fig)
    graph.update_layout(width=None, height=None, autosize=True, title_text="",
                        margin=dict(l=8, r=8, t=20, b=8))
    plot = graph.to_html(full_html=False, include_plotlyjs=True, include_mathjax=False,
                         default_height="54vh", config={"responsive": True, "displaylogo": False})
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>
*{{box-sizing:border-box}} body{{margin:0;background:#f1f6f6;color:#162f3b;
font:15px/1.55 'Malgun Gothic',sans-serif}} header{{background:#123847;color:white;
padding:18px 4vw}} h1{{margin:0;font-size:23px}} header small{{color:#91e5d6}}
main{{display:grid;grid-template-columns:minmax(0, 44fr) minmax(0,56fr);gap:20px;
max-width:1650px;margin:auto;padding:18px 3vw}} aside{{position:sticky;top:10px;
align-self:start;min-width:0;max-height:calc(100vh - 20px);overflow:auto}} article{{min-width:0}} section,aside{{background:white;
border:1px solid #d8e4e6;border-radius:12px;padding:16px;margin-bottom:10px}}
.formula{{overflow-x:auto;font-size:19px}} math{{margin:14px auto;width:max-content}}
summary{{cursor:pointer;color:#096c67;font-size:14px;margin:4px 0 10px}}
code,pre{{display:block;color:#006a64;white-space:pre-wrap;overflow-wrap:anywhere}}
pre{{padding:12px;background:#edf7f5}} p{{margin:8px 0}}h2{{font-size:17px;margin:0 0 10px}}
@media(max-width:800px){{main{{display:flex;flex-direction:column}}aside{{order:-1;
position:static;width:100%;max-height:none}}}}
</style><header><small>미분기하학　/　코드 실습</small><h1>{title}</h1></header>
<main><article><h2>입력식과 계산 과정</h2>{cards}</article>
<aside><h2>그래프와 계산 결과</h2>{plot}
<p>드래그로 회전하고 휠로 확대하세요. 대입한 값은 근삿값입니다.</p>
{'<pre>'+escape(output.strip())+'</pre>' if output.strip() else ''}
{'<b>직접 해 보기</b><p>'+escape(task)+'</p>' if task else ''}</aside></main></html>"""


def display(fig, output="", task="", path=None):
    if path is None:
        with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as f:
            target = Path(f.name)
    else:
        target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page(fig, output, task), encoding="utf-8")
    if path is None:
        print(target)
        if not webbrowser.open(target.as_uri()):
            print("브라우저를 열 수 없습니다. 위 HTML 파일을 직접 열어 주세요.")
        elif (sys.platform == "win32" and "debugpy" in sys.modules
              and sys.stdin is not None and sys.stdin.isatty()):
            # Windows 디버거가 실행 종료 시 브라우저까지 닫는 경우를 피한다.
            try:
                input("실습을 마치면 이 터미널에서 Enter를 눌러 종료하세요. ")
            except EOFError:
                pass


def run(builder, figure_id):
    parser = argparse.ArgumentParser(description=builder.__doc__)
    parser.add_argument("--html", type=Path)
    parser.add_argument("--png", type=Path, help="그래프만 저장 (Kaleido 필요)")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    stream = StringIO()
    with redirect_stdout(stream):
        fig = builder()
    output = stream.getvalue()
    print(output, end="")
    go.Figure(fig.to_plotly_json(), skip_invalid=False)
    if args.html or not (args.png or args.no_show):
        display(fig, output, builder.__doc__, args.html)
    if args.png:
        args.png.parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(str(args.png), scale=2)
    print(f"실습 {figure_id} · 수식 단계 {len(getattr(fig, '_dg_steps', []))}개")
