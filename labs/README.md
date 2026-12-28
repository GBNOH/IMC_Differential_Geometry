# 미분기하학 코드 실습

저장소 루트에서 실행합니다. Python 환경에 NumPy, SciPy, Plotly, SymPy가 필요합니다.

```powershell
python -m pip install -r labs/requirements.txt
python labs/ch4_1.py
python labs/practice4.py
```

절별 파일의 `build()`에서 식과 관찰점을 찾으세요. 브라우저에서 **성분별 미분 과정**을 펼쳐 각 좌표의 변화를 확인하세요. 수식은 MathML, 그림은 Plotly로 표시되며 저장한 HTML은 오프라인에서도 열립니다. 장별 독립 과제는 기본 도형과 계산 단계를 제공합니다. 각 TODO 아래에 코드를 직접 작성하고 다시 실행하세요.

## 첫 작도 · 곡면

저장소 루트에 새 Python 파일을 만들면 아래 코드만으로 실행할 수 있습니다.

```python
import dg
from dg import u, v

X = (u, v, (u**2 - v**2)/2)
s = dg.symbolic_surface(X, (-2, 2), (-2, 2))
p = (.5, .5)
s.steps(p)
T = s.tangent_vector(p, (1, 1))
N = s.normal_vector(p)
s.tangent_plane(p)
print("접벡터와 단위법선의 내적", T @ N)
s.show()
```

여기서 p는 공간점이 아니라 매개변수 쌍입니다. 화살표는 X(p)에서 시작합니다. 방향 (a,b)가 만드는 접벡터는 aXᵤ+bXᵥ입니다. 위 예제의 T는 (1,1,0)입니다. 식의 빼기를 더하기로 바꾸면 세 번째 성분은 어떻게 될까요?

## 곡선 실습

```python
import sympy as sp
import dg
from dg import t

X = (sp.cos(t), sp.sin(t), t)
c = dg.symbolic_curve(X, (-4, 4))
c.steps(0)
c.frenet_frame(0)
c.osculating_circle(0)
c.show()
```

세 번째 성분을 `-t`로 바꾸면 열률의 부호가 바뀝니다. `c.jet`은 1~3계 도함수, `s.xu`, `s.xv`는 편도함수, `s.forms`는 두 기본형식, `s.K`, `s.H`는 곡률의 SymPy 식입니다. `s.steps(p, order=1)`은 단위법선까지만 안내합니다. 절별 파일에서는 `s.show()` 대신 마지막의 `dg.run`이 그림과 출력값, 과제를 한 화면에 모읍니다.

- 식에는 `from dg import t, u, v`로 가져온 기호와 `sp.sin`, `sp.cos`, `sp.sqrt`, `sp.Rational(1, 2)` 등을 사용하세요. 구간과 관찰점에는 수치를 씁니다. 예를 들어 반지름 1의 구면은 `(sp.cos(u)*sp.cos(v), sp.sin(u)*sp.cos(v), sp.sin(v))`입니다.
- 기호식은 SymPy로 미분하고 동일한 도함수를 수치 함수로 변환해 작도합니다. 정적분, 자연방정식 복원, 측지선은 수치적으로 풉니다. 5~6장의 일부 벡터장·접속형식·합성곡선 미분은 중심차분과 기호 계산을 비교합니다.
- 1장은 벡터 연산을 먼저 다루고 1.5에서 벡터장의 편도함수 행렬을 계산합니다. 2.3은 곡선 대신 곡률과 열률이 입력입니다. 5.6은 1차 미분형식을 직접 정의합니다.
- 아래 `dg.curve`, `dg.surface`는 NumPy 함수로 작성한 기존 실습에 사용할 수 있습니다. 기호식 교육용 생성자는 `dg.symbolic_curve`, `dg.symbolic_surface`이며 동일한 작도 메서드를 지원합니다.

## 절별 예제와 장별 과제

### 1장 · 벡터

- [1.1 벡터의 연산](ch1_1.py) — b를 바꾼 뒤 b에서 출발하는 a도 그려 평행사변형을 완성하세요.
- [1.2 내적과 정사영](ch1_2.py) — v를 a와 수직으로 바꿔 정사영의 길이를 확인하세요.
- [1.3 외적](ch1_3.py) — a와 b의 순서를 뒤집고 넓이와 법선 방향을 비교하세요.
- [1.4 직선과 평면](ch1_4.py) — 직선 방향을 (1,0,0)으로 바꾸고 교점이 있는지 판정하세요.
- [1.5 벡터장](ch1_5.py) — 회전장을 방사장 (x,y,0)으로 바꾸고 원점에서의 값을 확인하세요.
- **[독립 과제 · 벡터가 만드는 평행사변형](practice1.py)**

### 2장 · 곡선의 국소적 이론

- [2.1 공간곡선](ch2_1.py) — 관찰점 at을 바꿔 단위접선과 속도벡터의 길이를 비교하세요.
- [2.2 곡률과 열률](ch2_2.py) — 높이 증가율 b의 부호를 바꾸고 열률과 밀착원의 반지름을 비교하세요.
- [2.3 자연방정식](ch2_3.py) — 열률을 0으로 바꿔 복원된 곡선이 어느 평면에 놓이는지 설명하세요.
- [2.4 임의속력곡선](ch2_4.py) — 각도를 t로 바꾸고 속력과 곡률 중 무엇이 달라지는지 확인하세요.
- [2.5 곡률과 열률의 관계](ch2_5.py) — z를 t²로 바꿔 τ/κ와 축의 방향이 여전히 일정한지 조사하세요.
- **[독립 과제 · 원나선의 표구](practice2.py)**

### 3장 · 곡선의 대역적 이론

- [3.1 평면곡선의 회전수](ch3_1.py) — t를 -t로 바꾸고 회전수와 전곡률을 비교하세요.
- [3.2 폐공간곡선의 전곡률](ch3_2.py) — a를 0으로 놓고 펜헬 정리의 등호가 성립하는지 확인하세요.
- **[독립 과제 · 회전수와 전곡률](practice3.py)**

### 4장 · 곡면의 국소적 이론

- [4.1 편도함수](ch4_1.py) — p를 바꾸고 두 화살표가 각각 어느 좌표곡선의 접선인지 확인하세요.
- [4.2 정칙 곡면](ch4_2.py) — p를 (0,0)으로 바꿔 매개화가 정칙성을 잃는 이유를 설명하세요.
- [4.3 곡면의 예](ch4_3.py) — X를 구면의 식으로 바꾸고 법선 분포를 비교하세요.
- [4.4 매개변수표현](ch4_4.py) — X(v,u)로 순서를 뒤집고 원점의 법선 방향을 비교하세요.
- [4.5 기본형식](ch4_5.py) — 방향 d를 바꿔 제1기본형식으로 구한 길이의 제곱을 검산하세요.
- [4.6 법곡률](ch4_6.py) — 법곡률이 0인 두 방향을 찾아 화살표를 추가하세요.
- [4.7 주곡률과 주방향](ch4_7.py) — 주방향을 구한 뒤 두 방향의 내적과 길이를 확인하세요.
- [4.8 가우스곡률과 평균곡률](ch4_8.py) — 윤환면의 안쪽과 바깥쪽에서 K의 부호가 다른 이유를 설명하세요.
- **[독립 과제 · 안장면의 접평면](practice4.py)**

### 5장 · 곡면기하학

- [5.1 방향미분](ch5_1.py) — 방향을 (2,1)로 바꾸고 높이의 방향미분과 T의 z성분을 비교하세요.
- [5.2 공변미분](ch5_2.py) — p를 적도로 옮기고 두 미분의 차이가 법선에 평행한지 검산하세요.
- [5.3 모양연산자](ch5_3.py) — 다른 방향에서 -dN과 모양연산자의 결과가 같은지 확인하세요.
- [5.4 곡면 위의 특수곡선](ch5_4.py) — 초기속도를 (1,1)로 바꾸고 측지선이 직선이 되는지 확인하세요.
- [5.5 회전면의 곡률](ch5_5.py) — 모선을 (1,u)로 바꾸고 H가 0인 곡면을 구분하세요.
- [5.6 미분형식](ch5_6.py) — 두 1차 형식의 순서를 바꾸고 쐐기곱의 부호를 예측하세요.
- [5.7 구조방정식](ch5_7.py) — 위도를 바꿔 dω₁₂ = -K dA의 두 계수를 비교하세요.
- **[독립 과제 · 구면의 모양연산자](practice5.py)**

### 6장 · 곡면의 대역적 이론

- [6.1 곡면의 대역적 정리](ch6_1.py) — 구면의 높이 최댓점에서 접평면과 주곡률을 조사하고 다른 점과 비교하세요.
- [6.2 곡면 위에서의 적분](ch6_2.py) — 반지름을 2로 바꾸고 넓이와 전곡률의 변화를 비교하세요.
- [6.3 측지곡률](ch6_3.py) — 위도를 0으로 바꾼 뒤 경로의 진행 방향도 뒤집어 보세요.
- [6.4 가우스–보네 정리](ch6_4.py) — 구면으로 바꾸고 적분 범위를 조정해 오일러 지표를 다시 구하세요.
- **[독립 과제 · 닫힌 곡면의 오일러 지표](practice6.py)**

## 함수 안내

| 대상 | 작도와 계산 |
|---|---|
| `s = dg.Scene()` | `s.vector(v, at=p)`, `s.line(p,d)`, `s.plane(p,a,b)`, `s.vector_field(field,points)`, `dg.projection(v,a)` |
| `c = dg.curve(X, (a,b))` | X는 두 좌표 또는 세 좌표를 반환합니다. `c.tangent_vector(t)`는 단위접선, `c.derivatives(t)[0]`은 속도입니다. |
| 곡선의 이동표구 | `c.frame(t)`는 T,N,B,κ,τ를 반환합니다. `c.frenet_frame(t)`, `c.normal_vector(t)`, `c.binormal_vector(t)`, `c.osculating_circle(t)`는 작도합니다. |
| 곡선의 불변량 | `speed(t)`, `curvature(t)`, `torsion(t)`, `length()`, `turning_number()`, `total_curvature()`. 회전수는 xy 평면의 매끄러운 폐곡선에 적용합니다. |
| 곡선 복원 | `dg.natural_curve(kappa,tau,(a,b))`는 초기점 0과 표준기저에서 호장에 따른 프레네 방정식을 풉니다. |
| `s = dg.surface(X, u_range, v_range)` | X는 NumPy 격자에서도 계산되는 세 좌표를 반환합니다. `dg.sphere`는 경도·위도 순서입니다. `dg.revolution(profile,u_range)`의 모선은 (반지름, 높이)입니다. |
| 곡면의 작도 | `point(p)`, `basis(p)`, `normal(p)`은 값만 구합니다. `tangent_vector(p,d)`, `normal_vector(p)`, `tangent_plane(p)`, `coordinate_curve(p,"u")`, `path(uv,interval)`, `gauss_map(points)`는 그림도 추가합니다. |
| 기본형식과 곡률 | `fundamental_forms(p)`는 I, II 행렬, `shape_operator(p)`는 I⁻¹II를 반환합니다. `normal_curvature(p,d)`, `principal_curvatures(p)`, `principal_directions(p)`, `gaussian_curvature(p)`, `mean_curvature(p)`를 사용합니다. |
| 미분과 적분 | `dg.directional_derivative(f,p,d)`, `s.covariant_derivative(field,p,d)`, `dg.wedge(a,b)`, `dg.exterior_derivative(form,p)`, `s.connection_form(p)`, `s.integrate(f)`. 적분 함수는 매개변수 쌍 하나를 받습니다. |
| 측지선 | `s.geodesic(p,d,duration)`의 d는 좌표 초기속도입니다. `s.geodesic_curvature(uv,t)`에서 uv(t)는 매개변수 쌍입니다. |

## 계산 시 주의점

- 중심차분은 점 주변의 함수값도 사용합니다. 경계 밖에서 정의되지 않는 식은 내부점을 사용하세요. 곡선 속력이 0이면 단위접선이, 곡률이 0이면 프레네 주법선과 열률이 정의되지 않습니다.
- 법선은 Xᵤ×Xᵥ 방향입니다. 구면 극점과 같은 좌표 특이점은 피하세요. 주곡률은 오름차순이고 배꼽점에서는 주방향이 유일하지 않습니다.
- 곡면적분은 직사각형 매개변수 범위를 중복도까지 포함해 적분합니다. 닫힌 곡면 전체를 한 번 덮을 때 6.4의 공식을 적용합니다. 경계가 있으면 경계항도 필요합니다.
- 수치 결과는 근삿값입니다. 작은 차이는 `np.allclose`로 비교하고 적분은 n을 늘려 수렴 여부를 확인하세요. 측지선은 한 좌표계에서 계산하며 표시 범위를 자동으로 벗어나지 않도록 초기속도와 시간을 조절하세요.

## 실행과 검증

```powershell
python labs/ch2_2.py --html output/helix.html
python labs/ch6_4.py --no-show
python -m unittest labs.test_labs
```

[곡선·벡터 구현](../dg/curves.py)과 [곡면 구현](../dg/surfaces.py)은 기존 [Plotly 작도 도구](../modules/figure_plotly.py), [곡면 기초 클래스](../modules/student_surface.py), [프레네 계산](../modules/exercise_geometry.py)을 사용합니다. 배포할 때는 저장소 루트의 dg, modules, labs를 함께 유지하세요. [기존 연습문제](../exercises/README.md)는 추가 탐구에 활용할 수 있습니다.
