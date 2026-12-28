# IMC Differential Geometry

**학생용 실습** [1~6장 전체 31개 절과 함수 안내](labs/README.md)에서
시작하세요. 예를 들어 저장소 루트에서 `python labs/ch4_1.py`를 실행하면
SymPy로 구한 성분별 미분 과정과 관찰점의 계산값을 두 좌표곡선 및 접벡터와 함께 볼 수 있습니다.

기존 교재의 Mathematica 구현을 Python으로 이관하고, 미분기하학의 주요 기하적
대상을 시각화하는 학부 수준의 코드북 프로젝트입니다. 교재의 수학적 내용과 기존
구현 의도를 유지하면서 Python 기반의 계산 및 대화형 2D·3D 시각화로 재구성하는
것을 목표로 합니다.

본 과제의 최종 개발 산출물은 표준화된 `.py` 소스코드이며, GitHub 탑재를 필수
과업으로 합니다.

## 프로젝트 목표

- 교재에 수록된 Mathematica 구현을 재현 가능한 Python 코드로 이관합니다.
- 기존 구현의 수식, 매개변수와 시각화 의도를 가능한 한 보존합니다.
- 곡선과 곡면을 대화형 2D·3D 그래프로 시각화합니다.
- 기호 연산과 수치 계산을 연결하여 수식의 기하적 의미를 설명합니다.
- 공통 기능을 모듈화하여 챕터별 코드의 중복을 줄입니다.
- 2009–2026학년도 교원임용시험 관련 미분기하학 문제와 시각화 자료를 제공합니다.
- 연구 보고서 작성에 활용할 수 있는 코드와 결과물을 체계적으로 관리합니다.

## 기술 스택

프로젝트에서 사용하는 기본 라이브러리는 다음과 같습니다.

| 라이브러리 | 용도 |
|---|---|
| NumPy | 배열 처리와 수치 계산 |
| Plotly | 대화형 2D·3D 시각화 |
| PyVista | 교재 본문의 3D 곡선·곡면 시각화 |
| SciPy | 과학 계산과 수치해석 |
| SymPy | 수식의 기호 연산 |
| Geomstats | 미분기하학과 리만기하학 계산 |

본문 그림에는 Plotly와 PyVista를 병행합니다. 위 목록에 없는 라이브러리가 필요한
경우에는 도입 목적과 활용 범위를 팀에 공유한 후 결정합니다.

> 현재 루트의 `main.py`는 Matplotlib으로 작성된 초기 예제입니다. 프로젝트의
> 라이브러리 기준에 맞추려면 추후 Plotly 기반 코드로 변경하거나 적절한 예제
> 디렉터리로 이동해야 합니다.

## 저장소 구조

```text
SRC_Differential_Geometry/
├── README.md                 # 프로젝트 전체 안내
├── main.py                   # 초기 시각화 예제
├── ch1-3/                    # 벡터와 곡선의 국소적·대역적 이론
├── ch4-6/                    # 곡면의 국소적 이론·곡면기하학·대역적 이론
├── ch7/                      # Mathematica 실습 내용의 Python 이관
├── supplement_exam/          # 2009–2026학년도 교원임용시험
└── modules/                  # 공통 계산 및 시각화 모듈
```

각 담당 영역의 개념 설명, 파일 목록과 실행 방법은 해당 디렉터리의 `README.md`에
작성합니다.

## 교재 구성 및 구현 범위

아래 목차를 기준으로 Mathematica 구현을 확인하고 Python 코드로 이관합니다.

<details>
<summary><strong>01 벡터</strong></summary>

- 1.1 벡터의 연산 — 3쪽
- 1.2 내적 — 7쪽
- 1.3 외적 — 17쪽
- 1.4 직선과 평면 — 23쪽
- 1.5 벡터장 — 28쪽

</details>

<details>
<summary><strong>02 곡선의 국소적 이론</strong></summary>

- 2.1 공간곡선 — 37쪽
- 2.2 곡률과 열률 — 49쪽
- 2.3 자연방정식 — 59쪽
- 2.4 임의속력곡선 — 62쪽
- 2.5 곡률과 열률의 관계 — 69쪽

</details>

<details>
<summary><strong>03 곡선의 대역적 이론</strong></summary>

- 3.1 평면곡선의 대역적 이론 — 79쪽
- 3.2 공간곡선의 대역적 이론 — 90쪽

</details>

<details>
<summary><strong>04 곡면의 국소적 이론</strong></summary>

- 4.1 다변수 벡터함수의 편도함수 — 95쪽
- 4.2 곡면의 개념 — 99쪽
- 4.3 곡면의 예 — 106쪽
- 4.4 매개변수표현 — 114쪽
- 4.5 기본형식 — 121쪽
- 4.6 법곡률 — 138쪽
- 4.7 주곡률과 주방향 — 145쪽
- 4.8 가우스곡률과 평균곡률 — 158쪽

</details>

<details>
<summary><strong>05 곡면기하학</strong></summary>

- 5.1 방향미분 — 167쪽
- 5.2 공변미분 — 172쪽
- 5.3 모양연산자와 곡률의 표현 — 177쪽
- 5.4 곡면 위의 특수곡선 — 190쪽
- 5.5 회전면의 곡률 — 198쪽
- 5.6 미분형식 — 205쪽
- 5.7 구조방정식 — 212쪽

</details>

<details>
<summary><strong>06 곡면의 대역적 이론</strong></summary>

- 6.1 곡면의 대역적 정리 — 227쪽
- 6.2 곡면 위에서의 적분 — 234쪽
- 6.3 측지곡률 — 239쪽
- 6.4 가우스-보네(Gauss–Bonnet) 정리 — 243쪽

</details>

<details>
<summary><strong>07 Mathematica 실습</strong></summary>

- 7.1 Mathematica 소개 — 257쪽
- 7.2 WolframAlpha — 281쪽
- 7.3 기본 실습 — 289쪽
- 7.4 미분기하학 실습

이 장은 기존 Mathematica 실습의 계산 과정과 시각화 결과를 분석한 뒤, 가능한
내용을 Python 기반 코드로 대응시키는 것을 목표로 합니다.

</details>

<details>
<summary><strong>부록: 중등교사 신규임용후보자 선정경쟁시험</strong></summary>

| 학년도 | 구분 | 쪽 |
|---:|---|---:|
| 2009 | 중등교사 신규임용후보자 선정경쟁시험 | 292 |
| 2010 | 중등교사 신규임용후보자 선정경쟁시험 | 296 |
| 2011 | 중등교사 신규임용후보자 선정경쟁시험 | 299 |
| 2012 | 1차 | 301 |
| 2012 | 2차 | 304 |
| 2013 | 1차 | 306 |
| 2013 | 2차 | 309 |
| 2014 | 중등교사 신규임용후보자 선정경쟁시험 | 311 |
| 2015 | 1차 A | 316 |
| 2015 | 1차 B | 319 |
| 2016 | 1차 A | 321 |
| 2016 | 1차 B | 323 |
| 2017 | 1차 A | 326 |
| 2017 | 1차 B | 327 |
| 2018 | 1차 A | 330 |
| 2018 | 1차 B | 331 |
| 2019 | 1차 A | 333 |
| 2019 | 1차 B | 336 |
| 2020 | 1차 A | 337 |
| 2020 | 1차 B | 341 |
| 2021 | 1차 A | 344 |
| 2021 | 1차 B | 346 |
| 2022 | 1차 A | 347 |
| 2022 | 1차 B | 350 |
| 2023 | 1차 A | 352 |
| 2023 | 1차 B | 353 |
| 2024 | 1차 A | 356 |
| 2024 | 1차 B | 358 |
| 2025 | 1차 A | 360 |
| 2025 | 1차 B | 362 |
| 2026 | 1차 A | 364 |

</details>

## 역할 분담

현재까지 확정된 역할과 운영상 추가로 정해야 할 역할은 다음과 같습니다.

| 구분 | 담당 업무 | 담당자 |
|---|---|---|
| 곡선 파트 | Chapter 1–3 Mathematica 구현의 Python 이관 및 시각화 | 송준모, 류준하, 김태현 |
| 곡면 파트 | Chapter 4–6 Mathematica 구현의 Python 이관 및 시각화 | 노기범 |
| Mathematica 소개 | Chapter 7 내용 분석 및 Python 이관 | 김태현 |
| 교원임용시험 | 부록의 임용시험 관련 코드 및 시각화 | 류준하 |
| 보고서 작성 | 7–8월 제출 보고서 관련 작업 | 김태현 |
| GitHub 관리 | 저장소 구조, 브랜치 및 PR 관리 | 추후 결정 |
| Google Drive 관리 | 공유 자료와 결과물 관리 | 추후 결정 |

역할이 추가되거나 변경될 경우 대면 모임 또는 팀 협의를 거쳐 이 표를 갱신합니다.

## GitHub와 Google Drive 운영

프로젝트는 GitHub와 Google Drive를 함께 사용하는 투트랙 방식으로 운영합니다.

### GitHub

GitHub를 소스코드의 기준 저장소로 사용합니다.

- 표준화된 `.py` 소스코드
- 공통 모듈과 설정 파일
- 프로젝트 및 디렉터리별 README
- 코드 변경 이력과 Pull Request
- 재현에 필요한 소규모 예제 데이터

### Google Drive

Google Drive는 교수 및 연구진의 확인과 결과물 관리를 위한 공유 공간으로 사용합니다.

- 연구 및 제출 보고서
- 회의 자료와 행정 문서
- 발표 자료
- 용량이 큰 이미지, 동영상 및 중간 결과물
- 교수 및 연구진 검토용 결과물

동일한 소스코드를 GitHub와 Google Drive에서 각각 수정하지 않습니다. 코드의 최신
버전은 GitHub를 기준으로 하며, Google Drive에는 필요한 결과물이나 검토용 사본을
제공합니다. Google Drive 링크와 관리 담당자는 확정 후 이 문서에 추가합니다.

## 개발 환경 구성

Python의 최소 지원 버전은 팀 협의를 거쳐 확정할 예정입니다.

저장소를 복제하고 프로젝트 디렉터리로 이동합니다.

```powershell
git clone https://github.com/GBNOH/SRC_Differential_Geometry.git
cd SRC_Differential_Geometry
```

가상환경을 생성하고 활성화합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

현재 기본 라이브러리는 다음과 같이 설치할 수 있습니다.

```powershell
python -m pip install --upgrade pip
python -m pip install numpy plotly pyvista matplotlib scipy sympy geomstats
```

의존성 버전이 확정되면 루트의 `requirements.txt` 또는 `pyproject.toml`을 기준으로
설치하도록 변경합니다.

## 코드 작성 원칙

- 최종 산출물은 실행 가능한 `.py` 파일로 작성합니다.
- 파일명은 내용을 알 수 있는 영문 `snake_case`를 사용합니다.
- 코드 상단에 구현한 개념, 주요 수식과 실행 결과를 설명합니다.
- 수식의 기호와 코드의 변수명은 가능한 한 일관되게 사용합니다.
- 본문 그림은 Plotly 또는 PyVista로, 연습문제와 임용시험은 Plotly로 작성합니다.
- 반복되는 계산, 좌표 변환 및 시각화 기능은 `modules/`로 분리합니다.
- 공통 모듈을 수정할 때는 이를 사용하는 다른 챕터에 미치는 영향을 확인합니다.
- 본문 그림은 `build_figure()`에서 그림 객체를 반환합니다. 모듈을 불러오거나
  그림을 생성할 때 창을 열지 않습니다. 출력과 저장은 직접 실행할 때만 처리합니다.
- 공통 좌표 계산은 `modules/geometry.py`, 표시 기본값은 `modules/style.py`에 둡니다.
  그림별 투영 방향이나 점선 간격 등은 해당 그림 파일에서 지정합니다.

저장소 루트에서 본문 그림을 재사용하는 예입니다. PyVista 그림은
`off_screen=True`로 생성할 수 있으며 사용 후 `close()`로 자원을 해제합니다.

```python
from importlib import import_module

curve = import_module("ch1-3.figure_3_2").build_figure()
surface = import_module("ch4-6.figure_4_5_1").build_figure(off_screen=True)
try:
    print(len(curve.data), surface.bounds)
finally:
    surface.close()
```

본문 그림의 생성과 연습문제·실습을 함께 검사하려면 다음 명령을 실행합니다.

```powershell
python -m unittest modules.test_figures exercises.test_exercises labs.test_labs
```

## 실행

저장소의 최상위 디렉터리에서 원하는 Python 파일을 실행합니다.

```powershell
python .\<담당_디렉터리>\<파일명>.py
```

예를 들어 교원임용시험 관련 코드는 다음과 같은 형식으로 실행합니다.

```powershell
python .\supplement_exam\<파일명>.py
```

실제 실행 파일과 필요한 입력값은 각 디렉터리의 README에서 안내합니다.

## Git 작업 방법

작업 전 `main` 브랜치를 최신 상태로 갱신하고 작업 브랜치를 생성합니다.

```powershell
git switch main
git pull --ff-only origin main
git switch -c feature/<작업명>
```

변경 사항을 확인하고 커밋한 후 원격 저장소에 올립니다.

```powershell
git status
git add <변경한_파일>
git commit -m "<변경 내용을 설명하는 메시지>"
git push -u origin feature/<작업명>
```

GitHub에서 Pull Request를 생성하여 변경 내용을 확인한 후 `main` 브랜치에
병합합니다. 팀 협의 없이 다른 담당자의 파일을 대규모로 이동하거나 이름을
변경하지 않습니다.

## 추후 결정 사항

- 기준 교재의 서지정보와 판본
- Python 최소 지원 버전
- 의존성 버전 및 관리 파일
- GitHub 및 Google Drive 관리 담당자
- Google Drive 공유 링크
- 결과 이미지와 동영상의 저장 및 파일명 규칙
- 프로젝트 라이선스
