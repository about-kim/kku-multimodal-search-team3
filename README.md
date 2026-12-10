# 검색팀(3팀) — 멀티모달 패션 추천: 상품 사진·설명 벡터 검색과 첫 화면 대표 상품

> 2026학년도 2학기(가을) **컴퓨터공학과 전공심화프로젝트** · 코디세이 AI 프로젝트
> 건국대학교 ANCHOR 사업단 · 이노베이션아카데미 협력 과제로 수행했습니다.

## 1. 과제 정보

| 항목 | 내용 |
|---|---|
| 교과목 | 컴퓨터공학과 전공심화프로젝트 (2026년 2학기) |
| 프로젝트 | 코디세이 AI 프로젝트 — 멀티모달(사진 + 구매 기록) 패션 추천 |
| 지원 사업 | 건국대학교 ANCHOR 사업단 (서울시 앵커 사업), 이노베이션아카데미 협력 |
| 수행 기간 | 2026.10.20 ~ 2026.12.08 |
| 저장소 | https://github.com/about-kim/kku-multimodal-search-team3 |
| 지도 | 지도교수 정갑주 · 멘토 이재오, 이태영 |

## 2. 참여자와 팀 구성

| 이름 | 역할 | 맡은 부분 |
|---|---|---|
| 김대한 | 팀장 | 저장소·통합. 1주 CLIP 벡터 정규화(`l2norm`)·검색 품질 지표, 2주 k-means 대표 상품 60개(`pick_representatives`), 3주 대표 상품 추가 검증, 4주 미리 정한 규칙으로 첫 화면 시드 45 확정, 5주 최종 시연 통합 |
| 이준혁 | 팀원 | 1주 FAISS 색인(`make_index`)·HNSW 설정 실험, 2주 상품 CLIP 벡터 Flat vs HNSW 비교, 3주 실제 H&M 2,000개 재비교(Flat 유지), 4주 유사 상품용 사진 벡터 vs 설명글 벡터 비교 |
| 신재욱 | 팀원 | 1주 자기 제외 검색(`topk_excluding_self`)·이미지 vs 텍스트 검색 비교, 2주 색 이름·`collection N` 제거 후 텍스트 검색 비교, 3주 실제 데이터 설명글 색 단어 제거 검증, 4주 상품 종류를 통제한 색 일치 기대값 검증 |

전체 시스템은 세 팀이 나눠 만들었습니다: 검색팀(3팀, CLIP·FAISS) → 추천팀(2팀, Two-Tower) → 전환팀(6팀, A/B Interleaving).

## 3. 주요 기능

| 기능 | 설명 | 실행 |
|---|---|---|
| 상품 벡터 만들기 | 상품 사진·설명글을 CLIP ViT-B/32로 512차원 벡터로 바꾸고 L2 정규화. 결과는 추천팀 B안(사진 사용)의 입력 | `python -m search.clip_embed` |
| 유사 상품 검색 | FAISS Flat(정확 검색)과 HNSW(근사 검색) 색인. 자기 자신을 뺀 비슷한 상품 top-k | `python -m search.faiss_index --build` |
| 첫 화면 대표 상품 60개 | 사진 벡터를 k-means로 60개 군집으로 나누고 군집마다 대표 상품 1개. 시드 45 | `python -m search.onboarding` |
| 검색 품질 지표 | 비슷한 상품 k개 중 색·종류가 같은 비율 (김대한·신재욱 실험이 불러 씀) | `search/quality.py` |
| 최종 시연 (세 팀 연결) | 없는 산출물(분할·인기순·벡터·색인·첫 화면·추천 모델)을 만들고 시연 서버 실행 | `powershell -ExecutionPolicy Bypass -File .\run_demo.ps1` |

## 4. 구조

```
config.py            공통 설정 (5주차: 최종 조합 TT_*, 인기 섞기 POP_ALPHA, 첫 화면 ONBOARDING_SEED)
run_demo.ps1         최종 시연 실행 (5주차)
common/              분할·평가·인기순 (공통)
search/              ★ 검색팀: clip_embed.py, faiss_index.py, onboarding.py, quality.py
ranking/             추천팀: two_tower.py, live.py(실사용 추천), deepfm.py
experiment/          전환팀: server.py(시연 서버), interleaving.py, ab_test.py, simulate_live.py, analyze_live.py
실험/                주차별 실험 스크립트와 보고서 (멘토 제공 공통 스크립트, 김대한_*, 이준혁_*, 신재욱_*, 결과_*)
실행기록/            이준혁 실험 결과표·검증 기록
tests/               통합 테스트 (pytest 23개)
tools/               가짜(toy) 데이터 생성, Kaggle 노트북용 실제 데이터 표본(2,000개) 만들기 셀
```

### 코드 출처

- 세 팀 공통 통합 코드(멘토 이재오 제공 뼈대)에 학생들이 빈칸 구현과 실험을 채웠습니다.
- 우리 팀이 직접 작성·수정한 부분:
  - 1주차 빈칸: `search/clip_embed.py`의 `l2norm` — 김대한, `search/faiss_index.py`의 `make_index` — 이준혁, `topk_excluding_self` — 신재욱 (멘토가 통합하며 다시 정리한 코드)
  - `search/quality.py` — 김대한(1주차)
  - `search/onboarding.py`의 `pick_representatives` — 김대한(2주차)
  - `실험/김대한_*`, `실험/이준혁_*`, `실험/신재욱_*` — 각 이름의 학생, `실험/검색_검증.py`·`실행기록/` — 이준혁
  - 결과 파일: `실험/결과_2주차_대표상품.md`, `결과_3주차_대표상품.md`, `결과_3주차_김대한_추가검증.md`, `결과_4주차_김대한_시드확정*.md` — 김대한, `실험/결과_2주차_신재욱_색제거.json`, `결과_3주차_신재욱_가짜.json`, `결과_3주차_신재욱_실제.json`, `결과_4주차_종류통제.md/.json` — 신재욱
  - 5주차 최종 시연 통합 — 김대한: `config.py`의 5주차 상수, `ranking/live.py`의 인기 섞기(`pop_score`, `alpha`), `experiment/server.py`의 실사용 추천 설정·`/models` 상태 표시·클릭/찜 기록 수정(저장 성공 때만 완료 표시, 참여자 1명당 추천 1회만 기록), `ranking/two_tower.py`의 기본값과 `--shuffle-img` 대조군, `search/onboarding.py`의 기본 시드, `run_demo.ps1`. 인기 섞기의 정의는 멘토 4주차 스크립트 `실험/4주차_인기섞기.py`와 같고, alpha 0.5는 추천팀 4주차 합의(권구현·오영민)를 따랐습니다.
- 파일 이름 앞의 학생 이름과, 일부 스크립트 첫 줄의 `[주차 · 이름]` 표시는 그 실험을 맡은 학생입니다.

신재욱의 주차별 코드·보고서·실행 조건은 [1~4주차 실험 안내](실험/신재욱_실험안내.md)를 참고하세요.

## 5. 실행 방법

```bash
pip install -r requirements.txt
pytest tests -q
```

데이터는 저장소에 없습니다. Kaggle 대회 「H&M Personalized Fashion Recommendations」 규칙에 각자 동의한 뒤 본인 계정으로 내려받아 `data/raw/`에 둡니다. 데이터 없이 동작을 확인하려면 가짜(toy) 데이터 모드를 씁니다.

```bash
python tools/make_toy_data.py         # 가짜 데이터 (data/raw/에 같은 이름으로 씀. 실제 데이터가 있는 폴더에서는 실행하지 않음)
python -m common.split
python -m search.clip_embed           # 진짜 CLIP. GPU가 없으면 CPU로 돌고, 처음 한 번 모델을 내려받음. 모델 없이 흐름만 확인하려면 --fake
python -m search.faiss_index --build
python -m search.onboarding           # 첫 화면 60개, 시드 45
```

최종 시연(Windows PowerShell): `powershell -ExecutionPolicy Bypass -File .\run_demo.ps1` → http://localhost:8000/test

## 6. 결과 요약

| 결론 | 가짜 데이터 (상품 1,484개) | 실제 H&M (상품 2,000개) | 판정 |
|---|---|---|---|
| 첫 화면: 군집 대표 60개가 무작위 60개보다 상품을 고르게 대표 | 시드 20개 모두 coverage 평균 0.9877~0.9882 > 무작위 최고 0.9858. 상품 90% 표본 20개에서도 20/20 (김대한 4주차) | 4주차 보고서에서는 직접 재지 않음 | 유지 (방법의 성질) |
| 첫 화면: "시드 45가 최선" | 45가 1등이지만 다른 시드와 차이 0.0002~0.0004. 상품 10%만 바꿔도 45가 1등인 경우 10/20 (김대한 4주차) | 상품·색 분포가 통째로 다름 (색 61종) | 무너짐 |
| 시드 고르기 | coverage 1등 시드로 고정 (3주차) | — | 고쳐서 나아짐: 미리 정한 규칙으로 45 확정, 재현 가능한 첫 화면. 시연은 저장한 첫 화면 목록 재사용 |
| 설명글 검색은 색 단어에 기댐 | 색 이름·`collection N` 제거 시 같은 색 97.77% → 6.85% (신재욱 2주차) | 58.03% → 19.50% (신재욱 3주차) | 유지 (크기는 다름) |
| 유사 상품 검색은 Flat 선택 | 1,484개, HNSW M16·ef16 Recall@10 0.9992 (이준혁 2주차) | 2,000개, Flat 질의당 평균 0.1750ms로 Flat 유지 (이준혁 3주차) | 유지 (현재 규모) |

## 7. 배운 점과 한계

- 가짜 데이터에서 낸 결론을 실제 데이터에서 다시 확인했고, "시드 45가 최선"처럼 기대와 다른 결과도 그대로 기록했습니다.
- 차이가 작을 때는 숫자 1등 대신 미리 정한 규칙으로 고르는 편이 재현 가능하다는 것을 배웠습니다.
- 한계: 실제 사용자 반응(실사용 테스트)은 확인하지 못했습니다. 결과는 오프라인 평가와 가상 사용자 기준입니다. 사진(B안) 효과는 작고 불확실해서 확인하지 못했습니다.

## 8. 데이터와 라이선스

- H&M 데이터와 상품 사진은 Kaggle 대회 규칙에 따라 이 저장소에 포함하지 않습니다.
- `kaggle.json` 등 인증 파일은 올리지 않습니다.
- 그래서 `실험/이준혁_4주차.md`가 가리키는 상품 사진 격자 png 2개와 `실행기록/시드별_집계.csv`는 저장소에 없습니다(`.gitignore`가 막음). 시드별 비율·겹침 평균은 `실행기록/시드별_결과표.md`에 반올림해 들어 있습니다.
