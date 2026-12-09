"""[3주차 · 김대한] 대표 상품 60개 추가 검증 (멘토 스크립트 3주차_대표상품.py 보충)

    python 실험/김대한_3주차_추가검증.py [--week2 <2주차 onboarding_items.parquet 경로>]

확인하는 것
  1. 같은 시드를 두 번 돌리면 같은 60개가 같은 순서로 나오는가 (재현성)
  2. 시드 42~61(20개)에서도 군집 대표가 무작위 60개(300회) 최고값보다 coverage가 높은가
  3. colour_group_name 라벨 기준 종류 수, 라벨별 최다 개수 (한 스타일 쏠림). 가짜 데이터에서는 이 라벨이 스타일 군집 이름
  4. 시드끼리 60개가 얼마나 겹치는가 (시드 의존성)
  5. (--week2를 줄 때만) 2주차 제출 목록(시드 42)과 이번 시드 42 목록을 같은 벡터로 비교
결과: 실험/결과_3주차_김대한_추가검증.md
"""
import argparse
from collections import Counter

import numpy as np
import pandas as pd

from w3 import C, save
from common.interfaces import load_item_emb, load_items
from search.onboarding import pick_representatives

MAIN = [42, 43, 44, 45, 46]
EXTRA = list(range(42, 62))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--week2", help="2주차 제출 onboarding_items.parquet 경로 (선택)")
    args = ap.parse_args()
    raw = pd.read_csv(C.RAW_DIR / C.ITEM_FILE, dtype={"article_id": str}).set_index("article_id")
    ids, X = load_item_emb("img")
    X = np.ascontiguousarray(X, dtype="float32")
    col = raw.loc[ids, "colour_group_name"].to_numpy()
    n_col = len(set(col))

    # 멘토 스크립트와 같은 난수(시드 0)로 무작위 60개 300회. coverage와 색 종류를 같은 표본에서 함께 잰다.
    rng = np.random.default_rng(0)
    draws = [rng.choice(len(X), 60, replace=False) for _ in range(300)]
    rnd = np.array([(X @ X[d].T).max(1).mean() for d in draws])
    rnd_col = np.array([len(set(col[d])) for d in draws])

    out = ["## 1. 재현성 (같은 시드 두 번, 순서까지 비교)", "", "| 시드 | 두 번 모두 같은 60개·같은 순서 |", "|---|---|"]
    for s in MAIN:
        a, _ = pick_representatives(X, 60, s)
        b, _ = pick_representatives(X, 60, s)
        out.append(f"| {s} | {'예' if np.array_equal(a, b) else '아니오'} |")

    picks, rows = {}, []
    for s in EXTRA:
        idx, _ = pick_representatives(X, 60, s)
        picks[s] = set(idx.tolist())
        sim = (X @ X[idx].T).max(1)
        cc = Counter(col[idx])
        rows.append((s, sim.mean(), sim.min(), len(cc), max(cc.values()), min(cc.get(k, 0) for k in set(col))))
    df = pd.DataFrame(rows, columns=["seed", "mean", "min", "n_col", "max_per_col", "min_per_col"])

    out += ["", "## 2. 시드 20개 vs 무작위 300회", "",
            f"- 군집 대표 coverage 평균: {df['mean'].mean():.4f} (범위 {df['mean'].min():.4f}~{df['mean'].max():.4f}, 최대-최소 차이 {df['mean'].max() - df['mean'].min():.5f})",
            f"- 무작위 60개 coverage: 평균 {rnd.mean():.4f}, 최고 {rnd.max():.4f}",
            f"- 무작위 최고값보다 높은 시드: {(df['mean'] > rnd.max()).sum()}/{len(df)}",
            f"- 색 라벨(가짜 데이터에서는 스타일 군집) {n_col}종을 모두 담은 시드: {(df['n_col'] == n_col).sum()}/{len(df)} (무작위 60개는 평균 {rnd_col.mean():.1f}종, 전부 담은 비율 {(rnd_col == n_col).mean():.0%})",
            "", "## 3. 시드 42~46 상세 (colour_group_name 라벨 기준. 가짜 데이터에서는 스타일 군집 이름이며 실제 픽셀 색과 다름)", "",
            "| 시드 | coverage 평균 | coverage 최솟값 | 색 종류 | 한 색 최다 | 한 색 최소 |", "|---|---:|---:|---:|---:|---:|"]
    for r in df[df.seed.isin(MAIN)].itertuples():
        out.append(f"| {r.seed} | {r.mean:.4f} | {r.min:.4f} | {r.n_col} | {r.max_per_col} | {r.min_per_col} |")
    out.append(f"\n(색 {n_col}종에 60개를 고르게 나누면 한 색당 {60 / n_col:.1f}개)")

    out += ["", "## 4. 시드끼리 겹치는 상품 수 (60개 중)", "", "| | " + " | ".join(map(str, MAIN)) + " |", "|---|" + "---:|" * len(MAIN)]
    for s in MAIN:
        out.append(f"| {s} | " + " | ".join("—" if s == t else str(len(picks[s] & picks[t])) for t in MAIN) + " |")

    if args.week2:
        w2 = pd.read_parquet(args.week2)["item_id"].astype(str).tolist()
        pos = {v: k for k, v in enumerate(ids)}
        missing = [i for i in w2 if i not in pos]
        cat = load_items().set_index("item_id")["category"]
        idx42, _ = pick_representatives(X, 60, 42)
        out += ["", "## 5. 2주차 제출 목록(시드 42)과 비교 (이번 이미지 벡터로 같이 잼)", "",
                f"- 2주차 목록 {len(w2)}개 중 이번 데이터에 없는 상품: {len(missing)}개",
                "", "| 목록 | coverage 평균 | coverage 최악 | Garment Lower body |", "|---|---:|---:|---:|"]
        for name, idx in [("2주차 제출 목록", [pos[i] for i in w2 if i in pos]), ("3주차 시드 42", list(idx42))]:
            sim = (X @ X[idx].T).max(1)
            low = int((cat.loc[[ids[i] for i in idx]] == "Garment Lower body").sum())
            out.append(f"| {name} | {sim.mean():.4f} | {sim.min():.4f} | {low} |")
        out.append(f"\n두 목록 겹침: {len(set(w2) & set(ids[idx42]))} / 60")
    save("결과_3주차_김대한_추가검증.md", "\n".join(out))


if __name__ == "__main__":
    main()
