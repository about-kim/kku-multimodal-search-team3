"""[2주차 · 김대한] pick_representatives 결과를 시드 3개와 무작위 60개 기준선으로 비교합니다.

    python 실험/김대한_2주차_시드기준선.py --n 60
결과: 화면 출력 + 실험/결과_2주차_대표상품.md
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # torch와 같이 쓸 때 OpenMP 충돌 방지

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402
from common.interfaces import load_item_emb, load_items  # noqa: E402
from search.onboarding import pick_representatives  # noqa: E402
from search.quality import load_labels  # noqa: E402

SEEDS = [42, 43, 44]
N_RANDOM = 1000


def stats(X, color, typ, idx):
    """뽑힌 상품 idx의 지표: 색 종류 수, 종류 라벨 수, 색별 개수 최소/최대, 대표성(coverage) 평균/최악."""
    cnt = np.bincount(color[idx], minlength=color.max() + 1)
    near = (X @ X[idx].T).max(1)  # 모든 상품이 뽑힌 상품 중 가장 가까운 것과 갖는 코사인
    return {"색": len(set(color[idx])), "종류": len(set(typ[idx])), "색최소": cnt.min(), "색최대": cnt.max(),
            "cov평균": near.mean(), "cov최악": near.min()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()

    ids, X = load_item_emb("img")
    items = load_items().set_index("item_id")
    ok = np.array([bool(items.loc[i, "has_image"]) if i in items.index else False for i in ids])
    ids, X = ids[ok], X[ok]  # onboarding.main()과 같은 입력
    color, typ = load_labels(ids)
    pair = (X @ X.T)[np.triu_indices(len(X), 1)].mean()  # 상품 쌍 코사인 평균: 클수록 벡터들이 서로 비슷함
    print(f"상품 {len(ids):,}개, 색 라벨 {color.max() + 1}개, 종류 라벨 {typ.max() + 1}개, 뽑을 개수 n={a.n}, "
          f"모든 상품 쌍의 코사인 평균 {pair:.3f}\n")

    # 1. 시드 3개 (+ 시드 20개의 범위)
    rows, picked = [], {}
    for s in SEEDS:
        idx, clu = pick_representatives(X, a.n, seed=s)
        picked[s] = set(idx.tolist())
        rows.append((f"k-means 시드 {s}", stats(X, color, typ, idx), len(set(clu.tolist()))))
    wide = [stats(X, color, typ, pick_representatives(X, a.n, seed=s)[0]) for s in range(42, 62)]

    # 2. 무작위 n개 기준선
    rng = np.random.default_rng(C.SEED)
    rnd = [stats(X, color, typ, rng.choice(len(ids), a.n, replace=False)) for _ in range(N_RANDOM)]
    col = lambda k: np.array([r[k] for r in rnd], dtype=float)  # noqa: E731

    lines = [f"상품 {len(ids):,}개, 모든 상품 쌍의 코사인 평균 {pair:.3f}", "", "[표 1] 대표 상품 vs 무작위", "",
             "| 방법 | 색 종류 수 | 종류 라벨 수 | 비지 않은 군집 | 색별 개수(최소~최대) | coverage 평균 | coverage 최악 |",
             "|---|---|---|---|---|---|---|"]
    for name, r, ne in rows:
        lines.append(f"| {name} | {r['색']}/{color.max() + 1} | {r['종류']}/{typ.max() + 1} | {ne} | "
                     f"{r['색최소']}~{r['색최대']} | {r['cov평균']:.4f} | {r['cov최악']:.4f} |")
    lines.append(f"| 무작위 {a.n}개 ({N_RANDOM}번 평균, 괄호=최소~최대) | {col('색').mean():.2f} ({col('색').min():.0f}~{col('색').max():.0f})"
                 f" | {col('종류').mean():.2f} ({col('종류').min():.0f}~{col('종류').max():.0f}) | - | "
                 f"{col('색최소').mean():.2f}~{col('색최대').mean():.2f} | {col('cov평균').mean():.4f} ({col('cov평균').min():.4f}~{col('cov평균').max():.4f})"
                 f" | {col('cov최악').mean():.4f} ({col('cov최악').min():.4f}~{col('cov최악').max():.4f}) |")

    lo, hi = min(w["cov평균"] for w in wide), max(w["cov평균"] for w in wide)
    best_rnd = col("cov평균").max()
    lines += ["", "[표 2] 시드를 더 바꿔도 같은가 (시드 42~61, 20개)", "",
              f"- 색 종류 수: {min(w['색'] for w in wide)}~{max(w['색'] for w in wide)} / {color.max() + 1}",
              f"- coverage 평균: {lo:.4f}~{hi:.4f}  (무작위 {N_RANDOM}번 중 최고 {best_rnd:.4f}, "
              f"k-means 20개 시드의 최저가 이보다 {'높음' if lo > best_rnd else '낮거나 같음'})",
              f"- 무작위 {N_RANDOM}번 중 시드 42의 coverage 평균({rows[0][1]['cov평균']:.4f}) 이상인 횟수: "
              f"{int((col('cov평균') >= rows[0][1]['cov평균']).sum())}", "",
              "[표 3] 시드끼리 같은 상품을 뽑았나 (겹치는 개수 / 60)", "",
              "| 시드 쌍 | 겹치는 상품 수 |", "|---|---|"]
    for i, s in enumerate(SEEDS):
        for t in SEEDS[i + 1:]:
            lines.append(f"| {s} - {t} | {len(picked[s] & picked[t])} |")
    lines += ["", "coverage = 전체 상품 각각이 뽑힌 상품 중 가장 가까운 것과 갖는 코사인 (평균 / 가장 못 덮인 상품). 클수록 대표성이 좋음."]

    text = "\n".join(lines)
    print(text)
    out = ROOT / "실험" / "결과_2주차_대표상품.md"
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
