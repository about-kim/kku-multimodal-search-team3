"""[4주차 · 김대한] 첫 화면 시드 확정 — coverage 평균 차이가 작을 때 무엇으로 정하나

    python 실험/김대한_4주차_시드확정.py                       # 내 데이터(가짜 또는 Kaggle 표본)로 전부 계산
                                                              # 출력에는 개수와 지표만 있고 상품 ID·사진이 없어 팀 채널에 올려도 됩니다
    python 실험/김대한_4주차_시드확정.py --table <결과_3주차_대표상품.md>
                                                              # 데이터 없이 팀원 표만으로 같은 규칙 적용 (2단계는 확인 불가)

정해 둔 규칙 (단계와 순서를 먼저 적고 그대로 적용. 후보는 멘토 스크립트와 같은 시드 42~46)
  1단계 coverage 평균: 최고 시드와의 차이가 '군집 대표가 무작위보다 나은 폭'(군집 평균 − 무작위 평균)의 25% 이내면 동률
  2단계 검정·흰색 중 5개 이상인 색이 많은 순, 같으면 둘 중 적은 쪽 개수가 큰 순.
        4주차_인기섞기.py는 첫 화면에서 검정 5개·흰색 5개를 골라 "검정·흰색 일치" 칸(권구현·오영민)과 격자(홍연일)를 만들고,
        5개가 안 되는 색은 경고 없이 표와 격자에서 빠집니다
  3단계 색 종류가 많은 순
  4단계 카테고리 개수가 전체 비율 기대값에 가까운 순 (|실제 − 기대| 합)
  5단계 coverage 최악값이 높은 순
  그래도 같으면 3주차에 정한 시드(45)를 유지 (바꾸는 비용만 있고 이득이 없음)

함께 재는 것
  - 색 쏠림(가장 많은 색 비율, 자기 제외 무작위 두 상품이 같은 색일 확률)과, 팀 스크립트 색 라벨이 원본 colour_group_name과 다른 상품 수
    (실제 표본에서는 신재욱 3주차 기준 117개가 다름). 검정·흰색은 두 기준으로 모두 셉니다
  - 측정 흔들림: 상품을 부트스트랩(1,000회)으로 다시 뽑아 시드 45와 다른 시드의 coverage 평균 차이 95% 구간
  - 시드 42~61(20개): 무작위 300회 최고값을 넘는지, 색 종류, 검정·흰색 5개를 채우는 시드가 있는지
  - 데이터가 바뀌어도 같은 시드가 뽑히나: 상품의 90%만 남긴 표본 20개에서 시드 42~46을 다시 돌려
    coverage 1등 시드, 규칙이 고른 시드, 군집 > 무작위가 유지되는지 (가짜 → 실제로 옮길 때의 대리 시험)
결과: 실험/결과_4주차_김대한_시드확정.md
"""
import argparse
import re
from collections import Counter

import numpy as np
import pandas as pd

from w3 import C, labels, save
from common.interfaces import load_item_emb
from search.onboarding import pick_representatives

CAND = [42, 43, 44, 45, 46]
EXTRA = list(range(42, 62))
CURRENT = 45            # 3주차에 정한 시드
TIE = 0.25              # 1단계 동률 폭 = 군집 이득의 25%
NEED = 5                # 검정·흰색 각각 필요한 개수
DEMO = ("black", "white")


# ── 규칙 ────────────────────────────────────────────────────
def decide(rows, gain, current=CURRENT, use_bw=True):
    """rows: {seed: dict(mean, worst, n_col, l1, bw)} → (고른 시드, 단계별 남은 후보 기록)"""
    log = []
    best = max(r["mean"] for r in rows.values())
    left = [s for s, r in rows.items() if best - r["mean"] <= TIE * gain]
    log.append(("1. coverage 평균 동률 (차이 ≤ %.5f)" % (TIE * gain), left))
    steps = []
    if use_bw:
        steps.append(("2. 검정·흰색 중 5개 이상인 색이 많은 순", lambda r: (sum(v >= NEED for v in r["bw"]), min(r["bw"]))))
    steps += [("3. 색 종류", lambda r: r["n_col"]),
              ("4. 카테고리 기대값과 가까움", lambda r: -r["l1"]),
              ("5. coverage 최악", lambda r: round(r["worst"], 4))]
    for name, key in steps:
        if len(left) == 1:
            break
        top = max(key(rows[s]) for s in left)
        left = [s for s in left if key(rows[s]) == top]
        log.append((name, left))
    pick = current if current in left else left[0]
    return pick, log


# ── 지표 ────────────────────────────────────────────────────
def measure(X, idx, col, cat, cats, expect):
    sim = (X @ X[idx].T).max(1)
    cc, ct = Counter(col[idx]), Counter(cat[idx])
    return dict(mean=float(sim.mean()), worst=float(sim.min()), n_col=len(cc), max_col=max(cc.values()),
                bw=tuple(cc.get(c, 0) for c in DEMO), n_cat=len(ct), cat=ct,
                l1=float(sum(abs(ct.get(k, 0) - expect[k]) for k in cats)))


def random_cov(X, n_draw, rng):
    return np.array([(X @ X[rng.choice(len(X), 60, replace=False)].T).max(1).mean() for _ in range(n_draw)])


def row_text(s, r, cats):
    return (f"| {s} | {r['mean']:.4f} | {r['worst']:.4f} | {r['n_col']} | {r['max_col']} | {r['bw'][0]} | {r['bw'][1]} | "
            + " | ".join(str(r['cat'].get(k, 0)) for k in cats) + f" | {r['l1']:.1f} |")


# ── 데이터로 전부 계산 ──────────────────────────────────────
def run_data():
    items, colmap = labels()
    ids, X = load_item_emb("img")
    ok = np.array([bool(items.loc[i, "has_image"]) for i in ids])   # search.onboarding과 같은 필터
    ids, X = ids[ok], np.ascontiguousarray(X[ok], dtype="float32")
    col = np.array([colmap[i] for i in ids])
    cat = items.loc[ids, "category"].to_numpy()
    cats = sorted(set(cat))
    expect = {k: (cat == k).mean() * 60 for k in cats}
    # 팀 스크립트는 설명글을 마침표로 나눈 색 라벨(w3.labels)을 씁니다. 원본 colour_group_name 열과 다를 수 있어 함께 셉니다.
    raw = pd.read_csv(C.RAW_DIR / C.ITEM_FILE, dtype={C.ITEM_ID_COL: str}).set_index(C.ITEM_ID_COL)
    orig = raw.loc[ids, "colour_group_name"].astype(str).str.strip().str.lower().to_numpy()
    cn = Counter(col)
    same = sum(v * (v - 1) for v in cn.values()) / (len(col) * (len(col) - 1))
    top_c, top_n = cn.most_common(1)[0]
    out = [f"상품 {len(ids):,}개, 색 {len(set(col))}종, 카테고리 {len(cats)}종. 검정 {int((col == 'black').sum())}개, 흰색 {int((col == 'white').sum())}개 "
           f"(60개 중 기대 {((col == 'black').mean() * 60):.1f}개, {((col == 'white').mean() * 60):.1f}개)",
           f"색 쏠림: 가장 많은 색 {top_c} {top_n / len(col):.1%}, 무작위 두 상품이 같은 색일 확률(자기 제외) {same:.2%}. "
           f"팀 스크립트 색 라벨과 원본 colour_group_name이 다른 상품 {int((col != orig).sum())}개", ""]

    # 1. 후보 시드 표 + 무작위
    rng = np.random.default_rng(0)
    draws = [rng.choice(len(X), 60, replace=False) for _ in range(300)]
    rnd = [measure(X, d, col, cat, cats, expect) for d in draws]
    r_mean = np.array([r["mean"] for r in rnd])
    picks = {s: pick_representatives(X, 60, s)[0] for s in EXTRA}
    rows = {s: measure(X, picks[s], col, cat, cats, expect) for s in EXTRA}
    gain = np.mean([rows[s]["mean"] for s in CAND]) - r_mean.mean()
    head = "| 시드 | coverage 평균 | coverage 최악 | 색 종류 | 한 색 최다 | 검정 | 흰색 | " + " | ".join(cats) + " | 카테고리 차이 |"
    out += ["## 1. 후보 시드 42~46", "", head, "|" + "---|" * (8 + len(cats)),
            "| 전체 비율로 기대 | — | — | — | — | %.1f | %.1f | " % tuple((col == c).mean() * 60 for c in DEMO)
            + " | ".join(f"{expect[k]:.1f}" for k in cats) + " | 0 |"]
    out += [row_text(s, rows[s], cats) for s in CAND]
    out += ["", "검정·흰색은 팀 스크립트와 같은 라벨 기준입니다. 원본 colour_group_name 열 기준 (검정, 흰색): "
            + ", ".join(f"{s}:{tuple(int((orig[picks[s]] == c).sum()) for c in DEMO)}" for s in CAND)]
    bw_ok = np.mean([min(r["bw"]) >= NEED for r in rnd])
    out += ["", f"무작위 60개 300번: coverage 평균 {r_mean.mean():.4f} (최고 {r_mean.max():.4f}), 색 종류 평균 {np.mean([r['n_col'] for r in rnd]):.1f}, "
            f"카테고리 차이 평균 {np.mean([r['l1'] for r in rnd]):.1f}, 검정·흰색 둘 다 5개 이상 {bw_ok:.0%}",
            f"군집 대표가 무작위보다 나은 폭(시드 42~46 평균 − 무작위 평균) = {gain:.5f}. 카테고리 차이 = |실제 − 기대|의 합 (작을수록 고름)"]

    # 2. 측정 흔들림 (부트스트랩: 고른 60개는 그대로, 평가할 상품만 다시 뽑기)
    sims = {s: (X @ X[picks[s]].T).max(1) for s in CAND}
    rng = np.random.default_rng(1)
    B = [rng.integers(0, len(X), len(X)) for _ in range(1000)]
    out += ["", f"## 2. coverage 평균 차이는 측정 흔들림보다 큰가 (상품 부트스트랩 1,000회, 시드 {CURRENT} − 다른 시드)", "",
            "| 비교 | 차이 | 95% 구간 | 0을 포함? |", "|---|---:|---|---|"]
    for s in CAND:
        if s == CURRENT:
            continue
        d = np.array([sims[CURRENT][b].mean() - sims[s][b].mean() for b in B])
        lo, hi = np.percentile(d, [2.5, 97.5])
        out.append(f"| {CURRENT} − {s} | {sims[CURRENT].mean() - sims[s].mean():+.5f} | {lo:+.5f} ~ {hi:+.5f} | {'예' if lo <= 0 <= hi else '아니오'} |")
    out.append(f"\n참고: 1단계 동률 폭은 군집 이득({gain:.5f})의 {TIE:.0%}인 {TIE * gain:.5f}입니다")

    # 3. 규칙 적용
    pick, log = decide({s: rows[s] for s in CAND}, gain)
    out += ["", "## 3. 규칙 적용 (단계마다 남은 시드)", ""] + [f"- {n}: {', '.join(map(str, l))}" for n, l in log]
    out += [f"- **고른 시드: {pick}**"]
    pick_t, log_t = decide({s: rows[s] for s in CAND}, gain, use_bw=False)
    out += [f"- 참고: 2단계(검정·흰색)를 빼고 표의 칸만 쓰면 → {pick_t} (`--table` 모드와 같은 결과)"]

    # 4. 시드 20개
    m20 = np.array([rows[s]["mean"] for s in EXTRA])
    over = sum(m > r_mean.max() for m in m20)
    bw20 = [s for s in EXTRA if min(rows[s]["bw"]) >= NEED]
    one20 = [s for s in EXTRA if max(rows[s]["bw"]) >= NEED]
    out += ["", "## 4. 시드 42~61 (20개)", "",
            f"- coverage 평균 {m20.min():.4f}~{m20.max():.4f} (차이 {m20.max() - m20.min():.5f}), 무작위 300회 최고값을 넘은 시드 {over}/20",
            f"- coverage 1등 시드: {EXTRA[int(m20.argmax())]}, 시드 {CURRENT}의 순위: {int((m20 > rows[CURRENT]['mean']).sum()) + 1}/20",
            "- 색 종류: " + (lambda a, b: f"20개 모두 {a}종" if a == b else f"{a}~{b}종")(
                min(rows[s]['n_col'] for s in EXTRA), max(rows[s]['n_col'] for s in EXTRA)) + f" (전체 {len(set(col))}종)",
            f"- 검정·흰색 둘 다 5개 이상: {len(bw20)}/20" + (f" {bw20}" if bw20 else ""),
            f"- 둘 중 하나라도 5개 이상: {len(one20)}/20 {one20}",
            "- 시드별 (검정, 흰색): " + ", ".join(f"{s}:{rows[s]['bw']}" for s in EXTRA)]

    # 5. 상품 90% 표본 20개
    rng = np.random.default_rng(2)
    best_cov, rule_pick, rank45, beat = Counter(), Counter(), Counter(), 0
    for _ in range(20):
        keep = np.sort(rng.choice(len(X), int(len(X) * 0.9), replace=False))
        Xs, cs, ks = X[keep], col[keep], cat[keep]
        ex = {k: (ks == k).mean() * 60 for k in cats}
        rs = {s: measure(Xs, pick_representatives(Xs, 60, s)[0], cs, ks, cats, ex) for s in CAND}
        rm = random_cov(Xs, 100, rng)
        g = np.mean([r["mean"] for r in rs.values()]) - rm.mean()
        ms = {s: r["mean"] for s, r in rs.items()}
        best_cov[max(ms, key=ms.get)] += 1
        rule_pick[decide(rs, g)[0]] += 1
        rank45[sorted(ms.values(), reverse=True).index(ms[CURRENT]) + 1] += 1
        beat += all(m > rm.max() for m in ms.values())
    fmtc = lambda c: ", ".join(f"{k}: {v}번" for k, v in sorted(c.items()))
    out += ["", "## 5. 상품이 바뀌어도 같은 시드가 뽑히나 (상품 90% 표본 20개, 시드 42~46을 표본마다 다시 군집)", "",
            "| 질문 | 20개 표본 결과 |", "|---|---|",
            f"| 다섯 시드 모두 무작위 100회 최고값보다 coverage가 높았나 | {beat}/20 |",
            f"| coverage 평균 1등 시드 | {fmtc(best_cov)} |",
            f"| 시드 {CURRENT}의 coverage 순위 (5개 중) | {fmtc(rank45)} |",
            f"| 같은 규칙이 고른 시드 | {fmtc(rule_pick)} |"]
    return "\n".join(out)


# ── 표만으로 (데이터 없는 사람용) ────────────────────────────
def run_table(path):
    text = open(path, encoding="utf-8").read()
    lines = [l for l in text.splitlines() if l.startswith("|")]
    cats = [c.strip() for c in lines[0].strip("|").split("|")][4:]
    rows, expect = {}, None
    for l in lines[2:]:
        c = [x.strip() for x in l.strip("|").split("|")]
        if c[0].startswith("전체"):
            expect = dict(zip(cats, map(float, c[4:])))
        elif c[0].isdigit():
            ct = dict(zip(cats, map(int, c[4:])))
            rows[int(c[0])] = dict(mean=float(c[2]), worst=float(c[3]), n_col=int(c[1]), cat=ct, bw=(0, 0))
    for r in rows.values():
        r["l1"] = sum(abs(r["cat"][k] - expect[k]) for k in cats)
    rnd = float(re.search(r"coverage 평균: ([0-9.]+)", text).group(1))
    gain = np.mean([r["mean"] for r in rows.values()]) - rnd
    pick, log = decide(rows, gain, use_bw=False)
    out = [f"표: {path}", "", "| 시드 | coverage 평균 | coverage 최악 | 색 종류 | 카테고리 차이 |", "|---|---:|---:|---:|---:|"]
    out += [f"| {s} | {r['mean']:.4f} | {r['worst']:.4f} | {r['n_col']} | {r['l1']:.1f} |" for s, r in rows.items()]
    out += ["", f"군집 이득 {gain:.5f}, 동률 폭 {TIE * gain:.5f}", ""] + [f"- {n}: {', '.join(map(str, l))}" for n, l in log]
    out += [f"- **고른 시드: {pick}**", "",
            "주의: 표에는 검정·흰색 개수가 없어 2단계를 건너뛰었습니다. 2단계까지 적용하려면 데이터가 있는 환경에서 `--table` 없이 실행합니다."]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", help="팀원이 돌린 결과_3주차_대표상품.md (데이터 없이 규칙만 적용)")
    a = ap.parse_args()
    if a.table:
        save("결과_4주차_김대한_시드확정_표.md", run_table(a.table))
    else:
        save("결과_4주차_김대한_시드확정.md", run_data())


if __name__ == "__main__":
    main()
