"""HNSW 설정(M, efSearch) 실험: 512차원 벡터 5만 개, 무작위(가) vs 군집형(나)

    python 실험/이준혁_hnsw설정.py            # 전체 (코어 2개 환경에서 몇 분)
    python 실험/이준혁_hnsw설정.py --n 10000  # 빠른 확인용

정답은 make_index(X, "flat")의 Top-10, 질의는 인덱스에 넣지 않은 별도 벡터 1,000개.
"""
import argparse
import sys
import time
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from search.faiss_index import make_index  # noqa: E402

DIM = 512
K = 10
NC = 500  # 군집 중심 개수


def unit(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype("float32")


def make_data(kind, ratio, n, nq):
    """kind='random'(가) 또는 'cluster'(나). ratio = 잡음 벡터 노름 / 중심 노름."""
    rng = np.random.default_rng(C.SEED)
    if kind == "random":
        return unit(rng.standard_normal((n, DIM), dtype=np.float32)), unit(rng.standard_normal((nq, DIM), dtype=np.float32))
    centers = unit(rng.standard_normal((NC, DIM), dtype=np.float32))
    sd = ratio / np.sqrt(DIM)  # 차원별 표준편차. 잡음 벡터 노름이 ratio 근처가 됨
    X = centers[rng.integers(0, NC, n)] + sd * rng.standard_normal((n, DIM), dtype=np.float32)
    Q = centers[rng.integers(0, NC, nq)] + sd * rng.standard_normal((nq, DIM), dtype=np.float32)
    return unit(X), unit(Q)


def build_hnsw(X, M, nt):
    faiss.omp_set_num_threads(nt)  # 만드는 시간은 기본 스레드 수로 잼
    index = faiss.IndexHNSWFlat(DIM, M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 80
    t = time.perf_counter()
    index.add(X)
    return index, time.perf_counter() - t


def measure(index, Q, I_true, ef=None, one_by_one=False):
    """recall@10, ms/쿼리. 스레드 1개, 워밍업 1회 뒤 3회 측정의 중앙값."""
    faiss.omp_set_num_threads(1)
    if ef:
        index.hnsw.efSearch = ef
    index.search(Q[:100], K)
    ts = []
    for _ in range(3):
        t = time.perf_counter()
        if one_by_one:
            I = np.vstack([index.search(q[None], K)[1] for q in Q])
        else:
            _, I = index.search(Q, K)
        ts.append(time.perf_counter() - t)
    recall = np.mean([len(set(a) & set(b)) / K for a, b in zip(I, I_true)])
    return recall, np.median(ts) / len(Q) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--nq", type=int, default=1000)
    a = ap.parse_args()
    nt = faiss.omp_get_max_threads()
    print(f"faiss {faiss.__version__}, numpy {np.__version__}, 만드는 시간 스레드 {nt}개, 검색 시간 스레드 1개")
    print(f"상품 {a.n:,}개, 질의 {a.nq:,}개, {DIM}차원, efConstruction 80, k={K}, 시드 {C.SEED}\n")

    rows, sizes, stats, extra = [], {}, [], []
    names = {"random": "(가) 무작위", "cluster": "(나) 군집형"}
    for kind in ("random", "cluster"):
        X, Q = make_data(kind, 0.5, a.n, a.nq)
        flat = make_index(X, "flat")
        S, I_true = flat.search(Q, K)
        sizes[(kind, "Flat")] = len(faiss.serialize_index(flat)) / 2**20

        # 질의와 1위, 10위, 중앙값 유사도 (거리 차이가 얼마나 나는지 확인용)
        med = np.concatenate([np.median(Q[s:s + 250] @ X.T, axis=1) for s in range(0, len(Q), 250)])
        stats.append((names[kind], S[:, 0].mean(), S[:, K - 1].mean(), med.mean()))

        r, ms = measure(flat, Q, I_true)
        r1, ms1 = measure(flat, Q[:200], I_true[:200], one_by_one=True)
        rows.append((names[kind], "Flat(한꺼번에)", "-", "-", r, ms))
        rows.append((names[kind], "Flat(1개씩, 200개)", "-", "-", r1, ms1))

        for M in (8, 16, 32):
            index, tb = build_hnsw(X, M, nt)
            sizes[(kind, M)] = len(faiss.serialize_index(index)) / 2**20
            for ef in (16, 64, 256):
                r, ms = measure(index, Q, I_true, ef)
                rows.append((names[kind], M, ef, tb, r, ms))
                print(f"{names[kind]} M={M} ef={ef}: build {tb:.1f}s recall {r:.3f} {ms:.2f}ms", flush=True)
            if M == 32:  # make_index로 만든 것과 직접 만든 것 비교 (efSearch 64)
                faiss.omp_set_num_threads(1)  # make_index 쪽은 스레드 1개로 만듦 (직접 만든 쪽은 기본 스레드)
                m = make_index(X, "hnsw")
                rm, _ = measure(m, Q, I_true, 64)
                extra.append(f"{names[kind]} M=32 ef=64: 직접 만든 인덱스 recall {rows[-2][4]:.3f}, make_index 인덱스 recall {rm:.3f}")
            if M == 16:  # 같은 설정으로 한 번 더 만들어 재현성 확인
                again, _ = build_hnsw(X, M, nt)
                r2, _ = measure(again, Q, I_true, 64)
                extra.append(f"재현성 {names[kind]} M=16 ef=64: 첫 번째 recall {rows[-2][4]:.3f}, 다시 만든 recall {r2:.3f}")

    print("\n## 표 1. 데이터 | M | efSearch | 만드는 시간(s) | recall@10 | ms/쿼리")
    print("| 데이터 | M | efSearch | 만드는 시간(s) | recall@10 | ms/쿼리 |\n|---|---|---|---|---|---|")
    for d, M, ef, tb, r, ms in rows:
        tb = tb if isinstance(tb, str) else f"{tb:.1f}"
        print(f"| {d} | {M} | {ef} | {tb} | {r:.3f} | {ms:.2f} |")

    print("\n## 표 2. 직렬화한 인덱스 크기(MB)")
    print("| M | (가) 무작위 | (나) 군집형 |\n|---|---|---|")
    for M in ("Flat", 8, 16, 32):
        print(f"| {M} | {sizes[('random', M)]:.1f} | {sizes[('cluster', M)]:.1f} |")

    print("\n## 표 3. 질의와 정답 이웃의 내적 (Flat 기준, 질의 평균)")
    print("| 데이터 | 1위 | 10위 | 전체 중앙값 |\n|---|---|---|---|")
    for d, s1, s10, md in stats:
        print(f"| {d} | {s1:.3f} | {s10:.3f} | {round(md, 3) + 0.0:.3f} |")  # -0.000 방지

    print("\n## 표 4. (나)에서 잡음 비율을 바꾼 결과 (M=16, efSearch=64)")
    print("| 잡음 비율 | recall@10 | ms/쿼리 |\n|---|---|---|")
    for ratio in (0.25, 0.5, 1.0, 2.0, 4.0):
        if ratio == 0.5:  # 표 1에서 이미 잰 값
            r, ms = [(x[4], x[5]) for x in rows if x[0] == names["cluster"] and x[1] == 16 and x[2] == 64][0]
        else:
            X, Q = make_data("cluster", ratio, a.n, a.nq)
            _, I_true = make_index(X, "flat").search(Q, K)
            index, _ = build_hnsw(X, 16, nt)
            r, ms = measure(index, Q, I_true, 64)
        print(f"| {ratio} | {r:.3f} | {ms:.2f} |")

    print()
    for e in extra:
        print(e)


if __name__ == "__main__":
    main()
