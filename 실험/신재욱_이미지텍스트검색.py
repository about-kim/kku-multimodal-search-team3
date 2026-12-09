"""3번 실험: 이미지 벡터 검색 vs 텍스트 벡터 검색 (검색 3팀)

    python 실험/신재욱_이미지텍스트검색.py          # artifacts/emb_clip.npz 가 있으면 사용, 없으면 진짜 CLIP으로 만들어 저장
    python 실험/신재욱_이미지텍스트검색.py --fake   # 가짜 인코더. 흐름 점검용이라 결과는 해석에 쓰지 않음
    python 실험/신재욱_이미지텍스트검색.py --check  # topk_excluding_self 점검 ([1]~[6]). emb_clip.npz 가 있어야 [5], [6] 이 돈다

필요한 것: python -m common.split 을 먼저 실행 (data/processed/items.parquet).
표는 모두 마크다운 형식으로 출력한다. 5번 확인은 python -m search.faiss_index --build 를 해 두었을 때만 돈다.
"""
import argparse
import os
import platform
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402
from common.interfaces import load_items  # noqa: E402
from search.clip_embed import ClipEncoder, FakeEncoder, l2norm, open_image  # noqa: E402
from search.faiss_index import SimilarSearch, make_index, topk_excluding_self  # noqa: E402
from search.quality import knn_exact, neighbor_quality  # noqa: E402

K = 10
QUERY = "0100000007"
NPZ = C.ART_DIR / "emb_clip.npz"


def encode(enc, items, bs=64):
    """상품 전체의 (이미지 벡터, 텍스트 벡터). 각각 L2 정규화."""
    img, txt = [], []
    for s in range(0, len(items), bs):
        c = items.iloc[s: s + bs]
        img.append(enc.images([open_image(p) for p in c["image_path"]]))
        txt.append(enc.texts(c["text"].tolist()))
    return l2norm(np.concatenate(img)), l2norm(np.concatenate(txt))


def search_all(X, ids):
    """모든 상품의 이웃 K개 (id 리스트). Flat 인덱스 + topk_excluding_self."""
    index = make_index(X, "flat")
    return [[i for i, _ in topk_excluding_self(index, ids, X[j], ids[j], K)] for j in range(len(ids))]


def side_by_side(arts, lists, names):
    q = arts.loc[QUERY]
    print(f"질의 상품 {QUERY}: 색 = {q['colour_group_name']}, 종류 = {q['product_type_name']}\n")
    print("| 순위 | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for r in range(K):
        cells = []
        for nb in lists:
            a = arts.loc[nb[r]]
            cells.append(f"{nb[r]} {a['colour_group_name']}/{a['product_type_name']}")
        print(f"| {r + 1} | " + " | ".join(cells) + " |")


def show_desc(arts):
    """텍스트가 정답 라벨을 얼마나 그대로 담고 있나."""
    for iid, a in arts.sample(3, random_state=C.SEED).iterrows():
        print(f"- {iid}: prod_name = {a['prod_name']!r}, product_type_name = {a['product_type_name']!r}, "
              f"colour_group_name = {a['colour_group_name']!r}, detail_desc = {a['detail_desc']!r}")
    has_color = np.mean([c.lower() in d for c, d in zip(arts["colour_group_name"], arts["detail_desc"])])
    print(f"\ndetail_desc 안에 색 이름이 들어 있는 상품 비율 = {has_color:.3f}, "
          f"detail_desc 종류 수 = {arts['detail_desc'].nunique()}, 색 종류 수 = {arts['colour_group_name'].nunique()}")
    print("\ntools/make_toy_data.py 에서 상품 정보를 만드는 줄:")
    for n, line in enumerate((ROOT / "tools" / "make_toy_data.py").read_text(encoding="utf-8").splitlines(), 1):
        if any(w in line for w in ("detail_desc", "product_type_name", "colour_group_name")):
            print(f"  {n}: {line.strip()}")


def check_small():
    """가짜 벡터로 점검: -1 처리, 정확 검색과 비교, 반환 길이, 중복 벡터."""
    rng = np.random.default_rng(0)
    X5 = l2norm(rng.normal(size=(5, 32)))
    ids5 = np.array([f"a{i}" for i in range(5)])
    for kind in ("flat", "hnsw"):
        idx = make_index(X5, kind)
        I = idx.search(X5[0][None], 11)[1][0]
        out = topk_excluding_self(idx, ids5, X5[0], "a0", 10)
        print(f"[1] 5개 인덱스 {kind}: k+1=11개 검색 원시 결과 {I.tolist()}, 거른 뒤 길이 {len(out)}")
    bad = [str(ids5[j]) for j in I if ids5[j] != "a0"]  # -1 필터를 뺀 경우
    print(f"[1] -1 필터를 빼면: 길이 {len(bad)}, 마지막 상품 a4가 {bad.count('a4')}번 들어감")

    for n in (300, 600):
        X = l2norm(rng.normal(size=(n, 64)))
        ids = np.array([f"i{j:04d}" for j in range(n)])
        flat, hnsw = make_index(X, "flat"), make_index(X, "hnsw")
        assert isinstance(hnsw, faiss.IndexHNSWFlat)
        hnsw.hnsw.efSearch = 64
        true = knn_exact(X, 10)[0]
        same, rec = 0, 0.0
        for j in range(n):
            same += [i for i, _ in topk_excluding_self(flat, ids, X[j], ids[j], 10)] == list(ids[true[j]])
            rec += len({str(i) for i, _ in topk_excluding_self(hnsw, ids, X[j], ids[j], 10)} & set(ids[true[j]])) / 10
        print(f"[2] 상품 {n}개: Flat 이웃이 knn_exact와 순서까지 같은 상품 {same}/{n}, HNSW(ef=64) recall@10 {rec / n:.3f}")

    X = l2norm(rng.normal(size=(300, 64)))
    ids = np.array([f"i{j:04d}" for j in range(300)])
    flat = make_index(X, "flat")
    print("[3] 반환 길이 (k: 길이):", {k: len(topk_excluding_self(flat, ids, X[3], ids[3], k)) for k in (1, 5, 10, 50)})
    X[11] = X[10]  # 같은 벡터가 중복되면 자기 자신이 1위가 아닐 수 있음
    flat = make_index(X, "flat")
    raw = flat.search(X[10][None], 3)[1][0].tolist()
    out = topk_excluding_self(flat, ids, X[10], ids[10], 10)
    print(f"[4] 10번과 11번을 같은 벡터로: 10번 검색 원시 상위 3개 {raw}, 결과 길이 {len(out)}, 결과에 자기 자신 있음 = {ids[10] in [i for i, _ in out]}")


def check_real():
    """진짜 CLIP 벡터(emb_clip.npz)로 점검: k만 받았을 때 길이, 1위가 자기가 아닌 상품, HNSW, 섞은 벡터의 이웃."""
    z = np.load(C.ART_DIR / "emb_clip.npz", allow_pickle=True)
    ids, n = z["ids"], len(z["ids"])
    img, txt = l2norm(z["img"]), l2norm(z["txt"])
    for name, X in (("이미지", img), ("텍스트", txt)):
        flat = make_index(X, "flat")
        I = flat.search(X, 11)[1]
        lens = [int(sum(i != j for i in I[j, :10])) for j in range(n)]
        print(f"[5] {name}: 1위가 자기 자신이 아닌 상품 {int((I[:, 0] != np.arange(n)).sum())}개, "
              f"k=10만 받고 자기 자신을 거르면 길이 {sorted(set(lens))}")
        exact = knn_exact(X, 10)[0]
        for ef in (16, 64):
            h = make_index(X, "hnsw")
            assert isinstance(h, faiss.IndexHNSWFlat)
            h.hnsw.efSearch = ef
            outs = [topk_excluding_self(h, ids, X[j], ids[j], 10) for j in range(n)]
            rec = np.mean([len({str(i) for i, _ in o} & set(ids[exact[j]])) / 10 for j, o in enumerate(outs)])
            no_self = int(sum(j not in h.search(X[j][None], 11)[1][0] for j in range(n)))
            print(f"[5] {name} HNSW M=32 ef={ef}: recall@10 {rec:.3f}, 길이가 10보다 짧은 상품 {sum(len(o) < 10 for o in outs)}, "
                  f"k+1 결과에 자기 자신이 없는 상품 {no_self}")
    # w=0.5로 섞은 벡터의 이웃이 이미지 이웃, 텍스트 이웃과 얼마나 겹치나
    nb = {}
    for name, X in (("이미지", img), ("텍스트", txt), ("섞은 것", l2norm(0.5 * img + 0.5 * txt))):
        nb[name] = knn_exact(X, 10)[0]
    for name in ("이미지", "텍스트"):
        ov = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(nb["섞은 것"], nb[name])])
        print(f"[6] w=0.5 섞은 벡터의 이웃과 {name} 이웃의 평균 겹침 {ov:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="가짜 인코더 (점검용)")
    ap.add_argument("--check", action="store_true", help="topk_excluding_self 구현 점검만 실행")
    a = ap.parse_args()
    if a.check:
        check_small()
        check_real()
        return

    items = load_items()
    ids = items["item_id"].to_numpy()
    arts = pd.read_csv(C.RAW_DIR / C.ITEM_FILE, dtype={C.ITEM_ID_COL: str}).set_index(C.ITEM_ID_COL)

    # 임베딩 준비
    if a.fake:
        print("[가짜 인코더: 흐름 점검용입니다. 이 숫자는 결과 문서에 쓰지 않습니다]\n")
        img, txt = encode(FakeEncoder(), items)
    elif NPZ.exists():
        z = np.load(NPZ, allow_pickle=True)  # 팀원 파일의 ids가 object 배열이어도 읽히게
        img, txt = l2norm(z["img"]), l2norm(z["txt"])
        fimg, ftxt = encode(FakeEncoder(), items)
        ok_ids = list(z["ids"]) == items["item_id"].tolist()
        is_fake = np.allclose(img, fimg, atol=1e-4) or np.allclose(txt, ftxt, atol=1e-4)
        print(f"emb_clip.npz 확인: ids 순서가 load_items와 같음 = {ok_ids} ({len(z['ids']):,}개), FakeEncoder 벡터와 같음 = {is_fake}\n")
        if not ok_ids or is_fake:
            sys.exit("emb_clip.npz 가 이 데이터의 진짜 CLIP 벡터가 아닙니다. 표를 만들지 않습니다.")
    else:
        img, txt = encode(ClipEncoder("openai/clip-vit-base-patch32"), items)
        C.ART_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(NPZ, ids=ids.astype(str), img=img, txt=txt)
        print(f"저장: {NPZ}\n")
    print(f"상품 {len(ids):,}개, k = {K}, 시드 = {C.SEED}\n")

    nb_img, nb_txt = search_all(img, ids), search_all(txt, ids)
    ov = np.mean([len(set(x) & set(y)) / K for x, y in zip(nb_img, nb_txt)])
    print("## 1. 이미지 이웃과 텍스트 이웃의 겹침")
    print(f"평균 |A ∩ B| / {K} = {ov:.3f}  (무작위로 골랐을 때 기대값 = {K / (len(ids) - 1):.3f})")
    for name, X, nb in (("이미지", img, nb_img), ("텍스트", txt, nb_txt)):
        exact = knn_exact(X, K)[0]
        same = sum(set(ids[r]) == set(x) for r, x in zip(exact, nb))
        print(f"점검: {name} 검색이 knn_exact 와 이웃 집합이 같은 상품 = {same}/{len(ids)}")
    print()

    qi, qt = neighbor_quality(img, ids, K), neighbor_quality(txt, ids, K)
    print("## 2. 품질 비교")
    print("| 벡터 | 같은 색 | 같은 종류 | 유사도 평균 |\n|---|---|---|---|")
    print(f"| 이미지 | {qi['same_color']:.3f} | {qi['same_type']:.3f} | {qi['mean_sim']:.3f} |")
    print(f"| 텍스트 | {qt['same_color']:.3f} | {qt['same_type']:.3f} | {qt['mean_sim']:.3f} |")
    print(f"| 기준선(무작위) | {qi['base_color']:.3f} | {qi['base_type']:.3f} | - |\n")

    print("## 3. 섞기: w*이미지 + (1-w)*텍스트 를 다시 정규화")
    print("| w | 같은 색 | 같은 종류 | 유사도 평균 |\n|---|---|---|---|")
    mixed = {}
    for w in (0, 0.3, 0.5, 0.7, 1.0):
        mixed[w] = l2norm(w * img + (1 - w) * txt)
        q = neighbor_quality(mixed[w], ids, K)
        print(f"| {w} | {q['same_color']:.3f} | {q['same_type']:.3f} | {q['mean_sim']:.3f} |")
    # w=0, w=1 은 2번 표의 텍스트, 이미지와 같아야 함
    assert np.allclose(mixed[0], txt, atol=1e-5) and np.allclose(mixed[1.0], img, atol=1e-5)
    print("\n벡터별 전체 상품 쌍 유사도 (자기 자신 제외):")
    print("| 벡터 | 평균 | 표준편차 |\n|---|---|---|")
    off = ~np.eye(len(ids), dtype=bool)
    for name, X in (("이미지", img), ("텍스트", txt)):
        s = (X @ X.T)[off]
        print(f"| {name} | {s.mean():.3f} | {s.std():.3f} |")
    print(f"\n같은 상품의 이미지 벡터와 텍스트 벡터 코사인 평균 = {(img * txt).sum(1).mean():.3f}\n")

    print("## 4. 나란히 보기")
    pos = list(ids).index(QUERY)
    side_by_side(arts, [nb_img[pos], nb_txt[pos], search_all(mixed[0.5], ids)[pos]], ["이미지", "텍스트", "섞은 것(w=0.5)"])
    print()

    print("## 5. python -m search.faiss_index --kind img --query 와 비교")
    try:
        cli = [(i, round(s, 4)) for i, s in SimilarSearch("img").search_similar(QUERY, K)]
        index = make_index(img, "flat")
        mine = [(i, round(s, 4)) for i, s in topk_excluding_self(index, ids, img[pos], QUERY, K)]
        print(f"id 순서 같음 = {[i for i, _ in cli] == [i for i, _ in mine]}, 점수(소수 4자리) 같음 = {cli == mine}")
    except Exception as e:
        print(f"건너뜀 ({type(e).__name__}): python -m search.faiss_index --build 를 먼저 실행해야 합니다.")
    print()

    print("## 6. articles.csv 의 상품 설명")
    show_desc(arts)

    print(f"\n환경: {platform.system()} {platform.release()}, CPU {os.cpu_count()}코어, "
          f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, faiss {faiss.__version__}")


if __name__ == "__main__":
    main()
