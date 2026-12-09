"""1번 실험: 가짜 인코더 vs 진짜 CLIP (img_emb로 비슷한 상품 10개를 찾았을 때의 품질)

    python 실험/김대한_clip비교.py

고정: 상품 목록(load_items, 1,484개), k=10, 시드 config.SEED, 검색 벡터 img_emb
바꿈: 인코더 (FakeEncoder / ClipEncoder)
artifacts/item_emb.parquet은 건드리지 않고 artifacts/emb_fake.npz, emb_clip.npz만 만든다.
진짜 CLIP을 못 받으면 가짜 인코더 행만 계산하고 CLIP 행은 [실행 후 기입]으로 남긴다.
"""
import argparse
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from common.interfaces import load_items  # noqa: E402
from search.clip_embed import ClipEncoder, FakeEncoder, l2norm, open_image  # noqa: E402
from search.quality import knn_exact, load_labels, neighbor_quality  # noqa: E402

K = 10
NA = "[실행 후 기입]"
SEEN = ["0100000357", "0100000434", "0100000140", "0100000462", "0100000021", "0100000182"]  # 직접 열어 본 그림


def encode(enc, items, batch):
    """정규화 전 이미지/텍스트 벡터와 이미지 유무."""
    img, txt, ok = [], [], []
    for s in range(0, len(items), batch):
        chunk = items.iloc[s: s + batch]
        ims = [open_image(p) for p in chunk["image_path"]]
        ok += [im is not None for im in ims]
        ims = [im if im is not None else Image.new("RGB", (224, 224), (128, 128, 128)) for im in ims]
        img.append(enc.images(ims))
        txt.append(enc.texts(chunk["text"].tolist()))
    return np.concatenate(img), np.concatenate(txt), np.array(ok)


def embed(name, make_enc, items, batch):
    """artifacts/emb_<name>.npz가 있으면 읽고, 없으면 계산해서 저장. 정규화된 (img, txt) 반환."""
    path = C.ART_DIR / f"emb_{name}.npz"
    ids = items["item_id"].to_numpy().astype(str)
    if path.exists():
        z = np.load(path)
        if np.array_equal(z["ids"], ids):
            return z["img"], z["txt"]
    t0 = time.time()
    img, txt, ok = encode(make_enc(), items, batch)
    img, txt = l2norm(img), l2norm(txt)
    img[~ok] = txt[~ok]  # clip_embed.py와 같은 처리
    C.ART_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=ids, img=img, txt=txt)
    print(f"{name}: {len(ids):,}개 인코딩 {time.time() - t0:.0f}초 -> {path.name}")
    return img, txt


def same_color_type(emb, ids):
    """색이 같은 (상품, 이웃) 쌍만 모아서 본 종류 일치율. 기준선은 같은 색 상품끼리 무작위로 짝지은 경우."""
    color, typ = load_labels(ids)
    idx, _ = knn_exact(emb, K)
    same_c = color[idx] == color[:, None]
    same_t = typ[idx] == typ[:, None]
    ct = np.zeros((color.max() + 1, typ.max() + 1))
    np.add.at(ct, (color, typ), 1)
    base = (ct * (ct - 1)).sum() / (ct.sum(1) * (ct.sum(1) - 1)).sum()
    return int(same_c.sum()), float(same_t[same_c].mean()), float(base)


def look_images(items):
    """직접 열어 본 그림의 라벨, 평균 색, 픽셀 잡음. 그리고 색 라벨 안/밖에서 평균 색이 얼마나 퍼지는지."""
    lab = pd.read_csv(C.RAW_DIR / C.ITEM_FILE, dtype={C.ITEM_ID_COL: str}).set_index(C.ITEM_ID_COL)
    px = lambda i: np.asarray(Image.open(C.image_path(i)).convert("RGB"), dtype=float)
    print("| item_id | 색 라벨 | 종류 라벨 | 평균 RGB | 픽셀 표준편차(RGB 평균) |\n|---|---|---|---|---|")
    for i in SEEN:
        r = px(i).mean((0, 1))
        print(f"| {i} | {lab.loc[i, 'colour_group_name']} | {lab.loc[i, 'product_type_name']} | "
              f"{r[0]:.0f}, {r[1]:.0f}, {r[2]:.0f} | {px(i).std((0, 1)).mean():.3f} |")
    m = np.stack([px(i).mean((0, 1)) for i in items["item_id"]])
    color = lab.loc[items["item_id"], "colour_group_name"].to_numpy()
    cm = np.stack([m[color == c].mean(0) for c in np.unique(color)])
    d = np.linalg.norm(cm[:, None] - cm[None], axis=2)
    within = np.mean([m[color == c].std(0).mean() for c in np.unique(color)])
    print(f"상품별 평균 RGB 표준편차: 전체 {m.std(0).mean():.3f}, 같은 색 라벨 안 {within:.3f}")
    print(f"색 라벨 15개의 평균 RGB 사이 최소 거리 {d[d > 0].min():.3f}")
    m8 = np.stack([np.asarray(Image.open(C.image_path(i)).convert("RGB").resize((8, 8)), dtype=float) for i in items["item_id"]])
    print(f"FakeEncoder처럼 8x8로 줄인 뒤 한 장 안 셀 값의 표준편차 평균 {m8.std((1, 2)).mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()

    items = load_items()
    ids = items["item_id"].to_numpy()
    embs = {"가짜 인코더": embed("fake", FakeEncoder, items, a.batch)[0]}
    try:
        embs["진짜 CLIP"] = embed("clip", lambda: ClipEncoder(a.model), items, a.batch)[0]
    except Exception as e:
        print(f"진짜 CLIP 사용 불가: {type(e).__name__}: {str(e)[:150]}".replace("\n", " "))

    q = {n: neighbor_quality(e, ids, K) for n, e in embs.items()}
    b = q["가짜 인코더"]
    print(f"\n상품 {len(ids):,}개, k={K}, 시드 {C.SEED}, 검색 벡터 img_emb\n")
    print("[표 1] 인코더별 이웃 품질")
    print("| 인코더 | 같은 색 | 같은 종류 | 유사도 평균 |\n|---|---|---|---|")
    for n in ["가짜 인코더", "진짜 CLIP"]:
        r = q.get(n)
        print(f"| {n} | {r['same_color']:.3f} | {r['same_type']:.3f} | {r['mean_sim']:.3f} |" if r
              else f"| {n} | {NA} | {NA} | {NA} |")
    print(f"| 기준선(무작위 이웃) | {b['base_color']:.3f} | {b['base_type']:.3f} | - |")

    print("\n[표 A] 색이 같은 이웃 쌍만 모아서 본 종류 일치율")
    print("| 인코더 | 같은 색인 이웃 쌍 수 | 그중 종류 일치율 | 기준선(같은 색끼리 무작위) |\n|---|---|---|---|")
    for n in ["가짜 인코더", "진짜 CLIP"]:
        if n in embs:
            m, r, base = same_color_type(embs[n], ids)
            print(f"| {n} | {m:,} | {r:.3f} | {base:.3f} |")
        else:
            print(f"| {n} | {NA} | {NA} | {NA} |")

    raw = encode(FakeEncoder(), items, a.batch)[0]
    r = neighbor_quality(raw, ids, K)
    print("\n[표 B] 가짜 인코더: l2norm 전/후 (검색은 둘 다 내적)")
    print("| 벡터 | 같은 색 | 유사도 평균 |\n|---|---|---|")
    print(f"| 정규화 전 | {r['same_color']:.3f} | {r['mean_sim']:.3f} |")
    print(f"| 정규화 후 | {b['same_color']:.3f} | {b['mean_sim']:.3f} |")
    L = np.linalg.norm(raw, axis=1)
    print(f"(정규화 전 벡터 길이: 평균 {L.mean():.3f}, 최소 {L.min():.3f}, 최대 {L.max():.3f})")

    print("\n[표 C] 직접 열어 본 그림 6장 (색 이름과 실제 그림 색이 맞는지)")
    look_images(items)

    try:
        import torch
        tv = torch.__version__
    except ImportError:
        tv = "없음"
    print(f"\n환경: {platform.platform()}, CPU {os.cpu_count()}코어, Python {platform.python_version()}, "
          f"numpy {np.__version__}, pandas {pd.__version__}, torch {tv}")


if __name__ == "__main__":
    main()
