"""팀 공용 검색 품질 지표: 비슷한 상품 k개 중 색 / 종류가 같은 비율 (3명이 같이 씀)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


def load_labels(ids):
    """ids(상품 id 배열, 임베딩 순서) → (color_codes, type_codes). 둘 다 int 배열."""
    # article_id를 str로 읽어야 앞자리 0이 안 사라짐
    df = pd.read_csv(C.RAW_DIR / C.ITEM_FILE, dtype={C.ITEM_ID_COL: str}).set_index(C.ITEM_ID_COL)
    df = df.loc[list(ids)]  # articles.csv 순서가 아니라 ids 순서로 맞춤
    return pd.factorize(df["colour_group_name"])[0], pd.factorize(df["product_type_name"])[0]


def knn_exact(emb, k=10):
    """emb[N, d] → (idx[N, k], sim[N, k]). 행렬곱으로 정확 검색, 자기 자신 제외, 유사도 내림차순."""
    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)
    idx = np.argsort(-sim, axis=1)[:, :k]
    return idx, np.take_along_axis(sim, idx, axis=1)


def neighbor_quality(emb, ids, k=10):
    """→ {"same_color", "same_type", "mean_sim", "base_color", "base_type"}"""
    color, typ = load_labels(ids)
    idx, sim = knn_exact(emb, k)
    n = len(ids)
    out = {}
    for name, lab in [("color", color), ("type", typ)]:
        out["same_" + name] = float((lab[idx] == lab[:, None]).mean())
    out["mean_sim"] = float(sim.mean())
    for name, lab in [("color", color), ("type", typ)]:
        # 무작위로 이웃을 골랐을 때 기대 일치율: (같은 라벨 개수 - 1) / (N - 1) 의 평균
        out["base_" + name] = float(((np.bincount(lab)[lab] - 1) / (n - 1)).mean())
    return out
