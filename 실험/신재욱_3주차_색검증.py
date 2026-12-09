"""CLIP 색 제거 실험. 프로젝트 루트에서 실행. 결과 수치는 실행 후에만 생성한다.

python 실험/신재욱_3주차_색검증.py --dataset real
python 실험/신재욱_3주차_색검증.py --dataset fake
python 실험/신재욱_3주차_색검증.py --check

배포본과 같은 CLIP/정규화/FlatIP/자기 제외 top10을 사용하되,
색과 종류의 정답은 설명문 분해 대신 articles.csv 원본 열에서 가져온다.
"""
import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL = "openai/clip-vit-base-patch32"
SEEDS = [42, 43, 44]


def color_pattern(labels):
    # 색 라벨 전체와 개별 단어 모두 제거한다. Dark Blue의 dark/blue도 포함.
    terms = {str(x).strip().lower() for x in labels if str(x).strip()}
    terms |= {w for x in list(terms) for w in re.findall(r"[a-z]+", x)}
    if not terms:
        raise ValueError("색상 라벨이 비어 있습니다")
    return re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(terms, key=lambda x: (-len(x), x)))) + r")\b", re.I)


def conditions(texts, colors):
    pat = color_pattern(colors)
    def tidy(t):
        return re.sub(r"(\s*\.\s*)+", ". ", re.sub(r"\s+", " ", t)).strip()
    after = [tidy(pat.sub("", t)) for t in texts]
    both = [tidy(re.sub(r"\bcollection\s*\d+\b", "", t, flags=re.I)) for t in after]
    return {"original": texts, "no_color": after, "no_color_collection": both}


def exclude_self(indices, k=10):
    out = []
    for q, row in enumerate(indices):
        chosen = [int(j) for j in row if j >= 0 and j != q][:k]
        if len(chosen) != k or len(set(chosen)) != k:
            raise ValueError("검색 결과가 부족하거나 중복됐습니다")
        out.append(chosen)
    return np.asarray(out, dtype=np.int64)


def random_baseline(labels, queries):
    # 자기 자신을 제외한 모집단에서 뽑는 경우의 정확한 기대값.
    _, inv, count = np.unique(labels, return_inverse=True, return_counts=True)
    return float(np.mean((count[inv[queries]] - 1) / (len(labels) - 1)))


def check():
    ix = np.array([[0, 1, 2], [0, 2, 1], [2, 1, 0]])
    assert exclude_self(ix, 2).tolist() == [[1, 2], [0, 2], [1, 0]]
    c = conditions(["Dark blue shirt. collection 2. blueberry"], ["Dark Blue"])
    assert "blueberry" in c["no_color"][0]
    assert not re.search(r"\b(dark|blue)\b", c["no_color"][0], re.I)
    assert "collection 2" in c["no_color"][0]
    assert "collection" not in c["no_color_collection"][0]
    y = np.array(["red", "red", "blue"])
    assert np.isclose(random_baseline(y, np.arange(3)), 1 / 3)
    assert np.isclose(random_baseline(y, np.array([2])), 0)
    try:
        exclude_self(np.array([[0, -1]]), 1)
    except ValueError:
        pass
    else:
        raise AssertionError("부족한 검색 결과를 검출하지 못했습니다")
    print("CHECK PASS: 자기 제외, 이웃 수, 색 제거 경계, collection 제거, 무작위 기대값")
    print("이 검사는 계산 로직만 확인하며 CLIP 실험 결과가 아닙니다.")


def encode(texts, model, processor, torch):
    batches = []
    with torch.no_grad():
        for start in range(0, len(texts), 64):
            inp = processor(text=texts[start:start + 64], padding=True, truncation=True, return_tensors="pt")
            f = model.get_text_features(**inp)
            if hasattr(f, "pooler_output"):
                f = f.pooler_output
            batches.append(f.detach().cpu().numpy())
            print(f"  CLIP {min(start + 64, len(texts))}/{len(texts)}", flush=True)
    mat = np.vstack(batches).astype("float32")
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    if not np.isfinite(mat).all() or (norms <= 0).any():
        raise ValueError("임베딩이 유효하지 않습니다")
    return np.ascontiguousarray(mat / norms)


def report(result):
    rows = result["results"]
    allrows = {r["condition"]: r for r in rows if r["seed"] == "all"}
    b, a = allrows["original"], allrows["no_color"]
    delta = (b["same_color"] - a["same_color"]) * 100
    stable = all(next(r for r in rows if r["seed"] == s and r["condition"] == "original")["same_color"] > next(r for r in rows if r["seed"] == s and r["condition"] == "no_color")["same_color"] for s in SEEDS)
    names = {"original": "원본", "no_color": "색 단어 제거", "no_color_collection": "색 + collection 제거"}
    lines = ["# 3주차 — 신재욱 (3팀 · 검색)", "", "## 1. 한 일", f"- 사용한 데이터: {'실제 H&M 표본' if result['dataset']=='real' else '가짜 데이터'} {result['items']:,}개. 지문: `{result['fingerprint']}`.", "- 원본 색상·종류 열을 상품 ID로 연결하여, 설명 조건별 CLIP 텍스트 검색의 자기 제외 top10을 비교했다.", f"- 실행 명령: `python 실험/신재욱_3주차_색검증.py --dataset {result['dataset']}`", "", "## 2. 결과", "| 질의 범위 | 조건 | 같은 색 | 같은 종류 |", "|---|---|---:|---:|"]
    for r in rows:
        q = f"전체 {result['items']}개" if r['seed']=='all' else f"시드 {r['seed']} · {r['queries']}개"
        lines.append(f"| {q} | {names[r['condition']]} | {r['same_color']:.2%} | {r['same_type']:.2%} |")
    lines += ["", f"전체 질의 기준 자기 제외 무작위 기대값: 같은 색 {b['random_color']:.2%}, 같은 종류 {b['random_type']:.2%}.", "검색 후보는 모든 상품으로 고정했다. 시드는 질의 상품을 최대 500개 비복원 추출할 때만 사용했다. 세 시드 결과는 독립적인 새 데이터셋 실험이나 통계적 유의성 검정이 아니다.", f"원문에서 collection+숫자가 있는 설명은 {result['collection_rows']}개였다.", "", "### 배포 코드와의 차이", f"배포 코드의 마침표 분해 색 라벨과 원본 색상 열이 다른 상품은 {result['label_mismatch']}개다. 이 수치는 이번 입력에서 계산했다.", "이 코드는 색상 정답과 제거 단어를 원본 colour_group_name에서 얻는다. 복합 색상의 전체 이름과 개별 단어를 모두 제거하고, product_type_name으로 종류를 평가한다. 따라서 배포 코드와 제거 규칙·평가 라벨이 다를 수 있어 서로의 수치를 동일 조건처럼 섞지 않는다.", "", "## 3. 판단 (3줄)", f"1. 색 단어 제거 후 같은 색 비율은 {b['same_color']:.2%}에서 {a['same_color']:.2%}로 바뀌었다(원본-제거 {delta:+.2f}%p). " + ("세 시드에서도 모두 감소하여 이 표본에서 색 이름의 영향을 확인했다." if stable else "세 시드의 변화가 모두 감소한 것은 아니므로 일정한 감소라고 단정하지 않는다."), f"2. 색 제거 후 같은 종류 비율은 {a['same_type']:.2%}, 무작위 기대값은 {a['random_type']:.2%}다. 입력에 종류명이 포함되어 있어 사진만으로 종류를 인식한 성능은 아니다.", f"3. 색 제거 후 같은 색 비율과 무작위 기대값의 차이는 {(a['same_color']-a['random_color'])*100:+.2f}%p다. 잔여 색 표현과 상품 종류별 색 분포의 기여는 분리하지 않았다.", "", "## 4. 가짜 데이터 결론과 비교 (1줄)", "- 동일 코드로 실행한 가짜/실제 결과가 모두 준비된 후 비교해야 한다. 친구의 수치나 과거 다른 제거 규칙의 수치를 그대로 사용하지 않았다.", "", "## 5. 아직 모르겠는 것 (1줄)", "- 종류명과 소재·형태 설명이 검색에 각각 얼마나 기여하는지는 따로 측정하지 않았다.", "", "계산 결과와 판단 문장은 실행 결과에서 자동 작성됐다. 제출자는 숫자와 해석을 읽고 자신의 설명으로 확인해야 한다."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["real", "fake"])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check(); return
    if not args.dataset:
        ap.error("--dataset real 또는 --dataset fake를 지정하세요")
    raw = ROOT / "data/raw/articles.csv"
    itemsfile = ROOT / "data/processed/items.parquet"
    if not raw.exists() or not itemsfile.exists():
        raise SystemExit("데이터가 없습니다. 본인 표본을 data/raw에 풀고 python -m common.split을 먼저 실행하세요. 가짜 데이터는 별도 프로젝트 폴더를 사용하세요.")
    import pandas as pd
    import faiss
    import torch
    import transformers
    from transformers import CLIPModel, CLIPProcessor
    items = pd.read_parquet(itemsfile).sort_values("item_id").reset_index(drop=True)
    arts = pd.read_csv(raw, dtype={"article_id": str})
    if not items.item_id.is_unique or not arts.article_id.is_unique:
        raise ValueError("상품 ID가 중복됩니다")
    aligned = items[["item_id"]].merge(arts, left_on="item_id", right_on="article_id", how="left", validate="one_to_one")
    for col in ["colour_group_name", "product_type_name"]:
        if aligned[col].isna().any() or aligned[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"원본 {col} 누락. ID 연결과 데이터 확인 필요")
    y = aligned.colour_group_name.astype(str).str.strip().str.lower().to_numpy()
    ty = aligned.product_type_name.astype(str).str.strip().str.lower().to_numpy()
    texts = items.text.fillna("").astype(str).tolist()
    n = len(texts)
    if n < 11:
        raise ValueError("top10 자기 제외 검색에는 상품이 11개 이상 필요합니다")
    meta_path = ROOT / "data/processed/split_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8-sig")) if meta_path.exists() else {}
    fp = str(meta.get("version", "?")) + "-" + str(meta.get("fingerprint", "미확인"))
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(4)
    model = CLIPModel.from_pretrained(MODEL).eval()
    processor = CLIPProcessor.from_pretrained(MODEL)
    queries = {"all": np.arange(n), **{s: np.random.default_rng(s).choice(n, size=min(500, n), replace=False) for s in SEEDS}}
    rows = []
    cached = {}
    for name, ts in conditions(texts, y).items():
        print(name, flush=True)
        key = tuple(ts)
        if key not in cached:
            cached[key] = encode(ts, model, processor, torch)
        else:
            print("  동일 입력: 이전 임베딩 재사용", flush=True)
        emb = cached[key]
        ix = faiss.IndexFlatIP(emb.shape[1]); ix.add(emb)
        _, indices = ix.search(emb, 11)
        neighbors = exclude_self(indices)
        for seed, q in queries.items():
            rows.append(dict(condition=name, seed=seed, queries=len(q), same_color=float(np.mean(y[neighbors[q]] == y[q, None])), same_type=float(np.mean(ty[neighbors[q]] == ty[q, None])), random_color=random_baseline(y, q), random_type=random_baseline(ty, q)))
    legacy = [(t.split(".")[2].strip().lower() if len(t.split(".")) > 2 else "") for t in texts]
    r = dict(dataset=args.dataset, items=n, fingerprint=fp, model=MODEL, time=datetime.now().astimezone().isoformat(), results=rows, collection_rows=sum(bool(re.search(r"\bcollection\s*\d+\b", t, re.I)) for t in texts), label_mismatch=sum(a != b for a, b in zip(legacy, y)), code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), input_sha256=hashlib.sha256(json.dumps(list(zip(items.item_id.tolist(), texts, y.tolist(), ty.tolist())), ensure_ascii=False).encode()).hexdigest(), versions={"numpy": np.__version__, "torch": torch.__version__, "transformers": transformers.__version__, "faiss": getattr(faiss, "__version__", "unknown")}, query_rows={str(s): q.tolist() for s, q in queries.items()})
    out = ROOT / "실험" / ("신재욱_3주차_" + args.dataset)
    out.mkdir(parents=True, exist_ok=True)
    (out / "실행결과.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "신재욱_3주차.md").write_text(report(r), encoding="utf-8")
    print("완료:", out, flush=True)
    print("4번 비교는 실제/가짜를 같은 코드로 실행한 후 보완하세요. 원본 데이터는 제출하지 않습니다.")


if __name__ == "__main__":
    main()
