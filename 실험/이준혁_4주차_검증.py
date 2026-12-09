"""멘토 실험을 시드별로 보존하고, 일부 질의를 뽑아 결론의 민감도를 확인한다.

실행: python 실험/이준혁_4주차_검증.py
필요: 3주차 공통 코드·본인 데이터·임베딩·대표 상품 + 4주차 추가 코드.
표본/임베딩/원본 사진은 출력 폴더에 복사하지 않는다.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from collections import Counter

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
import pandas as pd
from w3 import C, labels, onboarding
from common.interfaces import load_item_emb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "실행기록_4주차"
SCRIPT = ROOT / "실험" / "4주차_유사상품격자.py"
spec = importlib.util.spec_from_file_location("mentor_similar", SCRIPT)
mentor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mentor)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    inputs = [C.ITEM_EMB, C.ITEMS, C.ART_DIR / "onboarding_items.parquet"]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    ids, img = load_item_emb("img")
    txt_ids, txt = load_item_emb("txt")
    assert np.array_equal(ids, txt_ids), "두 임베딩의 상품 순서 불일치"
    assert len(set(ids)) == len(ids)
    for x in (img, txt):
        assert np.isfinite(x).all()
        assert np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-3)
    items, colours = labels()
    cats = items.category.to_dict()
    pos = {str(i): j for j, i in enumerate(ids)}
    ob = [str(i) for i in onboarding() if i in pos]
    assert len(ob) == len(set(ob)) == 60
    assert all((C.ROOT / p).is_file() for p in items.loc[ids, "image_path"])
    cc, cl = Counter(cats[i] for i in ids), Counter(colours[i] for i in ids)
    found = {}
    for q in ob:
        found[q] = {}
        for name, x in (("사진", img), ("설명글", txt)):
            idx = mentor.top(x, pos[q])
            recs = [str(ids[j]) for j in idx]
            assert len(set(recs)) == 10 and q not in recs
            scores = x[idx] @ x[pos[q]]
            assert np.all(np.diff(scores) <= 1e-6)
            found[q][name] = recs

    # 정확 내적 계산과 FAISS Flat 검색의 점수를 두 벡터 모두에서 확인한다.
    # 동일 점수인 상품의 순서 차이를 오류로 처리하지 않는다.
    import faiss
    faiss.omp_set_num_threads(1)
    for name, x in (("사진", img), ("설명글", txt)):
        index = faiss.IndexFlatIP(x.shape[1])
        index.add(x)
        for q in ob:
            distances, indices = index.search(x[pos[q]:pos[q] + 1], 11)
            reference = [float(s) for s, j in zip(distances[0], indices[0]) if j != pos[q]][:10]
            actual = x[[pos[i] for i in found[q][name]]] @ x[pos[q]]
            assert np.allclose(actual, reference, atol=1e-5)

    records, selections = [], {}
    for n in (60, 30):
        for seed in (42, 43, 44):
            queries = [str(q) for q in np.random.default_rng(seed).choice(ob, n, replace=False)]
            selections[f"n{n}_seed{seed}"] = queries
            overlaps = [len(set(found[q]["사진"]) & set(found[q]["설명글"])) for q in queries]
            row = {"n": n, "seed": seed, "overlap_mean": float(np.mean(overlaps)),
                   "overlap_min": min(overlaps), "overlap_max": max(overlaps)}
            for name in ("사진", "설명글"):
                row[f"{name}_category"] = sum(cats[i] == cats[q] for q in queries for i in found[q][name]) / (n * 10)
                row[f"{name}_colour"] = sum(colours[i] == colours[q] for q in queries for i in found[q][name]) / (n * 10)
            row["chance_category"] = float(np.mean([(cc[cats[q]] - 1) / (len(ids) - 1) for q in queries]))
            row["chance_colour"] = float(np.mean([(cl[colours[q]] - 1) / (len(ids) - 1) for q in queries]))
            records.append(row)
    assert set(selections["n60_seed42"]) == set(selections["n60_seed43"])
    assert len({frozenset(selections[f"n30_seed{s}"]) for s in (42, 43, 44)}) == 3

    commands = []
    for seed in (42, 43):
        command = [sys.executable, "-X", "utf8", "-B", str(SCRIPT), "--seed", str(seed)]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
        (OUT / f"실행_seed{seed}.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
        for suffix in (".md", "_격자.png"):
            shutil.copy2(ROOT / "실험" / f"결과_4주차_유사상품{suffix}", OUT / f"결과_4주차_유사상품_seed{seed}{suffix}")
        commands.append(f"python 실험/4주차_유사상품격자.py --seed {seed}")

    # 같은 시드의 결과 표와 그림이 파일 단위까지 재현되는지 확인.
    subprocess.run([sys.executable, "-X", "utf8", "-B", str(SCRIPT), "--seed", "42"],
                   cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
    for suffix in (".md", "_격자.png"):
        assert sha(ROOT / "실험" / f"결과_4주차_유사상품{suffix}") == sha(OUT / f"결과_4주차_유사상품_seed42{suffix}")
    assert hashes == {str(p.relative_to(ROOT)): sha(p) for p in inputs}, "실험 중 입력 변경"

    # 공유 파일에는 집계 결과와 지문만 기록하고 개별 상품 목록은 넣지 않는다.
    pd.DataFrame(records).to_csv(OUT / "시드별_집계.csv", index=False, encoding="utf-8-sig")
    lines = ["# 유사 상품 검색: 시드별 집계", "",
             "| 질의 수 | 시드 | 사진: 같은 카테고리 | 설명글: 같은 카테고리 | 사진: 같은 색 | 설명글: 같은 색 | 우연: 카테고리 | 우연: 색 | 겹친 상품 평균/10 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        lines.append(f"| {r['n']} | {r['seed']} | {r['사진_category']:.2%} | {r['설명글_category']:.2%} | {r['사진_colour']:.2%} | {r['설명글_colour']:.2%} | {r['chance_category']:.2%} | {r['chance_colour']:.2%} | {r['overlap_mean']:.3f} |")
    lines += ["", "60개 실험은 같은 60개 전체의 순서만 바뀐다. 30개 실험은 시드마다 질의 집합이 다르다.",
              "대표 상품 집합과 후보 2,000개는 고정했다. 30개 부분집합들은 서로 겹치므로 독립 표본/신뢰구간은 아니다.",
              "색은 설명글에서 읽은 라벨이며, 같은 카테고리는 product_group_name 기준의 넓은 상품군이다."]
    (OUT / "시드별_결과표.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    metadata = {"input_sha256": hashes, "n_candidates": len(ids), "dimensions": img.shape[1],
                "onboarding_count": len(ob), "commands": commands,
                "checks": {"same_seed_table_and_grid_identical": True, "all_images_present": True,
                           "input_unchanged": True, "self_excluded_unique_sorted": True,
                           "both_embeddings_normalized_and_aligned": True,
                           "both_embeddings_match_faiss_flat_scores": True},
                "rows": records,
                "selection_set_sha256": {k: hashlib.sha256("\n".join(sorted(v)).encode()).hexdigest() for k, v in selections.items()},
                "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__, "faiss": faiss.__version__},
                "source_sha256": {SCRIPT.name: sha(SCRIPT), Path(__file__).name: sha(__file__)}}
    (OUT / "검증_기록.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("검증 완료: 자기 자신 제외·중복·정렬·정규화·상품 순서·Flat 점수·사진 존재·동일 시드 재현·입력 보존")


if __name__ == "__main__":
    main()
