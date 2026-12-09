"""3주차 피드백 반영: 같은 검색 결과를 H&M 원본 색상 열로 재채점한다.

실행: python 실험/이준혁_4주차_색라벨검증.py
멘토의 설명글 색 추출 결과와 원본 colour_group_name 결과를 구분한다.
검색 벡터·순위·질의 집합은 그대로 두고 평가 라벨만 바꾼다.
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from w3 import C, labels, onboarding
from common.interfaces import load_item_emb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "실행기록_4주차"
spec = importlib.util.spec_from_file_location("mentor", ROOT / "실험/4주차_유사상품격자.py")
mentor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mentor)


def main():
    OUT.mkdir(exist_ok=True)
    ids, img = load_item_emb("img")
    txt_ids, txt = load_item_emb("txt")
    assert np.array_equal(ids, txt_ids)
    raw_path = C.RAW_DIR / C.ITEM_FILE
    raw = pd.read_csv(raw_path, dtype={"article_id": str}).set_index("article_id")
    assert raw.index.is_unique and set(ids) <= set(raw.index)
    assert raw.loc[ids, "colour_group_name"].notna().all()
    original = raw.colour_group_name.str.strip().str.lower().to_dict()
    _, parsed = labels()
    pos = {i: j for j, i in enumerate(ids)}
    ob = [i for i in onboarding() if i in pos]
    found = {q: {name: ids[mentor.top(x, pos[q])].tolist()
                 for name, x in (("사진", img), ("설명글", txt))} for q in ob}
    mismatch = sum(original[i] != parsed[i] for i in ids)
    counts = Counter(original[i] for i in ids)
    records = []
    for n in (60, 30):
        for seed in (42, 43, 44):
            qs = np.random.default_rng(seed).choice(ob, n, replace=False)
            r = {"n": n, "seed": seed,
                 "query_label_mismatch": sum(original[q] != parsed[q] for q in qs)}
            for name in ("사진", "설명글"):
                for label_name, lab in (("parsed", parsed), ("original", original)):
                    matched = sum(lab[i] == lab[q] for q in qs for i in found[q][name])
                    r[f"{name}_{label_name}_count"] = matched
                    r[f"{name}_{label_name}_rate"] = matched / (n * 10)
            r["original_chance"] = float(np.mean([(counts[original[q]]-1)/(len(ids)-1) for q in qs]))
            records.append(r)
    # 기존 실행 집계의 일치 여부로 평가 대상이 같음을 확인한다.
    previous = json.loads((OUT / "검증_기록.json").read_text(encoding="utf-8"))["rows"]
    for r, old in zip(records, previous):
        assert (r["n"], r["seed"]) == (old["n"], old["seed"])
        for name in ("사진", "설명글"):
            assert np.isclose(r[f"{name}_parsed_rate"], old[f"{name}_colour"])
    lines = ["# 색 라벨 기준을 바꾼 검증", "",
             f"후보 {len(ids)}개 중 설명글 추출 색과 원본 colour_group_name이 다른 상품: {mismatch}개.",
             "검색 벡터·결과 순위·질의 집합은 고정하고 평가 라벨만 바꿨다.", "",
             "| 질의 수 | 시드 | 설명글 추출 색: 사진 검색 | 설명글 추출 색: 설명글 검색 | 원본 색: 사진 검색 | 원본 색: 설명글 검색 | 원본 색: 우연 기대값 |",
             "|---|---|---|---|---|---|---|"]
    for r in records:
        lines.append(f"| {r['n']} | {r['seed']} | {r['사진_parsed_rate']:.2%} | {r['설명글_parsed_rate']:.2%} | {r['사진_original_rate']:.2%} | {r['설명글_original_rate']:.2%} | {r['original_chance']:.2%} |")
    lines += ["", "원본 색 라벨도 시각적 유사성이나 사용자 선호의 정답은 아니다. 설명글에는 원본 색 이름이 포함된다.",
              "이 표의 차이는 검색 성능 개선량이 아니라 평가 라벨을 바꾼 효과다."]
    (OUT / "색라벨_검증표.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    meta = {"label_mismatch_count": mismatch, "n_candidates": len(ids), "rows": records,
            "raw_articles_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "parsed_metrics_match_previous": True}
    (OUT / "색라벨_검증기록.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
