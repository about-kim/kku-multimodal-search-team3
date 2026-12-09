"""3주차 색 제거 검색을 재현하고 상품 종류를 통제한 색 기대값을 계산.
python 실험/신재욱_4주차_종류통제.py --root <3주차 프로젝트> --out <결과 폴더>
3주차 본인 코드의 색 제거·임베딩·자기 제외 함수를 이 파일에 이어서 사용한다.
별도 3주차 코드 파일 없이 실행되며, 모델은 로컬 캐시만 사용한다.
"""
import argparse
from collections import Counter
import hashlib
import re
import json
from pathlib import Path
import numpy as np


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

def baselines(colors, types):
    n = len(colors)
    nc, nt, joint = Counter(colors), Counter(types), Counter(zip(types, colors))
    global_p = np.array([(nc[c]-1)/(n-1) for c in colors])
    within = np.array([(joint[t, c]-1)/(nt[t]-1) if nt[t]>1 else np.nan for c,t in zip(colors,types)])
    return global_p, within


def check():
    c = np.array(['black','black','white','white','black'])
    t = np.array(['shirt','shirt','shirt','skirt','single'])
    g,w = baselines(c,t)
    assert np.allclose(g,[.5,.5,.25,.25,.5])
    assert np.allclose(w[:3],[.5,.5,0])
    assert np.isnan(w[3:]).all()
    # 후보를 직접 나열하는 별도 계산으로 자기 제외와 종류 내 기대값을 확인한다.
    for q in range(len(c)):
        candidates = [j for j in range(len(c)) if j != q and t[j] == t[q]]
        if candidates:
            assert np.isclose(w[q], np.mean([c[j] == c[q] for j in candidates]))
    assert exclude_self(np.array([[0,1,2],[1,0,2],[2,0,1]]),2).tolist()==[[1,2],[0,2],[0,1]]
    sample=conditions(['Dark blue shirt. blueberry'],['Dark Blue'])['no_color'][0]
    assert 'blueberry' in sample and not re.search(r'\b(dark|blue)\b',sample,re.I)
    print('CHECK PASS: global / within-type / self-exclusion / singleton / color removal')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path)
    ap.add_argument('--out',type=Path,default=Path(__file__).parent)
    ap.add_argument('--check',action='store_true')
    a=ap.parse_args()
    if a.check:
        check(); return
    if a.root is None:
        ap.error('--root is required')
    import pandas as pd
    import torch
    import faiss
    import transformers
    from transformers import CLIPModel, CLIPProcessor
    items=pd.read_parquet(a.root/'data/processed/items.parquet').sort_values('item_id').reset_index(drop=True)
    arts=pd.read_csv(a.root/'data/raw/articles.csv',dtype={'article_id':str})
    assert items.item_id.is_unique and arts.article_id.is_unique
    aligned=items[['item_id']].merge(arts,left_on='item_id',right_on='article_id',how='left',validate='one_to_one')
    for col in ['colour_group_name','product_type_name']:
        assert aligned[col].notna().all() and aligned[col].astype(str).str.strip().ne('').all()
    colors=aligned.colour_group_name.astype(str).str.strip().str.lower().to_numpy()
    types=aligned.product_type_name.astype(str).str.strip().str.lower().to_numpy()
    texts=items.text.fillna('').astype(str).tolist()
    n=len(items)
    gp,wp=baselines(colors,types)
    torch.set_num_threads(4); faiss.omp_set_num_threads(4)
    model=CLIPModel.from_pretrained(MODEL,local_files_only=True).eval()
    proc=CLIPProcessor.from_pretrained(MODEL,local_files_only=True)
    stripped=conditions(texts,colors)['no_color']
    emb=encode(stripped,model,proc,torch)
    index=faiss.IndexFlatIP(emb.shape[1]); index.add(emb)
    _,ix=index.search(emb,11)
    neighbors=exclude_self(ix)
    observed=(colors[neighbors]==colors[:,None]).mean(axis=1)
    type_match=(types[neighbors]==types[:,None]).mean(axis=1)
    nt=Counter(types); joint=Counter(zip(types,colors))
    # 보조 기준: 검색된 10개 각각의 종류 구성을 그대로 두고, 그 종류 안에서 무작위 선택.
    matched=np.array([np.mean([(joint[types[j],colors[q]]-int(types[j]==types[q]))/(nt[types[j]]-int(types[j]==types[q])) for j in row]) for q,row in enumerate(neighbors)])
    queries={'all':np.arange(n),**{str(s):np.random.default_rng(s).choice(n,min(500,n),replace=False) for s in SEEDS}}
    rows=[]
    for seed,q in queries.items():
        valid=q[np.isfinite(wp[q])]
        rows.append(dict(seed=seed,queries=len(q),eligible=len(valid),same_color=float(observed[q].mean()),same_type=float(type_match[q].mean()),global_random=float(gp[q].mean()),within_type_random=float(wp[valid].mean()) if len(valid) else None,eligible_observed=float(observed[valid].mean()) if len(valid) else None,matched_types_random=float(matched[q].mean())))
    grouped=[]
    for typ in sorted(nt):
        q=np.flatnonzero(types==typ)
        grouped.append(dict(product_type=typ,count=len(q),same_color=float(observed[q].mean()),global_random=float(gp[q].mean()),within_type_random=float(wp[q].mean()) if np.isfinite(wp[q]).all() else None,matched_types_random=float(matched[q].mean())))
    meta=json.loads((a.root/'data/processed/split_meta.json').read_text(encoding='utf-8-sig'))
    result=dict(items=n,fingerprint=str(meta.get('version'))+'-'+str(meta.get('fingerprint')),results=rows,by_type=grouped,model=MODEL,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_sha256=hashlib.sha256(json.dumps(list(zip(items.item_id.tolist(),texts,colors.tolist(),types.tolist())),ensure_ascii=False).encode()).hexdigest(),versions=dict(numpy=np.__version__,torch=torch.__version__,transformers=transformers.__version__,faiss=faiss.__version__))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'결과_4주차_종류통제.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 종류 통제 결과','', '| 질의 | 추출 수 | 비교 가능 | 같은 색(비교 가능 질의) | 같은 종류 내 무작위 | 통제 후 차이(%p) |','|---|---:|---:|---:|---:|---:|']
    for r in rows:
        w=r['within_type_random']
        obs=r['eligible_observed']
        cells=f"{obs:.2%} | {w:.2%} | {(obs-w)*100:+.2f}" if w is not None else '정의 불가 | 정의 불가 | 정의 불가'
        lines.append(f"| {r['seed']} | {r['queries']} | {r['eligible']} | {cells} |")
    lines += ['', '| 질의 | 전체 같은 색 | 전체 무작위 | 같은 종류 | 검색 종류구성 기준 |','|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['seed']} | {r['same_color']:.2%} | {r['global_random']:.2%} | {r['same_type']:.2%} | {r['matched_types_random']:.2%} |")
    lines += ['',f'상품 {n}개, 데이터 지문 {result["fingerprint"]}. 자기 자신을 제외한 top10. 시드 42·43·44는 질의 500개 추출에만 사용한다.', '종류 내 기준 = (질의와 같은 종류·색인 상품 수 − 1) / (같은 종류 상품 수 − 1). 질의별 기대값을 평균한다.', '같은 종류에 자신만 있으면 종류 내 기준이 정의되지 않아 해당 질의를 통제 비교에서 제외한다. JSON의 eligible로 비교 대상을 확인한다.', '검색 종류구성 기준은 실제 이웃 10개의 종류 비율을 유지한 보조 기준이다. 종류 내 기준과 함께 해석하며 인과적 기여를 확정하지 않는다.', '', '| 상품 종류 | 상품 수 | 같은 색 | 종류 내 기대 |', '|---|---:|---:|---:|']
    for r in sorted(grouped,key=lambda x:-x['count']):
        w=r['within_type_random']; cell=f'{w:.2%}' if w is not None else '정의 불가'
        lines.append(f"| {r['product_type']} | {r['count']} | {r['same_color']:.2%} | {cell} |")
    (a.out/'결과_4주차_종류통제.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(rows,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
