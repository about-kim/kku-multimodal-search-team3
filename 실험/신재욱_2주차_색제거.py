"""텍스트의 색 이름과 collection N을 제거한 뒤 같은 CLIP/지표로 평가.

프로젝트 루트: python 실험/신재욱_2주차_색제거.py
공용 데이터 및 기존 임베딩은 수정하지 않는다. 결과는 artifacts/week2_shin에 저장.
"""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME', str(ROOT / '.model_cache'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
sys.path.insert(0, str(ROOT))

import hashlib
import json
import platform
import random
import re
import time

import numpy as np
import pandas as pd
import torch
import config as C
from common.interfaces import load_items
from search.clip_embed import ClipEncoder, l2norm
from search.quality import neighbor_quality


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    out = ROOT / 'artifacts/week2_shin'
    out.mkdir(parents=True, exist_ok=True)
    items = load_items()
    ids = items.item_id.astype(str).to_numpy()
    raw = pd.read_csv(C.RAW_DIR / C.ITEM_FILE, dtype={C.ITEM_ID_COL: str})
    colours = sorted(raw.colour_group_name.dropna().unique(), key=len, reverse=True)
    colour_re = re.compile(r'\b(?:' + '|'.join(map(re.escape, colours)) + r')\b', re.I)
    collection_re = re.compile(r'\bcollection\s+\d+\b', re.I)

    def clean(text):
        text = colour_re.sub('', str(text))
        text = collection_re.sub('', text)
        parts = [' '.join(part.split()) for part in text.split('.')]
        return '. '.join(part for part in parts if part)

    original = items.text.astype(str).tolist()
    cleaned = [clean(t) for t in original]
    assert all(not colour_re.search(t) and not collection_re.search(t) for t in cleaned)
    assert all(cleaned)
    aligned = raw.set_index(C.ITEM_ID_COL).loc[list(ids)]
    assert all(str(typ) in t for typ,t in zip(aligned.product_type_name, cleaned))
    examples = pd.DataFrame({'item_id':ids,'before':original,'after':cleaned})
    examples.to_csv(out/'texts_before_after.csv',index=False,encoding='utf-8-sig')
    old = np.load(C.ART_DIR/'emb_clip.npz',allow_pickle=True)
    print('embedding keys:', old.files, flush=True)
    assert np.array_equal(old['ids'].astype(str),ids)
    old_txt = old['txt'].astype('float32') if 'txt' in old else old['txt_emb'].astype('float32')
    old_metrics = neighbor_quality(old_txt, ids, k=10)
    print('week1 stored:',old_metrics,flush=True)
    model_name='openai/clip-vit-base-patch32'
    enc=ClipEncoder(model_name)
    assert not enc.model.training

    def encode(texts,seed):
        C.SEED=seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        vec=[]
        for start in range(0,len(texts),64):
            vec.append(enc.texts(texts[start:start+64]))
            if start%320==0: print(f'seed={seed} {start+len(texts[start:start+64])}/{len(texts)}',flush=True)
        return l2norm(np.concatenate(vec))

    rows=[];clean0=None
    for name,texts,seeds in [('before',original,[42]),('after',cleaned,[42,43,44])]:
        for seed in seeds:
            t0=time.time();X=encode(texts,seed)
            m=neighbor_quality(X,ids,k=10)
            row=dict(condition=name,seed=seed,**m)
            if name=='before':
                row['max_abs_diff_week1']=float(np.max(np.abs(X-old_txt)))
            else:
                if clean0 is None: clean0=X.copy()
                row['max_abs_diff_seed42']=float(np.max(np.abs(X-clean0)))
            rows.append(row)
            np.save(out/f'{name}_seed{seed}.npy',X)
            print(json.dumps(row,ensure_ascii=False),f'elapsed={time.time()-t0:.1f}s',flush=True)
    stats=dict(n=len(ids),k=10,model=model_name,device=enc.dev,
               colour_words=colours,removed_colours=sum(len(colour_re.findall(t)) for t in original),
               removed_collections=sum(len(collection_re.findall(t)) for t in original),
               remaining_colours=sum(bool(colour_re.search(t)) for t in cleaned),
               remaining_collections=sum(bool(collection_re.search(t)) for t in cleaned),
               unique_texts_before=len(set(original)),unique_texts_after=len(set(cleaned)),
               python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
               week1_stored=old_metrics,results=rows,
               items_sha256=hashlib.sha256(C.ITEMS.read_bytes()).hexdigest(),
               evaluation='search.quality.neighbor_quality; k=10; all items; self excluded',
               seeds_note='Fixed data, pretrained eval-mode encoder; seeds do not regenerate data.')
    (out/'results.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(rows).to_csv(out/'results.csv',index=False,encoding='utf-8-sig')
    print('SAVED',out,flush=True)


if __name__=='__main__':
    main()
