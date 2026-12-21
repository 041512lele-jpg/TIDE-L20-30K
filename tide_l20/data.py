"""Data integrity and lazy downloading for the 30K training. No giant weights in repo."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import io,json,zipfile,hashlib
from .core import SOURCES,download,filehash,write_json
import numpy as np
from PIL import Image

def parse_records(archive,data,root):
    with zipfile.ZipFile(archive) as z:
        rows=[json.loads(x) for x in z.read('Training_TIDE_Data/UWDense.json').decode('utf-8-sig').splitlines() if x]
    names=[r['image'] for r in rows]
    if len(rows)!=14573 or len(set(names))!=14573 or any('/' in k or '\\' in k for k in names):raise ValueError('Official record list differs; refuse silent substitution')
    for r in rows:
        if r['image']!=r['conditioning_image']:raise ValueError('Mismatched conditioning filename')
    hashes={}
    uiis=Path(data)/'uiis';uiis.mkdir(parents=True,exist_ok=True)
    # The unzipped source names are deterministic; compute per-member hash from ZIP itself.
    for ds in ('SUIM','USIS10K'):
        with zipfile.ZipFile(Path(data)/(ds+'.zip')) as z:
            for info in z.infolist():
                n=Path(info.filename).name
                if n in names and (ds!='USIS10K' or '/val/' not in info.filename):hashes[ds+'/'+n]=info.CRC
    write_json(Path(root)/'record_count.json',{'records':len(rows),'crc_index':hashes,'source_commit':SOURCES})
    return rows

def extract_dataset(ds,archive_dir,out):
    Path(out).mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(Path(archive_dir)/(ds+'.zip')) as z:
        for f in z.infolist():
            if not f.filename.lower().endswith(('.jpg','.jpeg','.png')):continue
            name=Path(f.filename).name
            if ds=='USIS10K' and '/val/' in f.filename:continue
            if ds=='UIIS' and '/val/' in f.filename:continue
            dst=Path(out)/ds/name
            if dst.exists() and filehash(dst)==hashlib.sha256(z.read(f)).hexdigest():continue
            dst.parent.mkdir(parents=True,exist_ok=True)
            with z.open(f) as src,dst.open('wb') as w:import shutil;shutil.copyfileobj(src,w)

def cache_text(tok,enc,texts,device):
    import torch
    out={}
    batches=tok(texts,truncation=True,max_length=120,padding='longest',return_tensors='pt')
    with torch.inference_mode():
        for j in range(0,len(texts),24):
            inp={k:v[j:j+24].to(device) for k,v in batches.items()}
            out[j]=enc(**inp)[0].half().cpu()
    return out

def dl_model(save_dir,revision,cache=None):
    from huggingface_hub import snapshot_download
    return snapshot_download('PixArt-alpha/PixArt-XL-2-512x512',revision=revision,local_dir=str(save_dir),local_dir_use_symlinks=False,cache_dir=cache,allow_patterns=['model_index.json','scheduler/*','tokenizer/*','text_encoder/config.json','text_encoder/*fp16*','transformer/config.json','transformer/diffusion_pytorch_model.safetensors','vae/config.json','vae/*fp16*'])

def verify_asset(path):
    expected='7b7693298fa9d267155741d871b857c02d652e532248644236b714d6a9559dfd'
    if filehash(Path(path)/'vae/diffusion_pytorch_model.fp16.safetensors')!=expected:raise ValueError('Vae checksum mismatch')

def preva(size=512):return {'image':[4,size//8,size//8],'depth':[4,size//8,size//8],'mask':[4,size//8,size//8]}
