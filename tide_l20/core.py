"""Public reconstruction: shared-input trainers for TIDE's three-branch ablation.
Execution order was matched to the author's forward; revalidate before claiming results.
"""
from __future__ import annotations
import contextlib
import copy
import csv
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import zipfile
import numpy as np
from PIL import Image

VARIANTS = {'baseline': (False, False), 'ils': (True, False),
            'tan': (False, True), 'full': (True, True)}
PALETTE = np.array([[0,0,0],[0,0,255],[0,255,0],[0,255,255],
                    [255,0,0],[255,0,255],[255,255,0],[255,255,255]], dtype=np.uint8)
SOURCES = {
    'code': 'd0cba53604b3dd9e16e4f81ce24d7f4be3ba0d4e',
    'annotations': 'e4dcdcc9c3475b548330d196ba92a232b3881c29',
    'uiis': '44ca5db46599f14faf8e57643014664435823738',
    'pixart': '50f702106901db6d0f8b67eb88e814c56ded2692',
}
def write_json(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8');os.replace(temp,path)

def filehash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for x in iter(lambda:f.read(4194304),b''):h.update(x)
    return h.hexdigest()

def download(url, target):
    import requests
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    if target.is_file():return
    part=target.with_suffix(target.suffix+'.part')
    with requests.get(url,stream=True,timeout=(30,180)) as r:
        r.raise_for_status()
        with part.open('wb') as f:
            for chunk in r.iter_content(8*1024*1024):f.write(chunk)
    os.replace(part,target)

def normalized(record, resolution, dataset=None):
    """Return C,H,W float32 arrays, keeping image-level crop coordinates common to all modalities."""
    if not resolution%16:raise ValueError(resolution)
    im=Image.open(record['image']).convert('RGB');ds=np.asarray(Image.open(record['mask']),dtype=np.uint8)
    d=np.load(record['depth'],allow_pickle=False).astype(np.float32)
    if d.ndim!=2 or im.size!=ds.shape[::-1] or d.shape!=ds.shape or not np.isfinite(d).all():raise ValueError('Mismatched triplet')
    ids=PALETTE if dataset=='USIS10K' else np.array([[0,0,0],[0,255,0],[255,0,0],[0,0,255],[0,255,255],[255,255,0],[255,0,255],[255,255,255]],dtype=np.uint8)
    if int(ds.max())>=len(ids):raise ValueError('Out-of-range class ID')
    lo,hi=d.min(),d.max()
    if not hi>lo:raise ValueError('Flat depth map')
    gray=Image.fromarray((d-lo)/(hi-lo));w,h=im.size;scale=resolution/min(w,h)
    size=tuple(round(n*scale) for n in (w,h));ww,hh=size
    def crop(x,kind):
        x1=x.resize(size,kind);x=x1;ww,hh=size
        left=round((ww-resolution)/2);top=round((hh-resolution)/2);return np.asarray(x.crop((left,top,left+resolution,top+resolution)))
    rgb=crop(im,Image.Resampling.BILINEAR).astype('float32')/127.5-1
    z=crop(gray,Image.Resampling.NEAREST).astype('float32')*2-1
    mask=crop(Image.fromarray(ids[ds]),Image.Resampling.NEAREST).astype('float32')/127.5-1
    return {'image':rgb.transpose(2,0,1),'depth':np.repeat(z[None],3,0),'mask':mask.transpose(2,0,1)}

def unpack_zip_member(archive,path,target):
    import struct,zlib,binascii
    info=archive.getinfo(path);fp=archive.fp;fp.seek(info.header_offset);b=fp.read(30)
    assert b[:4]==b'PK\x03\x04';n,e=struct.unpack_from('<HH',b,26);start=fp.tell()+n+e;fp.seek(start);data=fp.read(info.compress_size)
    data=zlib.decompress(data,-15) if info.compress_type==8 else data
    if len(data)!=info.file_size or binascii.crc32(data)!=info.CRC:raise ValueError('CRC mismatch '+path)
    Path(target).write_bytes(data)

def get_scene(rows,item,dataset,data):
    """Resolve using exact basename: don't fall back to unmatched photo or source val."""
    n=item['image'];stem=Path(item['conditioning_image']).stem
    if n in {f.name for f in sorted((Path(data)/'uiis').glob('*.jpg'))}:
        p=f'{data}/uiis/{n}'
    elif dataset=='USIS10K' and n.startswith(('train_','test_')) or dataset=='SUIM' and n not in ('',) and not n.startswith(('train_','test_')):
        z=Path(data)/(dataset+'.zip')
        with zipfile.ZipFile(z) as arc:
            matches=[name for name in arc.namelist() if name.endswith('/'+n) and (dataset!='USIS10K' or '/val/' not in name)]
            if len(matches)!=1:raise ValueError(f'Photo ambiguous/missing: {n}')
            dest=Path(data)/'photos'/dataset/n;dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():unpack_zip_member(arc,matches[0],dest)
            p=dest
    else:raise ValueError('Unexpected file '+n)
    return Path(data)/('images/'+stem+'.jpg'),p

def pair_manifest(rows,data):
    return [get_scene(rows,i,('USIS10K' if i['image'].startswith(('train_','test_')) else 'UIIS' if i['image'].startswith(('L_','XL_','XXL_')) else 'SUIM'),data) for i in rows]

def seed_everything(seed,torch=None):
    random.seed(seed);np.random.seed(seed)
    if torch:
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def decode_arrays(call,e):
    with torch_inference():
        return call(e)

def torch_inference():
    import torch
    return torch.inference_mode()

def adamw(torch,params,lr):
    return torch.optim.AdamW(params,lr=lr,weight_decay=0.01,foreach=True)

def scaler(torch):
    if hasattr(torch.amp,'GradScaler'):return torch.amp.GradScaler('cuda',init_scale=256)
    return torch.cuda.amp.GradScaler(init_scale=256)

def lr_at(step,total,peak=1e-4,warmup=500):
    return peak*min((step+1)/warmup,(total-step)/(total-warmup))
