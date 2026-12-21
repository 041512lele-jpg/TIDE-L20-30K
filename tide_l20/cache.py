"""Cache exact paired inputs. Only this module holds pretrained encoders in GPU memory."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
import torch
import numpy as np
from PIL import Image
from .core import SOURCES, download, filehash, normalized, write_json, PALETTE

UIIS_RGB = 'https://huggingface.co/datasets/LiamLian0727/UIIS/resolve/{sha}/train/{fn}'
USIS = 'https://huggingface.co/datasets/LiamLian0727/USIS10K/resolve/main/USIS10K.zip'
SUIM = 'https://huggingface.co/datasets/SatwikKambham/suim/resolve/main/SUIM.zip'

def unpack_zips(cfg,data):
    """Photo basename -> extracted member; leave source-val archive members unused."""
    data=Path(data);needed=set()
    for g in ('baseline','ils','tan','full'):
        m=json.loads((Path(cfg['data'])/g/'manifest.json').read_text(encoding='utf8'))['records'];needed.update(m)
    for name,fn in (('SUIM','SUIM.zip'),('USIS10K','USIS10K.zip')):
        z=zipfile.ZipFile(data/fn)
        for item in z.infolist():
            basename=Path(item.filename).name
            if basename not in needed or not basename.lower().endswith(('.jpg','.jpeg','.png')):continue
            if '/val/' in item.filename:raise ValueError('Photo from excluded val split: '+basename)
            dst=data/'images_from_archives'/name/basename;dst.parent.mkdir(parents=True,exist_ok=True)
            if dst.exists():continue
            with z.open(item) as src,dst.open('wb') as out:shutil.copyfileobj(src,out)
        z.close()

def read_data(cfg):
    root=Path(cfg['data']);base=Path(cfg['data'])/'uiis'
    annotation=Path(cfg['annotations']);assert annotation.exists()
    with zipfile.ZipFile(annotation) as z:
        rows=[json.loads(line) for line in z.read('Training_TIDE_Data/UWDense.json').decode('utf-8-sig').splitlines() if line]
    assert len(rows)==cfg['train_samples']==14573
    return rows,root,z

def make_manifest(rows,data,out):
    data=Path(data);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    recs=[]
    for i,row in enumerate(rows):
        n=row['image'];stem=Path(n).stem
        if n.startswith(('L_','XL_','XXL_')):p=data/'uiis'/n
        elif n.startswith(('train_','test_')):p=data/'images_from_archives'/'USIS10K'/n
        elif n.startswith(('d_r_','f_r_','n_l_','w_r_')):p=data/'images_from_archives'/'SUIM'/n
        else:raise ValueError('Unmatched image '+n)
        r={'id':stem,'text':row['text'],'split':'train','image':str(p),'depth':str(data/'depth'/n),'mask':str(data/'mask'/n)};recs.append(r)
    write_json(out/'manifest.json',{'records':recs,'sources':SOURCES})

def populate_cache(cfg,root):
    """One record each, keep raw image and masks. Two staged passes releases T5 then VAE."""
    from transformers import T5EncoderModel,T5Tokenizer
    from diffusers import AutoencoderKL
    p=Path(cfg['assets'])/'pixart';d=Path(cfg['data']);c=Path(cfg['cache']);c.mkdir(parents=True,exist_ok=True);dev=torch.device('cuda')
    rows=[];text_names=[]
    for g in ('baseline','ils','tan','full'):
        manifest=json.loads((d/g/'manifest.json').read_text(encoding='utf8'))['records'];assert len(manifest)==14573
        assert rows==[] or [x['text'] for x in manifest]==[x['text'] for x in rows]
        rows=manifest
    prompts=list(dict.fromkeys(x['text'] for x in rows))+['']
    tok=T5Tokenizer.from_pretrained(str(p/'tokenizer'),local_files_only=True)
    enc=T5EncoderModel.from_pretrained(str(p/'text_encoder'),variant='fp16',torch_dtype=torch.float16,low_cpu_mem_usage=True,local_files_only=True).to(dev).eval()
    cache={};B=24
    with torch.inference_mode():
        for j in range(0,len(prompts),B):
            batch=prompts[j:j+B];tokens=tok(batch,truncation=True,max_length=120,padding='longest',return_tensors='pt').to(dev)
            array=enc(**tokens)[0].half().cpu();mask=tokens.attention_mask.cpu()
            for i,t in enumerate(batch):cache[t]=(array[i],mask[i],tokens.input_ids[i].cpu(),sum(mask[i].tolist()))
    del enc,tok;torch.cuda.empty_cache()
    torch.save({'texts':prompts,'index':{t:i for i,t in enumerate(prompts)}},(c/'text_index.pt'))
    torch.save(cache,c/'text.pt')
    vae=AutoencoderKL.from_pretrained(str(p/'vae'),variant='fp16',torch_dtype=torch.float16,low_cpu_mem_usage=True,local_files_only=True).to(dev).eval()
    with torch.inference_mode():
        for j,r in enumerate(rows):
            fp=Path(cfg['cache'])/f'vae-{j:05d}.pt'
            if fp.exists():continue
            raw=normalized({k:r[k] for k in ('image','mask','depth')},cfg['resolution'],('USIS10K' if r['image'].find('/USIS10K/')!=-1 else None))
            encoded={};x=torch.from_numpy(np.stack([raw[k] for k in ('image','depth','mask')])).unsqueeze(1).to(dev)
            for k,v in zip(('image','depth','mask'),vae.encode(x).latent_dist):
                encoded[k+'_mean']=v.mean.cpu().half()*vae.config.scaling_factor;encoded[k+'_std']=v.std.cpu().half()*vae.config.scaling_factor
            encoded.update(text=r['text'],image=r['image'],split=r['split']);torch.save(encoded,fp)
        torch.save([torch.load(c/f'vae-{j:05d}.pt',map_location='cpu',weights_only=False) for j in range(len(rows))],c/'vae-index.pt')
    return c
