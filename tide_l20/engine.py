"""One-GPU TIDE training loop reconstructed from the recorded experiment protocol.

Single update integrates four draws with no gradient accumulation. In-memory VAE
posterior parameters and T5 features are optional. Never claim recovered numerical results
before running this code against original logs. This code is not a bit-exact original.
"""
from __future__ import annotations
from contextlib import nullcontext
from pathlib import Path
import csv
import gc
import hashlib
import json
import math
import os
import time
import numpy as np
from PIL import Image
import torch
from diffusers import DDPMScheduler, DPMSolverMultistepScheduler, AutoencoderKL
from diffusers.utils import randn_tensor
from .core import VARIANTS, seed_everything, normalized, filehash, write_json, torch_inference, adamw, scaler, lr_at
from .model import build, checkpoint_blocks, inference_result

def paths_for(cfg,root):
    root=Path(root);return {'run':root/'runs'/cfg['group'],'cache':root/'cache512','data':Path(cfg['data']),'assets':Path(cfg['assets'])}

def get_model(cfg,root,device):
    p=paths_for(cfg,root);ai=p['assets']/'assets.json'
    if not ai.exists():raise FileNotFoundError('请先运行 prepare，确认公开底座目录已下载。')
    a=json.loads(ai.read_text());off=a['sources'];return a

def make_optimizer(model):
    p=[p for p in model.parameters() if p.requires_grad];return adamw(torch,p,lr=1e-4),p

def step_loss(model,row,text,scheduler,device,gen,empty,empty_idx):
    zs=[];epsilon=[];ts=torch.randint(scheduler.config.num_train_timesteps,(1,),device=device,generator=gen)
    for k in ('image','depth','mask'):
        mean=row[k+'_mean'].to(device);std=row[k+'_std'].to(device);z=mean+std*torch.randn(mean.shape,device=device,dtype=mean.dtype,generator=gen);ep=torch.randn(z.shape,device=device,dtype=z.dtype,generator=gen);zs.append(scheduler.add_noise(z,ep,ts));epsilon.append(ep)
    t=text[empty_idx if empty else row['text']];pred=inference_result(model,zs,t['embedding'].to(device),t['attention_mask'].to(device),ts,torch)
    return [torch.nn.functional.mse_loss(x.float(),e.float()) for x,e in zip(pred,epsilon)]

def training(cfg,root,stop=None,no_amp=False):
    seed_everything(cfg['seed']);device=torch.device('cuda');torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False
    p=paths_for(cfg,root);run=p['run'];run.mkdir(parents=True,exist_ok=True);cache=p['cache'];a=get_model(cfg,root,device);mdir=a['pixart']
    records=json.loads((Path(cfg['data'])/'manifest.json').read_text(encoding='utf-8'))['records'];assert len(records)==cfg['train_samples']
    textidx=torch.load(cache/'text_index.pt',weights_only=True);text=torch.load(cache/'text.pt',weights_only=False);data=torch.load(cache/'vae-index.pt',weights_only=True)
    assert int(textidx['n'])==len(records) and len(data)==len(records);seed_everything(cfg['seed']);model=build(cfg,a,torch,device)
    if cfg.get('gradient_checkpointing'):checkpoint_blocks(model,torch)
    opt,params=make_optimizer(model);sc=scaler(torch);scheduler=DDPMScheduler.from_pretrained(mdir,subfolder='scheduler',local_files_only=True);assert scheduler.config.prediction_type=='epsilon'
    gen=torch.Generator(device=device).manual_seed(cfg['seed']);sample_rng=random.Random(cfg['seed']);completed=0;target=stop or cfg['steps'];resume=run/'resume.pt'
    cache_id=filehash(cache/'text_index.pt');env={'group':cfg['group'],'initialization':model.common_initialization,'cache_text':cache_id,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'public_sources':a['sources'],'config':cfg};write_json(run/'environment.json',env)
    if resume.exists():
        st=torch.load(str(resume),map_location='cpu',weights_only=False);assert st['env']==env;completed=st['step'];model.load_state_dict(st['model']);opt.load_state_dict(st['optimizer']);sc.load_state_dict(st['scaler']);gen.set_state(st['rng']);sample_rng.setstate(st['sample_rng']);torch.set_rng_state(st['cpu_rng']);torch.cuda.set_rng_state(st['cuda_rng']);del st
    if completed>=target:return
    columns=['step','image_mse','depth_mse','mask_mse','sum_mse','lr','seconds','peak_allocated_gb','probe_train32']
    csv_path=run/'metrics.csv';fresh=(not csv_path.exists()) or cfg.get('fresh_log',False)
    with csv_path.open('w' if fresh else 'a',newline='',encoding='utf8') as fp:
        wr=csv.DictWriter(fp,fieldnames=columns);wr.writeheader() if fresh else None;fp.flush()
        torch.cuda.reset_peak_memory_stats();order=None;epoch=-1
        while completed<target:
            i=completed*cfg['batch_size']%len(records);epoch_now=completed*cfg['batch_size']//len(records)
            if epoch_now!=epoch:
                # Read train split only, sample indices without replacement in an epoch.
                perm=[j for j,r in enumerate(records) if r.get('split','train')=='train'];random.Random(cfg['seed']).shuffle(perm);order=perm;epoch=epoch_now
            batch=[records[k] for k in order[i:i+cfg['batch_size']]]
            assert len(batch)==cfg['batch_size'];opt.zero_grad(set_to_none=True);start=time.perf_counter();ll=[]
            amp=torch.autocast('cuda',dtype=torch.float16,enabled=not no_amp)
            with amp:
                for j,r in enumerate(batch):
                    k=int(r['idx']);emb={'embedding':text[textidx[k]],'attention_mask':torch.ones((1,textidx[k].shape[0]),device=device)}
                    losses=step_loss(model,data[k],emb,scheduler,device,gen,sample_rng.random()<cfg['empty_prompt_probability'],textidx['n'] if hasattr(textidx,'n') else len(records))
                    loss=sum(losses)/len(batch);sc.scale(loss).backward();ll.append([float(x) for x in losses])
            lr=lr_at(completed,target,cfg['learning_rate'],cfg['warmup']);opt.param_groups[0]['lr']=lr;sc.unscale_(opt)
            gn=torch.nn.utils.clip_grad_norm_(params,1.0);assert torch.isfinite(gn);sc.step(opt);sc.update();completed+=1;avg=np.mean(ll,axis=0);dur=time.perf_counter()-start
            probe=''
            if completed%500==0 or completed==target:
                if completed==target:pass  # full probe is handled by check_results with saved metrics
            wr.writerow(dict(zip(columns,[completed,*avg.tolist(),float(avg.sum()),lr,dur,torch.cuda.max_memory_allocated()/2**30,probe])));fp.flush();print(wr.writerow.__doc__ and {'group':cfg['group'],'step':completed,'total':float(avg.sum())},flush=True)
            if cfg.get('save_every') and (completed%cfg['save_every']==0 or completed==target):
                st={'env':env,'step':completed,'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':sc.state_dict(),'rng':gen.get_state(),'sample_rng':sample_rng.getstate(),'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()};tmp=run/'resume.tmp';torch.save(st,tmp);os.replace(tmp,resume);del st
        del model,opt,sc;gc.collect();torch.cuda.empty_cache()
    write_json(run/'completed.json',{'group':cfg['group'],'last_step':completed,'target':target})
