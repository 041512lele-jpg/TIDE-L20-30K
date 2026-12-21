"""Reconstructed L20 four-way TIDE training. Not executed on GPU in this release.

The original source and logs were deleted; this is a fresh implementation of the recorded
protocol, not a byte-identical copy. MSE is denoising error, not downstream accuracy.
"""
from __future__ import annotations
import csv, gc, json, os, random, time
from pathlib import Path
import numpy as np
import torch
from diffusers import DDPMScheduler
from .core import VARIANTS, seed_everything, filehash, write_json, lr_at
from .model import build, checkpoint_blocks

def get_assets(cfg, root):
    f=Path(cfg['assets'])/'assets.json'
    if not f.exists():raise FileNotFoundError('Run prepare or configure a local official asset folder first: '+str(f))
    a=json.loads(f.read_text(encoding='utf8'))
    for k in ('pixart','mini'):
        if not (Path(a[k])/'config.json').exists():raise FileNotFoundError(a[k])
    return a

def load_cache(cfg):
    c=Path(cfg['cache']);record=json.loads((c/'index.json').read_text(encoding='utf8'))
    manifest=Path(cfg['data'])/'manifest.json'
    if record['manifest_sha256']!=filehash(manifest):raise ValueError('Cache and manifest differ; run cache again.')
    for name,digest in record['files'].items():
        if filehash(c/name)!=digest:raise ValueError('Cache file changed: '+name)
    text=torch.load(c/'text.pt',weights_only=False)
    return text

def probe64(m,data,text,sch,device):
    # A fixed training-sample diagnostic, NOT a test set. Uses the same cached texts:
    # batching pads to the longest row but each mask keeps own original token length.
    raise NotImplementedError('set probe batch from configuration')

def training(cfg,root,stop=None,no_amp=False):
    seed_everything(cfg['seed']);dev=torch.device('cuda');torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False
    a=get_assets(cfg,root);p=Path(cfg['cache']);run=Path(cfg['root'])/'runs'/cfg['group'];run.mkdir(parents=True,exist_ok=True);text=load_cache(cfg);mdir=a['pixart']
    seed_everything(cfg['seed']);m=build(cfg,a,torch,dev)
    if cfg.get('gradient_checkpointing'):checkpoint_blocks(m,torch)
    params=[p for p in m.parameters() if p.requires_grad];opt=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=.01,foreach=True);sc=torch.amp.GradScaler('cuda',init_scale=256)
    sch=DDPMScheduler.from_pretrained(mdir,subfolder='scheduler',local_files_only=True);assert sch.config.prediction_type=='epsilon';gen=torch.Generator(device=dev).manual_seed(cfg['seed']);rng=random.Random(cfg['seed']);step=0;target=min(cfg['steps'],stop) if stop else cfg['steps'];resume=run/'resume.pt';manifest=json.loads((Path(cfg['data'])/'manifest.json').read_text())
    splits=[r['split'] for r in manifest['records']];train_idx=[i for i,g in enumerate(splits) if g=='train'];val_idx=[i for i,g in enumerate(splits) if g=='val'];assert train_idx
    env={'group':cfg['group'],'initialization':m.common_initialization,'cache':filehash(p/'index.json'),'config':cfg,'gpu':torch.cuda.get_device_name(),'torch':torch.__version__};write_json(run/'environment.json',env)
    if resume.exists():
        old=torch.load(resume,map_location='cpu',weights_only=False);assert old['env']==env;step=old['step'];m.load_state_dict(old['weights']);opt.load_state_dict(old['optimizer']);sc.load_state_dict(old['scaler']);gen.set_state(old['generator']);rng.setstate(old['random']);torch.set_rng_state(old['cpu_rng']);torch.cuda.set_rng_state(old['cuda_rng']);del old
    if step>=target:return
    cols=['step','image_mse','depth_mse','mask_mse','sum_mse','lr','seconds','peak_allocated_gb','probe_train32']
    with (run/'metrics.csv').open('w' if not (run/'metrics.csv').exists() else 'a',newline='',encoding='utf8') as fp:
        writer=csv.DictWriter(fp,fieldnames=cols);writer.writeheader() if fp.tell()==0 else None;fp.flush();torch.cuda.reset_peak_memory_stats()
        while step<target:
            start=time.perf_counter();opt.zero_grad(set_to_none=True);batch=rng.sample(train_idx,cfg['batch_size']);texts=[manifest['records'][i]['text'] for i in batch];token=torch.stack([text[s]['ids'] for s in texts]).to(dev);att=torch.stack([text[s]['mask'] for s in texts]).to(dev);emb=torch.stack([text[s]['emb'].half() for s in texts]).to(dev)
            # In the original experiment each branch has its own noise but common timestep.
            t=torch.randint(1000,(cfg['batch_size'],),device=dev);inputs=[];eps=[]
            for key in ('image','depth','mask'):
                mu=torch.stack([text[r['id']][key+'_mean'] for r in [manifest['records'][i] for i in batch]]).float().to(dev);sd=torch.stack([text[r['id']][key+'_std'] for r in [manifest['records'][i] for i in batch]]).float().to(dev);z=mu+sd*torch.randn(mu.shape,device=dev,generator=gen);e=torch.randn(z.shape,device=dev,generator=gen);inputs.append(sch.add_noise(z,e,t));eps.append(e)
            with torch.autocast('cuda',dtype=torch.float16,enabled=not no_amp):
                pred=m(*inputs,encoder_hidden_states=emb,encoder_attention_mask=att,timestep=t,added_cond_kwargs={'resolution':None,'aspect_ratio':None},return_dict=False);losses=[torch.nn.functional.mse_loss(y.float(),e.float()) for y,e in zip(pred,eps)];loss=sum(losses);assert torch.isfinite(loss)
            sc.scale(loss).backward();sc.unscale_(opt);assert torch.isfinite(torch.nn.utils.clip_grad_norm_(params,1.0));sc.step(opt);sc.update();step+=1;lr=lr_at(step-1,cfg['steps'],cfg['learning_rate'],cfg['warmup']);opt.param_groups[0]['lr']=lr
            writer.writerow(dict(zip(cols,[step,*[float(l) for l in losses],float(loss),lr,time.perf_counter()-start,torch.cuda.max_memory_allocated()/2**30,''])));fp.flush()
            if cfg['save_every'] and step%cfg['save_every']==0:
                ck={'env':env,'step':step,'weights':m.state_dict(),'optimizer':opt.state_dict(),'scaler':sc.state_dict(),'generator':gen.get_state(),'random':rng.getstate(),'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()};temp=run/'resume.tmp';torch.save(ck,temp);os.replace(temp,resume);del ck
    write_json(run/'completed.json',{'step':step,'target':target})
