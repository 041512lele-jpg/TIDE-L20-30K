"""Single-prompt prototype for the L20 checkpoints. Complements the official reference."""
from __future__ import annotations
from pathlib import Path
import json
import time
import numpy as np
from .core import filehash, VARIANTS, write_json
import torch
from transformers import T5Tokenizer, T5EncoderModel
from diffusers import DPMSolverMultistepScheduler, AutoencoderKL
from .model import build
from .engine import get_model, paths_for

@torch.inference_mode()
def sample(cfg,root,ckpt=None,prompt=None,seed=None,steps=None,guidance=None,output=None,assets=None):
    target_out=Path(output or (paths_for(cfg,root)['run']/'samples'/'prototype'));target_out.mkdir(parents=True,exist_ok=True)
    a=get_model(cfg,root,'cuda');pix=a['pixart'];dev=torch.device('cuda');m=build(cfg,a,torch,dev)
    if ckpt:
        state=torch.load(str(ckpt),map_location='cpu',weights_only=False);assert state['env']['group']==cfg['group'];m.load_state_dict(state['model'])
    m.eval();tok=T5Tokenizer.from_pretrained(pix+'/tokenizer',local_files_only=True,legacy=True);enc=T5EncoderModel.from_pretrained(pix+'/text_encoder',variant='fp16',torch_dtype=torch.bfloat16,local_files_only=True,low_cpu_mem_usage=True).cuda().eval()
    prompt=prompt or cfg.get('demo_prompt','A coral reef with some fish swimming around it');input_text=['',prompt];tokens=tok(input_text,padding='longest',return_tensors='pt',truncation=True,max_length=120).cuda()
    with torch.inference_mode():
        emb=enc(**tokens)[0].half()
        sol=[DPMSolverMultistepScheduler.from_pretrained(pix+'/scheduler',local_files_only=True) for _ in range(3)]
        for s in sol:s.set_timesteps(steps or cfg.get('sample_steps',20),device=dev)
        ss=seed if seed is not None else cfg.get('sample_seed',50);g=torch.Generator(device=dev).manual_seed(ss)
        lat=[torch.randn((1,4,512//8,512//8),device=dev,dtype=torch.float16,generator=g)*s.init_noise_sigma for s in sol]
        for i,ts in enumerate(sol[0].timesteps):
            x=[s.scale_model_input(torch.cat([z,z]),ts) for s,z in zip(sol,lat)]
            ps=[x.chunk(2)[0]+(guidance if guidance is not None else cfg.get('guidance_scale',2.0))*(x.chunk(2)[1]-x.chunk(2)[0]) for x in m(*x,encoder_hidden_states=torch.cat([emb[:1],emb[1:]]),encoder_attention_mask=tokens.attention_mask, timestep=ts.expand(2),added_cond_kwargs={'resolution':None,'aspect_ratio':None},return_dict=False)]
            lat=[s.step(p,ts,z,return_dict=False)[0] for s,p,z in zip(sol,ps,lat)]
        del enc
        vae=AutoencoderKL.from_pretrained(pix+'/vae',variant='fp16',torch_dtype=torch.float16,local_files_only=True).cuda().eval();x=vae.decode(torch.cat(lat)/vae.config.scaling_factor).sample.float();assert torch.isfinite(x).all()
        from PIL import Image
        from .core import PALETTE,write_json
        rgb,depth,mask=(x/2+.5).clamp(0,1).permute(0,2,3,1).cpu().numpy();depth=depth.mean(-1)
        ids=np.argmin(((mask[:,:,None,:]*255-PALETTE.astype('float32'))**2).sum(-1),axis=-1).astype('uint8')
        for name,aa in [('rgb.png',rgb),('depth.png',depth),('mask-ids.png',ids)]:Image.fromarray(np.uint8(255*aa)).save(target_out/name)
        Image.fromarray(PALETTE[ids]).save(target_out/'mask-palette.png');np.save(target_out/'depth.npy',depth)
        write_json(target_out/'sample.json',{'prompt':prompt,'seed':ss,'steps':steps or cfg.get('sample_steps',20),'cfg':guidance if guidance is not None else cfg.get('guidance_scale',2.0),'scope':'nearest-palette, no DenseCRF, relative depth; revalidate mapping to exported adapters'})
        return target_out
