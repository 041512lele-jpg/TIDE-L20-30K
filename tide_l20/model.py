"""Adapters around the frozen *installed* upstream TIDE transformer API.

The fork in vendor/official is only for reference; training imports the official module
installed from requirements.txt. Its freeze/train and three mask branches are unchanged.
"""
from __future__ import annotations
import copy
import json
from pathlib import Path
from .core import VARIANTS

def build(cfg, assets, torch, device):
    from peft import LoraConfig, get_peft_model
    from tide.pipeline.tide_transformer import (PixArtSpecialAttnTransformerModel, MiniTransformerModel, TIDE_TANs, TIDETransformerModel)
    seed=cfg['seed'];torch.manual_seed(seed)
    pix=assets['pixart'];mini=assets['mini']
    im=PixArtSpecialAttnTransformerModel.from_pretrained(pix,subfolder='transformer',torch_dtype=torch.float16,local_files_only=True).requires_grad_(False)
    small=MiniTransformerModel.load_config(mini);dep=MiniTransformerModel.from_config(small)
    dep.load_state_dict(torch.load(Path(mini)/'diffusion_pytorch_model.pth',map_location='cpu',weights_only=True));dep=dep.half();dep.requires_grad_(False);mask=copy.deepcopy(dep)
    common=['to_out.0','proj_in','proj_out','ff.net.0.proj','ff.net.2','proj','linear','linear_1','linear_2']
    targets=['attn1.to_q','attn1.to_k','attn1.to_v','attn2.to_q','attn2.to_k','attn2.to_v']+common
    image=get_peft_model(im,LoraConfig(r=32,init_lora_weights='gaussian',target_modules=['to_k','to_q','to_v']+common))
    dep=get_peft_model(dep,LoraConfig(r=64,init_lora_weights='gaussian',target_modules=targets))
    mask=get_peft_model(mask,LoraConfig(r=64,init_lora_weights='gaussian',target_modules=targets))
    tan=TIDE_TANs(num_layers=10,time_adaptive=True)
    m=TIDETransformerModel(image,dep,mask,tan,training=True)
    ils, tf=VARIANTS[cfg['group']];assert (cfg['ils'],cfg['tan'])==(ils,tf)
    _apply_switches(m,ils,tf,torch)
    m.common_initialization=hash_common(m,ils,image,dep,mask)
    return m.to(device)

def hash_common(m,ils,image,dep,mask):
    import hashlib
    h=hashlib.sha256()
    for k,p in m.named_parameters():
        if p.requires_grad and not k.startswith('featctrol_modules.') and not (not ils and ('.attn2.to_q.' in k or '.attn2.to_k.' in k)):
            h.update(k.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def _apply_switches(m,ils,tan,torch):
    # Shared M makes auxiliary cross-Q/K unused. Detach their LoRA from optimizer group,
    # since the shared attention processor does not execute a separate QK path.
    for branch in (m.transformer_depth,m.transformer_mask):
        for block in branch.transformer_blocks:
            for name in ('to_q','to_k'):
                if ils: setattr(block.attn2,name,getattr(block.attn2,name).get_base_layer().requires_grad_(False))
                else:
                    def bypass(q,args,kwargs):
                        kw=dict(kwargs);kw['cross_attn_map']=None;return args,kw
                    block.register_forward_pre_hook(bypass,with_kwargs=True)
        if ils:branch.peft_config['default'].target_modules=set(branch.peft_config['default'].target_modules)-{'attn2.to_q','attn2.to_k'}
    if not tan:
        class Bypass(torch.nn.Module):
            def forward(self,x,*args):return x
        for name in ['D2M_tan_blocks','M2D_tan_blocks','DM2I_joint_tan_blocks']:
            setattr(m.featctrol_modules,name,torch.nn.ModuleList([Bypass() for _ in getattr(m.featctrol_modules,name)]))
    return m

def checkpoint_blocks(m,torch):
    """Forward checkpoint only for blocks with grad enabled; original TAN internals unchanged."""
    from tide.pipeline.transformer_blocks import BasicTransformerTIDEBlock
    from torch.utils.checkpoint import checkpoint
    for block in m.modules():
        if not isinstance(block,BasicTransformerTIDEBlock):continue
        def wrap(orig):
            def forward(*args,**kwargs):
                return checkpoint(orig,*args,use_reentrant=False,**kwargs) if torch.is_grad_enabled() else orig(*args,**kwargs)
            return forward
        block.forward=wrap(block.forward)
    return m

def inference_result(m,latents,text,mask,time,torch):
    with torch.autocast('cuda',dtype=torch.float16,enabled=latents[0].is_cuda):
        out=m(*latents,encoder_hidden_states=text,encoder_attention_mask=mask,timestep=time,added_cond_kwargs={'resolution':None,'aspect_ratio':None},return_dict=False)
    return [x.chunk(2,dim=1)[0] for x in out]
