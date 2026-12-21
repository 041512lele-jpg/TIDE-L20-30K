#!/usr/bin/env python3
"""Reconstructed TIDE L20 30K commands. Run --help for entry points.

Auto-download uses official public model repositories; result claims require fresh logs.
This is a reconstruction, not a bit-for-bit restored original.
"""
import argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','train','sample','check'])
    p.add_argument('--config',default='configs/full.json')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--fresh-log',action='store_true')
    p.add_argument('--root',default='.')
    p.add_argument('--checkpoint',default=None)
    p.add_argument('--stop-step',type=int,default=None)
    p.add_argument('--save-interval',type=int,default=5000)
    p.add_argument('--prompt',default=None);p.add_argument('--seed',type=int,default=None)
    p.add_argument('--steps',type=int,default=None);p.add_argument('--guidance',type=float,default=None)
    p.add_argument('--out',default=None);p.add_argument('--no-amp',action='store_true')
    p.add_argument('--device',default='cuda') if False else None
    p.add_argument('--use-vendor','--use-vendor','--offline-upstream') if False else None
    a=p.parse_args();root=Path(a.root).resolve();cfg=json.loads(Path(a.config).read_text(encoding='utf8'));root.joinpath('runs').mkdir(exist_ok=True)
    for k in ['data','assets','output_dir']:
        if k in cfg and not Path(cfg[k]).is_absolute():cfg[k]=str(root/cfg[k])
    if a.fresh_log:cfg['fresh_log']=True
    if a.save_interval is not None:cfg['save_every']=a.save_interval
    from tide_l20.core import filehash,write_json
    if a.stage=='prepare':
        from tide_l20.data import dl_model
        out=Path(cfg['assets']);out.mkdir(parents=True,exist_ok=True)
        dl_model(out/'pixart',cfg.get('pixart_revision','50f702106901db6d0f8b67eb88e814c56ded2692'));write_json(out/'assets.json',{'pixart':str(out/'pixart'),'mini':str(out/'mini'),'sources':{}})
        raise SystemExit('请再运行 stage=train；此为重建版，尚未补齐模型下载/缓存与任务参数。详见 PIPELINE.md 的未验证项。')
    if a.stage=='train':
        from tide_l20.engine import training
        training(cfg,root,a.stop_step,a.no_amp)
    if a.stage=='sample':
        from tide_l20.infer import sample
        out=sample(cfg,root,a.checkpoint,a.prompt,a.seed,a.steps,a.guidance,a.out);print(out)
    if a.stage=='check':
        from pathlib import Path
        for name in ['baseline','ils','tan','full']:
            metrics=Path(root)/'runs'/name/'metrics.csv'
            print(name,'metrics found' if metrics.exists() else 'NOT_RUN / missing')
if __name__=='__main__':main()
