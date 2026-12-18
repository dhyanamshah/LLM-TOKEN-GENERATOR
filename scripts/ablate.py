import sys, os, csv, time, numpy as np, golden as G
from quant import quant_lastaxis
P = G.load(); ids,tg = G.eval_windows(160)
base_f = 'results/base.npy'
if not os.path.exists(base_f):
    c=G.Cfg(); np.save(base_f, G.nll_per_window(G.prepare(P,c),c,ids,tg))
base = np.load(base_f)
def kvbits(fmt,kb):
    return 32.0 if fmt=='fp32' else quant_lastaxis(np.ones((1,G.HD),np.float32),fmt,kb)[1]
W_FMTS = ['int8_fp16','mxint8','int4_fp16','mxint4','mxint4_opt','mxfp4','mxfp4_opt','mxint3_opt']
CONFIGS = {}
CONFIGS['A_baseline'] = [('fp32',G.Cfg())] + [('fp32+A8',G.Cfg(a8=True))]
CONFIGS['B_wformat'] = [(f'W={f}/B32',G.Cfg(f,32)) for f in W_FMTS]
CONFIGS['C_blocksize'] = [(f'W={f}/B{b}',G.Cfg(f,b)) for f in ('mxint4_opt','mxfp4_opt','int4_fp16') for b in (8,16,96)]
KV = ['mxint8','mxint4_opt','mxfp4_opt']
CONFIGS['D_kv'] = ([(f'KV K={k},V={v}/B{kb}',G.Cfg(kv_k=k,kv_v=v,kb=kb)) for kb in (8,24) for k,v in
                    [('mxint8','mxint8'),('mxint4_opt','mxint8'),('mxint8','mxint4_opt'),('mxint4_opt','mxint4_opt'),('mxfp4_opt','mxfp4_opt'),('mxfp4_opt','mxint4_opt')]])
CONFIGS['E_composite'] = [
  ('W=mxint4_opt/B32+KV=mxint8/B8+A8',G.Cfg('mxint4_opt',32,'mxint8','mxint8',8,True)),
  ('W=mxint4_opt/B32+KV=k8v4/B8+A8',G.Cfg('mxint4_opt',32,'mxint8','mxint4_opt',8,True)),
  ('W=mxint4_opt/B32+KV=mxint4_opt/B8+A8',G.Cfg('mxint4_opt',32,'mxint4_opt','mxint4_opt',8,True)),
  ('W=mxfp4_opt/B32+KV=mxfp4_opt/B8+A8',G.Cfg('mxfp4_opt',32,'mxfp4_opt','mxfp4_opt',8,True)),
  ('W=mxint8/B32+KV=mxint8/B8+A8',G.Cfg('mxint8',32,'mxint8','mxint8',8,True))]
out='results/ablation.csv'; done=set()
if os.path.exists(out): done={r['name'] for r in csv.DictReader(open(out))}
new = not os.path.exists(out); f=open(out,'a',newline=''); w=csv.writer(f)
if new: w.writerow('group name w_bits_per_param k_bits v_bits bpc delta_bpc se_delta'.split())
for grp in sys.argv[1:]:
    for name,cfg in CONFIGS[grp]:
        if name in done: continue
        t=time.time(); Q=G.prepare(P,cfg); b=G.nll_per_window(Q,cfg,ids,tg); d=b-base
        w.writerow([grp,name,round(Q['bits']/Q['n'],3),kvbits(cfg.kv_k,cfg.kb),kvbits(cfg.kv_v,cfg.kb),round(b.mean(),4),round(d.mean(),4),round(d.std(ddof=1)/np.sqrt(len(d)),4)]); f.flush()
        print(f'{name:42s} bits/w {Q["bits"]/Q["n"]:5.2f}  bpc {b.mean():.4f}  d {d.mean():+.4f} ±{d.std(ddof=1)/np.sqrt(len(d)):.4f}  {time.time()-t:.0f}s',flush=True)
