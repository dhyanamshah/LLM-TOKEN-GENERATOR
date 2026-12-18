import numpy as np, golden as G
P = G.load(); ids,tg = G.eval_windows(160)
cfg0 = G.Cfg(); Q0 = G.prepare(P,cfg0)
b = G.nll_per_window(Q0,cfg0,ids,tg); print('fp32 val bpc %.4f (n=%d windows)'%(b.mean(),len(b)))
for name,cfg in (('fp32',G.Cfg()),('mxint4/kv-mxint4/a8',G.Cfg('mxint4',32,'mxint4','mxint4',8,True))):
    Q = G.prepare(P,cfg); full = G.fwd_full(Q,cfg,ids[:3]); dec = G.Decoder(Q,cfg); worst=0
    for w in range(3):
        dec.reset()
        for t in range(40): worst=max(worst,np.abs(dec.step(ids[w,t])-full[w,t]).max())
    print(f'{name}: max |decoder - full-pass| over 120 steps = {worst:.2e}')
