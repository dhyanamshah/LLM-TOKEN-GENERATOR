"""Analytic decode model: bytes moved per token vs context, crossover, and bandwidth-bound tokens/s by memory technology."""
import numpy as np, pandas as pd
MODELS = {  # layers, d, ffn, n_heads, n_kv_heads, head_dim, vocab, ffn_mats
 'this study (d=96, L=4, MHA)':     dict(L=4,  d=96,   ff=288,   h=4,  kvh=4, hd=24,  V=65,     mats=2),
 '1B-class (d=2048, GQA 8kv)':      dict(L=16, d=2048, ff=8192,  h=32, kvh=8, hd=64,  V=128256, mats=3),
 'Llama-3-8B-like (GQA 8kv)':       dict(L=32, d=4096, ff=14336, h=32, kvh=8, hd=128, V=128256, mats=3),
 'Llama-2-7B-like (MHA)':           dict(L=32, d=4096, ff=11008, h=32, kvh=32,hd=128, V=32000,  mats=3)}
MEM = {'DDR4-3200 x64':25.6,'LPDDR5-6400 x64':51.2,'HBM2E 1 stack':460.8,'HBM3 1 stack':819.2}   # GB/s, spec peak
FMT = {'FP16':16.0,'INT8 (8.25b)':8.25,'MXINT4 (4.25b)':4.25}
def traffic_params(m):                      # weights read per decoded token (layers + output head; embedding is a lookup)
    kvd = m['kvh']*m['hd']; per = 2*m['d']*m['d'] + 2*m['d']*kvd + m['mats']*m['d']*m['ff']
    return m['L']*per + m['V']*m['d']
def kv_per_pos(m, bits): return 2*m['L']*m['kvh']*m['hd']*bits/8   # bytes per cached position (K and V, all layers)
rows=[]
for name,m in MODELS.items():
    P = traffic_params(m)
    for wf,wb in FMT.items():
        for kf,kb in (('FP16 KV',16.0),('INT8 KV',8.25),('4-bit KV',4.5)):
            W = P*wb/8; kv = kv_per_pos(m,kb); rows.append(dict(model=name,weights=wf,kv=kf,params_M=P/1e6,weight_MB=W/1e6,kv_B_per_pos=kv,crossover_ctx=W/kv))
cross = pd.DataFrame(rows); cross.to_csv('results/crossover.csv',index=False)
rows=[]
for name,m in MODELS.items():
    P = traffic_params(m)
    for mem,bw in MEM.items():
        for wf,wb in FMT.items():
            for ctx in (512,4096,32768):
                b = P*wb/8 + ctx*kv_per_pos(m,8.25); rows.append(dict(model=name,mem=mem,weights=wf,ctx=ctx,bytes_per_token_MB=b/1e6,tok_s_bound=bw*1e9/b))
tps = pd.DataFrame(rows); tps.to_csv('results/tokens_per_s_bound.csv',index=False)
if __name__=='__main__':
    pd.set_option('display.width',200)
    print(cross[(cross.kv=='INT8 KV')].round(1).to_string(index=False))
    print(tps[(tps.ctx==4096)&(tps.weights=='MXINT4 (4.25b)')&(tps.model.str.startswith('Llama-3'))].round(1).to_string(index=False))
