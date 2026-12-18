import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
a = pd.read_csv('results/ablation.csv'); e = pd.read_csv('results/engine_sweeps.csv')
fig,ax = plt.subplots(2,2,figsize=(13,9))
# (a) weight-format Pareto
fam = {'int8_fp16':('tab:gray','INT8 fp16-scale'),'mxint8':('k','MXINT8'),'int4_fp16':('tab:blue','INT4 fp16-scale'),'mxint4':('tab:orange','MXINT4 (pow2)'),
       'mxint4_opt':('tab:red','MXINT4 +exp search'),'mxfp4':('tab:green','MXFP4 (E2M1)'),'mxfp4_opt':('tab:olive','MXFP4 +exp search'),'mxint3_opt':('tab:purple','MXINT3 +exp search')}
w = a[a.group.isin(['B_wformat','C_blocksize'])].copy(); w['f']=w.name.str.extract(r'W=(\w+)/')[0]; w['B']=w.name.str.extract(r'/B(\d+)')[0]
seen=set()
for _,r in w.iterrows():
    c,l = fam[r.f]; ax[0,0].errorbar(r.w_bits_per_param,r.delta_bpc,yerr=r.se_delta,fmt='o',color=c,label=None if l in seen else l,capsize=2); seen.add(l)
    if r.f in ('mxint4_opt','mxfp4_opt','int4_fp16'): ax[0,0].annotate(r.B,(r.w_bits_per_param,r.delta_bpc),textcoords='offset points',xytext=(4,3),fontsize=7)
ax[0,0].set_xlabel('bits per weight (incl. scale metadata)'); ax[0,0].set_ylabel('Δ bits/char vs fp32 (±1 s.e., paired)'); ax[0,0].set_yscale('symlog',linthresh=0.01)
ax[0,0].set_title('(a) Weight format: accuracy vs bytes  (labels = block size)'); ax[0,0].legend(fontsize=7); ax[0,0].grid(alpha=.3)
# (b) KV
k = a[(a.group=='D_kv')&a.name.str.endswith('/B8')].copy(); k['lab']=k.name.str.replace('KV ','').str.replace('/B8','').str.replace('_opt','').str.replace('mxint','i').str.replace('mxfp','fp')
ax[0,1].barh(k.lab,k.delta_bpc,xerr=k.se_delta,color='tab:blue'); ax[0,1].set_xlabel('Δ bits/char vs fp32 (fp32 weights, block 8)'); ax[0,1].set_title('(b) KV-cache formats: K is ~3× more sensitive than V at 4 bit'); ax[0,1].grid(alpha=.3); ax[0,1].invert_yaxis()
# (c) BDP
s1 = e[e.sweep=='S1_bdp']
for lat,g in s1.groupby('lat'):
    l, = ax[1,0].plot(g.depth,g.util_beats,'o-',label=f'latency {lat} cyc'); ax[1,0].axvline(lat,color=l.get_color(),ls=':',alpha=.6)
ax[1,0].set_xscale('log',base=2); ax[1,0].set_xlabel('prefetch FIFO depth (beats)'); ax[1,0].set_ylabel('fraction of peak bandwidth'); ax[1,0].set_title('(c) Bandwidth-delay product (dotted = depth equal to latency)'); ax[1,0].legend(fontsize=8); ax[1,0].grid(alpha=.3)
# (d) roofline
s2 = e[e.sweep=='S2_roofline']; import math; bs = np.arange(1,17)
for gap,c in ((0,'tab:blue'),(1,'tab:orange'),(3,'tab:green')):
    ax[1,1].plot(bs,[min(32*b/math.ceil(32*b/64),32*b*16/17/(1+gap)) for b in bs],'--x',color=c,alpha=.6,ms=4)
    g = s2[s2.gap==gap]; ax[1,1].plot(g.batch,g.macs_per_cycle,'o',color=c,label=f'measured, beat gap {gap} (BW = 1/{1+gap} peak)')
ax[1,1].axhline(64,color='k',lw=.8); ax[1,1].set_xlabel('batch (arithmetic intensity = 2·batch·16/17 MAC per byte)'); ax[1,1].set_ylabel('MAC / cycle'); ax[1,1].set_title('(d) Measured roofline (dashed = roofline incl. lane granularity)'); ax[1,1].legend(fontsize=8); ax[1,1].grid(alpha=.3)
plt.tight_layout(); plt.savefig('results/study.png',dpi=130)
c = pd.read_csv('results/crossover.csv'); t = pd.read_csv('results/tokens_per_s_bound.csv')
fig,ax = plt.subplots(1,2,figsize=(13,4.8))
cc = c[(c.kv=='INT8 KV')]; models = list(cc.model.unique()); x = np.arange(len(models)); wd=.27
for i,(wf,col) in enumerate((('FP16','tab:gray'),('INT8 (8.25b)','tab:blue'),('MXINT4 (4.25b)','tab:red'))):
    ax[0].bar(x+(i-1)*wd,cc[cc.weights==wf].crossover_ctx,wd,label=f'weights {wf}',color=col)
ax[0].set_yscale('log'); ax[0].set_xticks(x); ax[0].set_xticklabels([m.replace(' (','\n(') for m in models],fontsize=8); ax[0].set_ylabel('context length where KV bytes = weight bytes'); ax[0].set_title('KV crossover (INT8 KV, batch 1)'); ax[0].axhline(128,color='k',ls=':'); ax[0].text(0.02,150,'trained ctx = 128',fontsize=8); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3,axis='y')
tt = t[(t.model.str.startswith('Llama-3'))&(t.ctx==4096)]; mems = list(tt.mem.unique()); x=np.arange(len(mems))
for i,(wf,col) in enumerate((('FP16','tab:gray'),('INT8 (8.25b)','tab:blue'),('MXINT4 (4.25b)','tab:red'))):
    ax[1].bar(x+(i-1)*wd,tt[tt.weights==wf].tok_s_bound,wd,label=wf,color=col)
ax[1].set_yscale('log'); ax[1].set_xticks(x); ax[1].set_xticklabels(mems,fontsize=8); ax[1].set_ylabel('upper bound, tokens/s (batch 1)'); ax[1].set_title('Llama-3-8B-like, ctx 4096, INT8 KV: bandwidth-only bound (spec-peak BW)'); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3,axis='y')
plt.tight_layout(); plt.savefig('results/scaling.png',dpi=130)
