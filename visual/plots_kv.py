import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = pd.read_csv('results/decode_token_composed.csv'); L=4; w = d.weight_cycles.iloc[0]
fig,ax = plt.subplots(1,2,figsize=(13,4.8)); col={'K8V8':'tab:gray','K8V4':'tab:blue','K4V4':'tab:red'}
for f,g in d.groupby('fmt'): g=g.sort_values('T'); ax[0].plot(g['T'],g.total_cycles,'o-',color=col[f],label=f'{f}  (total cycles/token)')
ax[0].axhline(w,color='k',ls='--',label='weights only (4-bit, 4 layers)'); ax[0].axvline(128,color='k',ls=':'); ax[0].text(132,w*1.12,'trained ctx 128',fontsize=8)
ax[0].set_xscale('log',base=2); ax[0].set_yscale('log'); ax[0].set_xlabel('context length T'); ax[0].set_ylabel('simulated cycles per decoded token'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ax[0].set_title('Whole-token decode cycles (RTL kernels composed; excludes norm/RoPE/residual)')
T=2048; g=d[d['T']==T].set_index('fmt').loc[['K8V8','K8V4','K4V4']]
parts=[('weights',g.weight_cycles,'tab:green'),('K stream + scores',L*g.ck,'tab:blue'),('softmax (serial)',L*g.csm,'tab:orange'),('V stream + accumulate',L*g.cv,'tab:purple')]
bot=np.zeros(3)
for n,v,c in parts: ax[1].bar(g.index,v.values,bottom=bot,label=n,color=c); bot+=v.values
ax[1].set_ylabel('cycles per token'); ax[1].set_title(f'Where the cycles go at T={T}'); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3,axis='y')
plt.tight_layout(); plt.savefig('results/kv_decode.png',dpi=130)
print(g[['ck','csm','cv']].assign(softmax_share_of_attn=lambda x: (x.csm/(x.ck+x.csm+x.cv)).round(3)))
