"""Compose whole-token decode cycles from separately simulated RTL kernels (weights via mxengine, attention via attn)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,'engine'); import drive
import os; ROOT=os.getcwd(); os.chdir('engine'); cyc = {}; bytes_ = {}
for name in ('wq','w1','w2','head'):
    info = drive.build(name,1); r = drive.run(info,64,128,4,30,0); assert r['bad']==0; cyc[name]=r['cycles']; bytes_[name]=info['stream_bytes']
os.chdir(ROOT); L=4
wcyc = L*(4*cyc['wq']+cyc['w1']+cyc['w2'])+cyc['head']; wbytes = L*(4*bytes_['wq']+bytes_['w1']+bytes_['w2'])+bytes_['head']
print('weight kernels cycles',cyc,'-> per token',wcyc,'cycles',wbytes,'bytes')
a = pd.read_csv('results/attn_sweeps.csv'); a = a[a.gap==0]
a['attn_cycles_tok']=L*a.cycles; a['kv_bytes_tok']=L*a.kv_bytes; a['total_cycles']=wcyc+a.attn_cycles_tok; a['kv_share']=a.attn_cycles_tok/a.total_cycles
a['weight_cycles']=wcyc; a['weight_bytes']=wbytes
a.to_csv('results/decode_token_composed.csv',index=False)
print(a.pivot(index='T',columns='fmt',values='total_cycles'))
print(a.pivot(index='T',columns='fmt',values='kv_share').round(3))
for f,g in a.groupby('fmt'):
    g=g.sort_values('T'); x=np.interp(0,(g.attn_cycles_tok-wcyc).values,g['T'].values); xb=np.interp(0,(g.kv_bytes_tok-wbytes).values,g['T'].values)
    print(f,'cycle crossover T≈%.0f   byte crossover T≈%.0f'%(x,xb))
