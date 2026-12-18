import csv, time, attn_drive as D
rows=[]; t0=time.time()
FM={'K8V8':(8,8),'K8V4':(8,4),'K4V4':(4,4)}
def go(T,name,gap):
    KF,VF=FM[name]; info=D.build(T,KF,VF); r=D.run(info,lat=30,gap=gap); assert r['bad']==0,(T,name,gap,r)
    rows.append(dict(T=T,fmt=name,gap=gap,synthetic=info['synthetic'],kv_bytes=info['kv_bytes'],cycles=r['cycles'],ck=r['ck'],csm=r['csm'],cv=r['cv'],starve=r['starve'],
                     rel_err=round(info['rel_err'],6),util=round(r['nbeat']/(r['cycles']),4)))
for T in (16,32,64,128,256,512,1024,2048):
    for name in FM: go(T,name,0)
    print('T',T,'done',round(time.time()-t0),'s',flush=True)
for T in (128,1024):
    for name in FM: go(T,name,3)
with open('../results/attn_sweeps.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('all',len(rows),'runs bit-exact',round(time.time()-t0),'s')
