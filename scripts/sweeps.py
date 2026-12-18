import csv, time, drive
rows=[]; t0=time.time()
def rec(tag, name, info, lanes, depth, burst, lat, gap):
    r = drive.run(info,lanes,depth,burst,lat,gap); assert r['bad']==0, (tag,name,r)
    useful = info['K']*info['N']*info['batch']
    rows.append(dict(sweep=tag,matrix=name,batch=info['batch'],lanes=lanes,depth=depth,burst=burst,lat=lat,gap=gap,nbeat=info['nbeat'],
        cycles=r['cycles'],starve=r['starve'],util_beats=round(info['nbeat']/r['cycles'],4),macs_per_cycle=round(useful/r['cycles'],3),stream_bytes=info['stream_bytes'],weights=info['weights']))
# S3 correctness on every matrix (incl. padded head), several batch sizes
for name in ('w1','w2','head'):
    for b in (1,4):
        info = drive.build(name,b); rec('S3_correct',name,info,64,32,4,30,0)
print('S3 ok: all bit-exact',round(time.time()-t0),'s',flush=True)
# S1 bandwidth-delay product: FIFO depth vs memory latency
info = drive.build('w1',1)
for lat in (10,30,60,120):
    for depth in (1,2,4,8,16,32,64,128,256):
        rec('S1_bdp','w1',info,64,depth,min(4,depth),lat,0)
print('S1 done',round(time.time()-t0),'s',flush=True)
# S2 roofline: batch sweep (arithmetic intensity) x memory bandwidth (beat gap)
for b in (1,2,3,4,6,8,12,16):
    info = drive.build('w1',b)
    for gap in (0,1,3):
        rec('S2_roofline','w1',info,64,128,4,30,gap)
print('S2 done',round(time.time()-t0),'s',flush=True)
with open('../results/engine_sweeps.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
