"""Pack trained, MXINT4-quantized weights into the memory stream, compute the exact integer reference, run the RTL."""
import sys, os, subprocess, re, numpy as np
sys.path.insert(0, '..')
import golden as G
from quant import mxint_encode, quant_axis0, act_int8
EOFF = 24
P = G.load()

def matrix(name):
    ly = P['layers'][0]
    if name=='wq': return ly['wq']                      # K=96  N=96
    if name=='w1': return ly['w1']                      # K=96  N=288
    if name=='w2': return ly['w2']                      # K=288 N=96
    if name=='head': return P['emb'].T.copy()           # K=96  N=65
    raise ValueError

def acts(name, batch):
    ly = P['layers'][0]; ids = G.val[1000:1000+batch]
    h = G.rms(P['emb'][ids], ly['g2'])
    x = h if name in ('w1','head','wq') else np.maximum(h@ly['w1'],0)
    s = np.abs(x).max(-1,keepdims=True)/127; xq = np.clip(np.rint(x/s),-127,127).astype(np.int64)
    return xq, s[:,0], x

def build(name, batch):
    W = matrix(name); K,N = W.shape; M,E = mxint_encode(W,32,7,True); KB = K//32
    assert (E+EOFF).min()>=0 and (E+EOFF).max()<256
    deq,_ = quant_axis0(W,'mxint4_opt',32); assert np.allclose(M*np.repeat(2.0**E,32,axis=0)[:K], deq), 'encode != quant_axis0'
    nblk = N*KB; ngrp = (nblk+15)//16; stream = bytearray()
    blocks = [(n,kb) for n in range(N) for kb in range(KB)]
    for g in range(ngrp):
        gb = blocks[g*16:(g+1)*16]; stream += bytes([(E[kb,n]+EOFF) for n,kb in gb]) + bytes(16-len(gb))
        for j in range(16):
            if j<len(gb):
                n,kb = gb[j]; m = M[kb*32:(kb+1)*32, n]; bts = bytearray(16)
                for i in range(32): bts[i//2] |= (int(m[i])&0xF) << (4*(i%2))
                stream += bts
            else: stream += bytes(16)
    xq, sx, xf = acts(name, batch)
    y = np.zeros((batch,N),dtype=object)
    for b in range(batch):
        for n in range(N):
            tot = 0
            for kb in range(KB):
                S = int(np.dot(M[kb*32:(kb+1)*32,n], xq[b,kb*32:(kb+1)*32])); tot += S << int(E[kb,n]+EOFF)
            y[b,n] = tot
    # tie to the accuracy study: integer result * 2^-EOFF * act_scale ~= float matvec with dequantized weights
    yf = np.array([[float(v) for v in row] for row in y])*2.0**-EOFF*sx[:,None]
    ref = (xq*sx[:,None]) @ deq; err = np.abs(yf-ref).max()
    open('mem.hex','w').write('\n'.join(f'{v:02x}' for v in stream)+'\n')
    open('xq.hex','w').write('\n'.join(f'{int(v)&255:02x}' for v in xq.reshape(-1))+'\n')
    open('expect.hex','w').write('\n'.join(f'{int(v)&(2**64-1):016x}' for v in y.reshape(-1))+'\n')
    return dict(K=K,N=N,batch=batch,stream_bytes=len(stream),nbeat=len(stream)//16,weights=K*N,float_err=err)

def run(info, lanes, depth, burst, lat, gap):
    args = ['iverilog','-g2012','-s','tb',f'-Ptb.K={info["K"]}',f'-Ptb.N={info["N"]}',f'-Ptb.BATCH={info["batch"]}',f'-Ptb.LANES={lanes}',
            f'-Ptb.DEPTH={depth}',f'-Ptb.BURST={burst}',f'-Ptb.LAT={lat}',f'-Ptb.GAP={gap}','-o','sim','mxengine.sv','tb.sv']
    subprocess.run(args,check=True,capture_output=True)
    out = subprocess.run(['vvp','sim'],check=True,capture_output=True,text=True).stdout
    m = re.search(r'RESULT cycles=(\d+) beats=(\d+) starve=(\d+) mac=(\d+) bad=(\d+) nbeat=(\d+)',out)
    if not m: raise RuntimeError(out[-300:])
    c,b,s,mc,bad,nb = map(int,m.groups()); return dict(cycles=c,beats=b,starve=s,mac_cycles=mc,bad=bad)

if __name__=='__main__':
    info = build('w1',1); print(info); print(run(info,64,16,4,20,0))
