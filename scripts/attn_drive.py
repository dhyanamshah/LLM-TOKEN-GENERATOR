"""Build KV stream from the trained model, compute the exact integer reference of attn.sv, run RTL, compare bit-exact."""
import sys, subprocess, re, math, numpy as np
sys.path.insert(0,'..')
import golden as G
from quant import mxint_encode
P = G.load(); EOFF = 12; HD=24; NH=4
TAB = [int(round(65536*2.0**(-i/256))) for i in range(256)]

def base_qkv(T):
    ly = P['layers'][0]; ids = G.val[2000:2000+T]; x = P['emb'][ids]; h = G.rms(x, ly['g1']); pos = np.arange(T)
    q = G.rope((h@ly['wq']).reshape(1,T,NH,HD),pos)[0]; k = G.rope((h@ly['wk']).reshape(1,T,NH,HD),pos)[0]; v = (h@ly['wv']).reshape(T,NH,HD)
    return q[T-1].reshape(96), k.reshape(T,96), v.reshape(T,96)

def qkv(T):
    if T<=128: return base_qkv(T)+(False,)
    q,k,v = base_qkv(128); rng = np.random.default_rng(T); ix = rng.integers(0,128,T)   # synthetic: resample real vectors
    return q, k[ix], v[ix], True

def enc(X, F):
    M,E = mxint_encode(X.T.copy(), 8, 127 if F==8 else 7, True, emin=-EOFF)       # M[96,T], E[12,T]
    assert (E+EOFF).min()>=0 and (E+EOFF).max()<=40, (E.min(),E.max()); return M,E

def pack(M,E,F):
    T = M.shape[1]; out = bytearray()
    for t in range(T):
        out += bytes([int(E[b,t])+EOFF for b in range(12)]) + bytes(4)
        m = M[:,t]
        if F==8: out += bytes([int(v)&255 for v in m])
        else:
            for i in range(0,96,2): out.append((int(m[i])&15)|((int(m[i+1])&15)<<4))
    return out

def build(T, KF, VF):
    q,K,V,synth = qkv(T)
    sq = np.array([np.abs(q[h*HD:(h+1)*HD]).max()/127 for h in range(NH)]); qi = np.clip(np.rint(q.reshape(NH,HD)/sq[:,None]),-127,127).astype(np.int64).reshape(96)
    mult = [int(round(2.0**-EOFF*sq[h]*math.log2(math.e)/math.sqrt(HD)*2**12*2**24)) for h in range(NH)]
    Mk,Ek = enc(K,KF); Mv,Ev = enc(V,VF)
    # ---- exact integer reference (mirrors attn.sv) ----
    bs = (Mk*qi[:,None]).reshape(12,8,T).sum(1)                               # block dot products [12,T]
    S = (bs.astype(object) * (2**(Ek+EOFF)).astype(object)).reshape(4,3,T).sum(1)   # [4,T]
    u = np.array([[ (int(S[h,t])*mult[h])>>24 for t in range(T)] for h in range(4)],dtype=object)
    assert max(abs(int(x)) for x in S.reshape(-1)*max(mult))<2**62
    p = np.zeros((4,T),dtype=object); den=[0]*4
    for h in range(4):
        umax = max(u[h])
        for t in range(T):
            d = umax-u[h,t]; n = d>>12; f=(d>>4)&255; p[h,t] = 0 if n>=17 else TAB[f]>>int(n); den[h]+=p[h,t]
    R = [(1<<40)//den[h] for h in range(4)]
    vint = (Mv.astype(object) * (2**(Ev+EOFF)).astype(object).repeat(8,axis=0))                # [96,T]
    A = [sum(int(p[e//24,t])*int(vint[e,t]) for t in range(T)) for e in range(96)]
    assert max(abs(a) for a in A)<2**62
    o = [(A[e]*R[e//24])>>40 for e in range(96)]
    # ---- float reference with the same dequantized K,V and quantized q ----
    Kd = (Mk*np.repeat(2.0**Ek,8,axis=0)).T.reshape(T,NH,HD); Vd=(Mv*np.repeat(2.0**Ev,8,axis=0)).T.reshape(T,NH,HD); qd=(qi.reshape(NH,HD)*sq[:,None])
    sc = np.einsum('hd,thd->ht',qd,Kd)/math.sqrt(HD); sc-=sc.max(1,keepdims=True); a=np.exp(sc); a/=a.sum(1,keepdims=True)
    of = np.einsum('ht,thd->hd',a,Vd).reshape(96); oi = np.array([float(x) for x in o])*2.0**-EOFF
    stream = pack(Mk,Ek,KF)+pack(Mv,Ev,VF)
    open('mem.hex','w').write('\n'.join(f'{b:02x}' for b in stream)+'\n'); open('q.hex','w').write('\n'.join(f'{int(v)&255:02x}' for v in qi)+'\n')
    open('mult.hex','w').write('\n'.join(f'{m:08x}' for m in mult)+'\n'); open('tab.hex','w').write('\n'.join(f'{v:05x}' for v in TAB)+'\n')
    open('expect.hex','w').write('\n'.join(f'{x&(2**64-1):016x}' for x in o)+'\n')
    return dict(T=T,KF=KF,VF=VF,synthetic=synth,stream_bytes=len(stream),kv_bytes=len(stream),max_abs_err=float(np.abs(oi-of).max()),
                rel_err=float(np.abs(oi-of).max()/np.abs(of).max()),maxA_bits=max(abs(a) for a in A).bit_length())

def run(info, lanes=64, depth=128, burst=4, lat=30, gap=0):
    args=['iverilog','-g2012','-s','tb',f'-Ptb.T={info["T"]}',f'-Ptb.KF={info["KF"]}',f'-Ptb.VF={info["VF"]}',f'-Ptb.LANES={lanes}',f'-Ptb.DEPTH={depth}',
          f'-Ptb.BURST={burst}',f'-Ptb.LAT={lat}',f'-Ptb.GAP={gap}','-o','sim','attn.sv','tb.sv']
    subprocess.run(args,check=True,capture_output=True)
    out = subprocess.run(['vvp','sim'],check=True,capture_output=True,text=True).stdout
    m = re.search(r'RESULT cycles=(\d+) beats=(\d+) starve=(\d+) mac=(\d+) bad=(\d+) nbeat=(\d+) ck=(\d+) csm=(\d+) cv=(\d+)',out)
    if not m: raise RuntimeError(out[-300:])
    c,b,s,mc,bad,nb,ck,csm,cv = map(int,m.groups()); return dict(cycles=c,beats=b,starve=s,mac=mc,bad=bad,nbeat=nb,ck=ck,csm=csm,cv=cv)

if __name__=='__main__':
    for T,KF,VF in ((16,8,8),(64,8,4),(128,4,4)):
        info=build(T,KF,VF); print(info); print(run(info))
