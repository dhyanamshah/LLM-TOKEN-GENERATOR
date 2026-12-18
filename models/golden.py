"""NumPy golden model of the trained decoder with pluggable weight / KV / activation formats.
fwd_full(): batched causal pass.  Decoder: token-at-a-time with an explicit KV cache."""
import os, pickle, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
from quant import quant_axis0, quant_lastaxis, act_int8
D, L, H, FF, CTX = 96, 4, 4, 288, 128; HD = D//H
text = open(os.path.join(HERE,'data/shakespeare.txt')).read(); chars = sorted(set(text)); V = len(chars)
stoi = {c:i for i,c in enumerate(chars)}; data = np.array([stoi[c] for c in text])
val = data[int(.9*len(data)):]

def load():
    import jax
    p = pickle.load(open(os.path.join(HERE,'ckpt.pkl'),'rb'))[0]
    f = lambda a: np.asarray(a, np.float32)
    return {'emb': f(p['emb']), 'gf': f(p['gf']),
            'layers': [{k: f(v) for k,v in ly.items()} for ly in p['layers']]}

def rms(x,g): return x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-5)*g
_i = np.arange(HD//2); FREQ = 10000.0**(-2*_i/HD)
def rope(x, pos):                       # x[...,T,H,HD]; pos[T]
    a = pos[:,None]*FREQ[None,:]; c,s = np.cos(a)[:,None,:], np.sin(a)[:,None,:]
    x1,x2 = x[...,0::2], x[...,1::2]
    return np.stack([x1*c-x2*s, x1*s+x2*c],-1).reshape(x.shape).astype(np.float32)

class Cfg:
    def __init__(s, w='fp32', wb=32, kv_k='fp32', kv_v='fp32', kb=HD, a8=False, head='same'):
        s.w, s.wb, s.kv_k, s.kv_v, s.kb, s.a8, s.head = w, wb, kv_k, kv_v, kb, a8, head

def prepare(P, cfg):
    """quantize weights once; returns dict of dequantized weights + total weight bits"""
    Q = {'layers':[]}; bits = 0; n = 0
    for ly in P['layers']:
        q = {}
        for k in ('wq','wk','wv','wo','w1','w2'):
            Wq, b = quant_axis0(ly[k], cfg.w, cfg.wb); q[k] = Wq; bits += b*ly[k].size; n += ly[k].size
        q['g1'], q['g2'] = ly['g1'], ly['g2']; Q['layers'].append(q)
    hw = cfg.w if cfg.head=='same' else cfg.head
    He, b = quant_axis0(P['emb'].T.copy(), hw, cfg.wb)        # output head W[D,V]
    Q['head'] = He; bits += b*P['emb'].size; n += P['emb'].size
    Q['emb'] = P['emb']; Q['gf'] = P['gf']; Q['bits'] = bits; Q['n'] = n; return Q

def _a(x, cfg): return act_int8(x) if cfg.a8 else x

def fwd_full(Q, cfg, ids):                       # ids[B,T] -> logits[B,T,V]
    B,T = ids.shape; x = Q['emb'][ids]; pos = np.arange(T); mask = np.tril(np.ones((T,T),bool))
    for ly in Q['layers']:
        h = _a(rms(x,ly['g1']),cfg)
        q = rope((h@ly['wq']).reshape(B,T,H,HD),pos); k = rope((h@ly['wk']).reshape(B,T,H,HD),pos)
        v = (h@ly['wv']).reshape(B,T,H,HD)
        k,_ = quant_lastaxis(k, cfg.kv_k, cfg.kb); v,_ = quant_lastaxis(v, cfg.kv_v, cfg.kb)
        s = np.einsum('bthd,bshd->bhts',q,k)/np.sqrt(HD); s = np.where(mask,s,-1e30)
        s = s-s.max(-1,keepdims=True); a = np.exp(s); a /= a.sum(-1,keepdims=True)
        o = np.einsum('bhts,bshd->bthd',a,v).reshape(B,T,D)
        x = x + _a(o,cfg)@ly['wo']
        h = _a(rms(x,ly['g2']),cfg); x = x + _a(np.maximum(h@ly['w1'],0),cfg)@ly['w2']
    return _a(rms(x,Q['gf']),cfg)@Q['head']

class Decoder:
    """token-at-a-time decode with explicit (quantized) KV cache — what the hardware does"""
    def __init__(s, Q, cfg): s.Q, s.cfg = Q, cfg; s.reset()
    def reset(s): s.K=[np.zeros((0,H,HD),np.float32) for _ in range(L)]; s.Vc=[np.zeros((0,H,HD),np.float32) for _ in range(L)]; s.t=0
    def step(s, tok):
        Q,cfg = s.Q,s.cfg; x = Q['emb'][tok][None,:]
        for l,ly in enumerate(Q['layers']):
            h = _a(rms(x,ly['g1']),cfg)
            q = rope((h@ly['wq']).reshape(1,H,HD)[None],np.array([s.t]))[0]
            k = rope((h@ly['wk']).reshape(1,H,HD)[None],np.array([s.t]))[0]; v = (h@ly['wv']).reshape(1,H,HD)
            k,_ = quant_lastaxis(k,cfg.kv_k,cfg.kb); v,_ = quant_lastaxis(v,cfg.kv_v,cfg.kb)
            s.K[l] = np.concatenate([s.K[l],k]); s.Vc[l] = np.concatenate([s.Vc[l],v])
            sc = np.einsum('hd,shd->hs',q[0],s.K[l])/np.sqrt(HD); sc = sc-sc.max(-1,keepdims=True)
            a = np.exp(sc); a /= a.sum(-1,keepdims=True)
            o = np.einsum('hs,shd->hd',a,s.Vc[l]).reshape(1,D)
            x = x + _a(o,cfg)@ly['wo']
            h = _a(rms(x,ly['g2']),cfg); x = x + _a(np.maximum(h@ly['w1'],0),cfg)@ly['w2']
        s.t += 1; return (_a(rms(x,Q['gf']),cfg)@Q['head'])[0]

def eval_windows(n=160):
    st = np.linspace(0, len(val)-CTX-2, n).astype(int)
    return (np.stack([val[i:i+CTX] for i in st]), np.stack([val[i+1:i+CTX+1] for i in st]))

def nll_per_window(Q, cfg, ids, tgt):
    out = []
    for i in range(0,len(ids),20):
        lg = fwd_full(Q,cfg,ids[i:i+20]); lg = lg-lg.max(-1,keepdims=True)
        lp = lg-np.log(np.exp(lg).sum(-1,keepdims=True))
        out.append(-np.take_along_axis(lp,tgt[i:i+20,:,None],-1)[...,0].mean(1))
    return np.concatenate(out)/np.log(2)        # bits/char per window
