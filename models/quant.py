"""Block-quantization formats. Blocks run along axis 0 (the dot-product/reduction dimension)
for weights W[K,N], and along the last axis for KV vectors. Returns (dequantized, bits_per_element)."""
import numpy as np

E2M1 = np.array([0,.5,1,1.5,2,3,4,6], np.float32)           # magnitudes of FP4 E2M1
E2M1_ALL = np.concatenate([-E2M1[::-1], E2M1])

def _blocks(x, B):
    """reshape [K,...] -> [K/B, B, ...] with zero padding"""
    K = x.shape[0]; pad = (-K) % B
    if pad: x = np.concatenate([x, np.zeros((pad,)+x.shape[1:], x.dtype)])
    return x.reshape(-1, B, *x.shape[1:]), K

def _unblocks(xb, K): return xb.reshape(-1, *xb.shape[2:])[:K]

def _round_even(x): return np.rint(x)  # numpy rint = round-half-even

def _fp4_round(v):
    """round-to-nearest onto E2M1 grid (ties to even index), v already scaled"""
    a = np.abs(v); idx = np.abs(a[...,None]-E2M1).argmin(-1)
    return np.sign(v)*E2M1[idx]

def quant_axis0(W, fmt, B):
    """W[K,N] float32 -> dequantized W~, bits/weight"""
    W = W.astype(np.float32); Wb, K = _blocks(W, B)
    amax = np.abs(Wb).max(1, keepdims=True); amax = np.where(amax==0, 1e-12, amax)
    def finish(Wq, bits): return _unblocks(Wq, K).astype(np.float32), bits
    if fmt == 'fp32': return W, 32.0
    if fmt == 'int8_fp16':      # block int8 with fp16 scale
        s = (amax/127).astype(np.float16).astype(np.float32); return finish(np.clip(_round_even(Wb/s),-127,127)*s, 8+16/B)
    if fmt == 'int4_fp16':
        s = (amax/7).astype(np.float16).astype(np.float32); return finish(np.clip(_round_even(Wb/s),-7,7)*s, 4+16/B)
    if fmt in ('mxint8','mxint4','mxint4_opt','mxint3','mxint3_opt'):
        q = {'mxint8':127,'mxint4':7,'mxint4_opt':7,'mxint3':3,'mxint3_opt':3}[fmt]; eb = {8:8,4:4,3:3}[int(fmt[5])]
        e = np.ceil(np.log2(amax/q)); best = None
        for de in ((0,-1) if fmt.endswith('opt') else (0,)):
            s = 2.0**(e+de); Wq = np.clip(_round_even(Wb/s),-q,q)*s; err = ((Wq-Wb)**2).sum(1,keepdims=True)
            if best is None: best, berr = Wq, err
            else: sel = err<berr; best = np.where(sel,Wq,best); berr = np.minimum(err,berr)
        return finish(best, eb+8/B)
    if fmt in ('mxfp4','mxfp4_opt'):
        e0 = np.floor(np.log2(amax))-2; best=None
        for de in ((0,1) if fmt.endswith('opt') else (0,)):
            s = 2.0**(e0+de); Wq = _fp4_round(np.clip(Wb/s,-6,6))*s; err=((Wq-Wb)**2).sum(1,keepdims=True)
            if best is None: best, berr = Wq, err
            else: sel = err<berr; best=np.where(sel,Wq,best); berr=np.minimum(err,berr)
        return finish(best, 4+8/B)
    raise ValueError(fmt)

def quant_lastaxis(x, fmt, B):
    """quantize vectors along the last axis in blocks of B (used for K/V cache and activations)"""
    if fmt == 'fp32': return x, 32.0
    sh = x.shape; xt = np.moveaxis(x, -1, 0).reshape(sh[-1], -1)
    xq, bits = quant_axis0(xt, fmt, B)
    return np.moveaxis(xq.reshape((sh[-1],)+sh[:-1]), 0, -1), bits

def act_int8(x):
    s = np.abs(x).max(-1, keepdims=True)/127; s = np.where(s==0,1,s)
    return np.clip(_round_even(x/s),-127,127)*s

def mxint_encode(W, B=32, q=7, opt=True, emin=-24):
    """integer mantissas + exponents for MXINT: W~[k,n] = M[k,n] * 2**E[k//B, n]; returns M[K,N] int, E[K/B,N] int"""
    Wb, K = _blocks(W.astype(np.float32), B); amax = np.abs(Wb).max(1, keepdims=True); amax = np.where(amax==0,1e-12,amax)
    e = np.clip(np.ceil(np.log2(amax/q)), emin, 7); best=None
    for de in ((0,-1) if opt else (0,)):
        s = 2.0**(e+de); M = np.clip(np.rint(Wb/s),-q,q); err = ((M*s-Wb)**2).sum(1,keepdims=True)
        if best is None: best, berr, be = M, err, e+de
        else: sel = err<berr; best=np.where(sel,M,best); be=np.where(sel,e+de,be); berr=np.minimum(berr,err)
    return best.reshape(-1,best.shape[-1])[:K].astype(np.int64), be[:,0,:].astype(np.int64)
