"""Train a small char-level decoder (RMSNorm, RoPE, ReLU FFN, tied head) in JAX. Resumable."""
import sys, time, pickle, os, numpy as np
import jax, jax.numpy as jnp

D, L, H, FF, CTX = 96, 4, 4, 288, 128
text = open('data/shakespeare.txt').read()
chars = sorted(set(text)); V = len(chars)
stoi = {c:i for i,c in enumerate(chars)}
data = np.array([stoi[c] for c in text], dtype=np.int32)
n = int(0.9*len(data)); train, val = data[:n], data[n:]
HD = D//H

def init(key):
    ks = jax.random.split(key, 2+L*6)
    p = {'emb': jax.random.normal(ks[0], (V,D))*0.05, 'layers': []}
    for l in range(L):
        k = ks[2+l*6:2+l*6+6]
        s = D**-0.5
        p['layers'].append({'wq':jax.random.normal(k[0],(D,D))*s,'wk':jax.random.normal(k[1],(D,D))*s,
          'wv':jax.random.normal(k[2],(D,D))*s,'wo':jax.random.normal(k[3],(D,D))*s/ (2*L)**.5,
          'w1':jax.random.normal(k[4],(D,FF))*s,'w2':jax.random.normal(k[5],(FF,D))*FF**-0.5/(2*L)**.5,
          'g1':jnp.ones(D),'g2':jnp.ones(D)})
    p['gf'] = jnp.ones(D)
    return p

def rms(x,g): return x*jax.lax.rsqrt(jnp.mean(x*x,-1,keepdims=True)+1e-5)*g
def rope(x, pos):  # x [...,T,H,HD]
    i = jnp.arange(HD//2); f = 10000.0**(-2*i/HD)
    a = pos[:,None]*f[None,:]; c,s = jnp.cos(a)[:,None,:], jnp.sin(a)[:,None,:]
    x1,x2 = x[...,0::2], x[...,1::2]
    return jnp.stack([x1*c-x2*s, x1*s+x2*c],-1).reshape(x.shape)

def fwd(p, ids):
    B,T = ids.shape; x = p['emb'][ids]; pos = jnp.arange(T)
    mask = jnp.tril(jnp.ones((T,T),bool))
    for ly in p['layers']:
        h = rms(x,ly['g1'])
        q = rope((h@ly['wq']).reshape(B,T,H,HD),pos); k = rope((h@ly['wk']).reshape(B,T,H,HD),pos)
        v = (h@ly['wv']).reshape(B,T,H,HD)
        s = jnp.einsum('bthd,bshd->bhts',q,k)/HD**.5
        s = jnp.where(mask,s,-1e30); a = jax.nn.softmax(s,-1)
        o = jnp.einsum('bhts,bshd->bthd',a,v).reshape(B,T,D)
        x = x + o@ly['wo']
        h = rms(x,ly['g2']); x = x + jax.nn.relu(h@ly['w1'])@ly['w2']
    return rms(x,p['gf'])@p['emb'].T

def loss(p, ids, tgt):
    lg = fwd(p,ids); lp = jax.nn.log_softmax(lg,-1)
    return -jnp.mean(jnp.take_along_axis(lp,tgt[...,None],-1))

@jax.jit
def step(p, m, v, t, ids, tgt, lr):
    l,g = jax.value_and_grad(loss)(p,ids,tgt)
    m = jax.tree.map(lambda m,g:0.9*m+0.1*g,m,g); v = jax.tree.map(lambda v,g:0.99*v+0.01*g*g,v,g)
    p = jax.tree.map(lambda p,m,v: p-lr*(m/(1-0.9**t))/(jnp.sqrt(v/(1-0.99**t))+1e-8),p,m,v)
    return p,m,v,l

def batch(rng, src, B=16):
    ix = rng.integers(0,len(src)-CTX-1,B)
    return (np.stack([src[i:i+CTX] for i in ix]), np.stack([src[i+1:i+CTX+1] for i in ix]))

if __name__=='__main__':
    total, budget = int(sys.argv[1]), float(sys.argv[2])
    if os.path.exists('ckpt.pkl'):
        p,m,v,t0 = pickle.load(open('ckpt.pkl','rb'))
    else:
        p = init(jax.random.PRNGKey(0)); m = jax.tree.map(jnp.zeros_like,p); v = jax.tree.map(jnp.zeros_like,p); t0 = 0
    print('params', sum(x.size for x in jax.tree.leaves(p)), 'V', V, flush=True)
    rng = np.random.default_rng(t0+1); st=time.time(); t=t0
    while t<total and time.time()-st<budget:
        t+=1; lr = 3e-3*min(1,t/100)*(0.1+0.9*0.5*(1+np.cos(np.pi*t/total)))
        i,g = batch(rng,train); p,m,v,l = step(p,m,v,t,i,g,lr)
        if t%100==0: print(t, float(l)/np.log(2), 'bpc', f'{time.time()-st:.0f}s', flush=True)
    pickle.dump((p,m,v,t),open('ckpt.pkl','wb'))
    ids,tg = batch(np.random.default_rng(5),val,64)
    print('step',t,'val bpc',float(loss(p,ids,tg))/np.log(2))
