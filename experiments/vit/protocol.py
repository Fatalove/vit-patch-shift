"""Shared data splitting, shift and metric definitions. No GPU or PyTorch needed."""
import numpy as np

def split_indices(labels, seed=20261228):
    y = np.asarray(labels)
    if y.shape != (50000,) or not np.array_equal(np.bincount(y), np.full(10, 5000)):
        raise ValueError("Expected the official CIFAR-10 training set")
    rng = np.random.default_rng(seed)
    by_class = np.stack([rng.permutation(np.flatnonzero(y == i)) for i in range(10)])
    # Round robin guarantees equal class counts for every multiple of 10.
    return by_class[:,500:].T.flatten(), by_class[:,:500].T.flatten()

def offsets():
    yield "clean","none",0,0,0
    for mode in ("circular","mean_pad"):
        for d in range(1,5):
            for direction,dy,dx in (("right",0,d),("left",0,-d),("down",d,0),("up",-d,0)):
                yield mode,direction,d,dy,dx

def translate(x, mode, dy, dx):
    """NCHW. Shift normalized samples. Padding uses normalized zero."""
    if mode == "clean":
        assert not dy and not dx
        return x
    if isinstance(x, np.ndarray):
        out = np.roll(x, (dy,dx), axis=(-2,-1))
    else:
        out = x.roll((dy,dx), dims=(-2,-1))
    if mode == "mean_pad":
        if dy>0: out[...,:dy,:] = 0
        if dy<0: out[...,dy:,:] = 0
        if dx>0: out[...,:,:dx] = 0
        if dx<0: out[...,dx:] = 0
    elif mode != "circular":
        raise ValueError(mode)
    return out

def metrics(labels, clean, shifted):
    y,c,s = map(np.asarray, (labels,clean,shifted))
    assert y.ndim == 1 and y.size and y.shape == c.shape == s.shape
    n = int(y.size)
    a,b,p = [int(x.sum()) for x in (c==y,s==y,s==c)]
    return dict(n=n, correct=b, unchanged=p, acc_pct=100*b/n,
                consistency_pct=100*p/n, drop_pp=100*(a-b)/n)

def macs(model, dim=128, depth=4, expansion=2, stem_width=16):
    # Single image, conv/linear and QK^T, AV only. No bias, norm, softmax, activation or pooling.
    n, h = 64, dim*expansion
    stem = model in ("M1","M2","M4")
    dw = model in ("M3","M4")
    pre = 32*32*3*9*stem_width if stem else 0
    patch = n*16*(stem_width if stem else 3)*dim
    enc = depth*(4*n*dim*dim + 2*n*n*dim + 2*n*dim*h + (9*n*h if dw else 0))
    return pre+patch+enc+dim*10
