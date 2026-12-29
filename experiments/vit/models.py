"""Small pre-LN ViT. M1 and M2 differ only in the domain of the same 3x3 convolution."""
import torch
from torch import nn

NAMES = ('M0','M1','M2','M3','M4')

def to_tiles(x, p=4):
    b,c,h,w=x.shape
    assert h%p == 0 and w%p == 0
    return x.reshape(b,c,h//p,p,w//p,p).permute(0,2,4,1,3,5).reshape(-1,c,p,p)

def from_tiles(t,b,gh=8,gw=8):
    _,c,p,q=t.shape
    return t.reshape(b,gh,gw,c,p,q).permute(0,3,1,4,2,5).reshape(b,c,gh*p,gw*q)

class Block(nn.Module):
    def __init__(self, d, heads, hidden, spatial):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.up, self.down = nn.Linear(d, hidden), nn.Linear(hidden,d)
        self.mix = nn.Conv2d(hidden,hidden,3,padding=1,groups=hidden) if spatial else None
        self.gelu = nn.GELU()

    def forward(self,x):
        z = self.ln1(x)
        x = x + self.att(z,z,z,need_weights=False)[0]
        z = self.up(self.ln2(x))
        if self.mix is not None:
            z = self.mix(z.transpose(1,2).reshape(x.size(0),-1,8,8)).flatten(2).transpose(1,2)
        return x + self.down(self.gelu(z))

class TinyViT(nn.Module):
    def __init__(self, name, dim=128, depth=4, heads=4, expansion=2, stem_width=16):
        super().__init__()
        assert name in NAMES
        self.name = name
        stem = name in ('M1','M2','M4')
        self.local = nn.Sequential(nn.Conv2d(3,stem_width,3,padding=1),nn.GELU()) if stem else nn.Identity()
        self.embed = nn.Conv2d(stem_width if stem else 3,dim,4,stride=4)
        self.pos = nn.Parameter(torch.empty(1,64,dim))
        nn.init.trunc_normal_(self.pos,std=0.02)
        self.blocks = nn.Sequential(*[Block(dim,heads,dim*expansion,name in ('M3','M4')) for _ in range(depth)])
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim,10)

    def tokens(self,x):
        assert x.shape[1:] == (3,32,32)
        if self.name == "M1":
            x = from_tiles(self.local(to_tiles(x)), x.size(0))
        else:
            x = self.local(x)
        return self.embed(x).flatten(2).transpose(1,2)

    def forward(self,x):
        x = self.blocks(self.tokens(x)+self.pos)
        return self.head(self.norm(x).mean(dim=1))
