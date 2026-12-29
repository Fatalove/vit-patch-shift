"""One recorded run per command. No test-set inference during pilot or model selection."""
import argparse, csv, hashlib, json, math, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import torchvision
from torchvision import datasets, transforms
from vit.models import TinyViT,NAMES
from vit.protocol import metrics,offsets,translate,split_indices,macs

def write_json(path, data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def device_sync(device):
    if device.type=='cuda': torch.cuda.synchronize()

def source_hash():
    return {n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
            for n in ('experiment.py','models.py','protocol.py')}

def dataset(root, train, augment, download):
    ops=[transforms.RandomHorizontalFlip()] if augment else []
    ops.extend([transforms.ToTensor(), transforms.Normalize((.4914,.4822,.4465),(.2470,.2435,.2616))])
    return datasets.CIFAR10(str(root),train=train,transform=transforms.Compose(ops),download=download)

def loader(data, ids, args, seed, shuffle=False):
    return DataLoader(Subset(data,ids.tolist()),batch_size=args.batch,shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed),num_workers=args.workers,
                      pin_memory=torch.cuda.is_available(),persistent_workers=args.workers>0)

@torch.inference_mode()
def clean_eval(net, batches, dev):
    net.eval()
    total=0
    loss=0.
    correct=0
    for x,y in tqdm(batches,desc='Validation',unit='batch',leave=False,disable=None,dynamic_ncols=True):
        x,y=x.to(dev),y.to(dev)
        logits=net(x)
        loss+=nn.functional.cross_entropy(logits,y,reduction='sum').item()
        total+=len(y)
        correct+=int((logits.argmax(-1)==y).sum())
    if not math.isfinite(loss): raise FloatingPointError('Nonfinite validation loss')
    return loss/total,100*correct/total

@torch.inference_mode()
def evaluate_shifts(net,batches,dev,out,ids):
    net.eval()
    cond=list(offsets())
    parts,truth=[],[]
    for x,y in tqdm(batches,desc='Shifts x33',unit='batch',leave=False,disable=None,dynamic_ncols=True):
        x=x.to(dev)
        preds=[]
        for mode,_,_,dy,dx in cond:
            logits=net(translate(x,mode,dy,dx))
            if not torch.isfinite(logits).all(): raise FloatingPointError('Invalid logits')
            preds.append(logits.argmax(-1))
        parts.append(torch.stack(preds,dim=1).cpu().numpy())
        truth.append(y.numpy())
    p=np.concatenate(parts).astype('uint8')
    y=np.concatenate(truth).astype('uint8')
    assert p.shape==(len(ids),33)
    np.savez_compressed(out/'predictions.npz',ids=ids,labels=y,pred=p)
    rows=[]
    for j,(mode,direction,d,dy,dx) in enumerate(cond):
        rows.append(dict(column=j,mode=mode,direction=direction,delta=d,dy=dy,dx=dx,
                         **metrics(y,p[:,0],p[:,j])))
    assert rows[0]['consistency_pct']==100 and rows[0]['drop_pp']==0
    with (out/'shifts.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    return rows[0]['acc_pct']

def train(args,out,dev,session=None):
    pilot=args.stage=='pilot'
    cfg=vars(args).copy()
    cfg.update(source=source_hash(),torch=str(torch.__version__),torchvision=str(torchvision.__version__),
               python=sys.version,cuda=torch.version.cuda,device=str(dev),
               gpu=torch.cuda.get_device_name() if dev.type=='cuda' else None,
               split_seed=20261228,dim=128,depth=4,heads=4,patch=4,ffn_ratio=2,
               stem_width=16,pool='GAP',pe='learned_absolute',augment='horizontal_flip_only',
               amp_enabled=dev.type=='cuda' and not args.fp32)
    write_json(out/'config.json',cfg)
    train_set=dataset(args.data,True,True,args.download)
    val_set=dataset(args.data,True,False,False)
    ti,vi=split_indices(train_set.targets)
    if pilot: ti,vi=ti[:5000],vi[:1000]
    np.savez_compressed(out/'split.npz',train=ti,val=vi)
    tr=loader(train_set,ti,args,args.seed,True)
    va=loader(val_set,vi,args,args.seed)
    net=TinyViT(args.model).to(dev)
    init_digest=hashlib.sha256()
    for value in net.state_dict().values():
        init_digest.update(value.cpu().numpy().tobytes())
    cfg['init_sha256']=init_digest.hexdigest()
    write_json(out/'config.json',cfg)
    params=sum(p.numel() for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.05)
    amp=cfg['amp_enabled']
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    steps=len(tr)*args.epochs
    warm=max(1,round(.1*steps))
    best=-1.
    best_epoch=0
    times=[]
    input_digests=[]
    # Reset the CPU flip stream after model construction (workers=0).
    torch.manual_seed(args.seed)
    history=[]
    previous=0.
    if session is not None:
        session.bind(net,opt,scaler,tr,va,steps,warm,cfg)
        history,input_digests,previous=session.restore(out)
        times=[(r[6],r[7]) for r in history]
        if history:
            top=max(history,key=lambda r:r[4])
            best,best_epoch=top[4],top[0]
    if dev.type=='cuda': torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    with (out/'history.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['epoch','train_loss_smoothed','train_acc_pct','val_loss','val_acc_pct','lr_end','train_s','val_s','img_s','peak_alloc_mib','peak_reserved_mib','amp_skipped'])
        writer.writerows(history)
        f.flush()
        for epoch in range(len(history),args.epochs):
            digest=hashlib.sha256()
            net.train()
            device_sync(dev)
            t=time.perf_counter()
            totals=torch.zeros(2,device=dev,dtype=torch.float64)
            seen=0
            skipped=0
            bar=tqdm(tr,desc=f'{args.model} s{args.seed} Epoch {epoch+1}/{args.epochs}',
                     unit='batch',dynamic_ncols=True,leave=False,disable=None,mininterval=.5)
            for i,(x,y) in enumerate(bar):
                digest.update(x.numpy())
                digest.update(y.numpy())
                j=epoch*len(tr)+i
                frac=(j+1)/warm if j<warm else .01+.99*(1+math.cos(math.pi*(j+1-warm)/(steps-warm)))/2
                lr=args.lr*frac
                for group in opt.param_groups: group['lr']=lr
                x,y=x.to(dev,non_blocking=True),y.to(dev,non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev.type,dtype=torch.float16,enabled=amp):
                    logits=net(x)
                    loss=nn.functional.cross_entropy(logits,y,label_smoothing=.1)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=not amp)
                prev=scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                skipped+=int(scaler.get_scale()<prev)
                totals[0]+=loss.detach()*len(y)
                totals[1]+=(logits.detach().argmax(-1)==y).sum()
                seen+=len(y)
                if not bar.disable and (i%50==0 or seen==len(ti)):
                    bar.set_postfix(loss=f'{totals[0].item()/seen:.3f}',
                                    acc=f'{100*totals[1].item()/seen:.1f}%',
                                    lr=f'{lr:.2g}',refresh=True)
            device_sync(dev)
            elapsed=time.perf_counter()-t
            if not torch.isfinite(totals).all() or skipped==len(tr):
                raise FloatingPointError('Invalid training or all steps skipped')
            assert seen==len(ti)
            t=time.perf_counter()
            vl,acc=clean_eval(net,va,dev)
            val_time=time.perf_counter()-t
            peak,cache=(torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20) if dev.type=='cuda' else (0,0)
            row=[epoch+1,totals[0].item()/seen,100*totals[1].item()/seen,vl,acc,lr,elapsed,val_time,seen/elapsed,peak,cache,skipped]
            writer.writerow(row)
            f.flush()
            if session is None:
                print(args.model,'epoch',epoch+1,'val acc',round(acc,3),'img/s',round(seen/elapsed,2),'peak MiB',round(peak),flush=True)
            times.append((elapsed,val_time))
            input_digests.append(digest.hexdigest())
            if acc>best:
                best,best_epoch=acc,epoch+1
                torch.save(net.state_dict(),out/'best.tmp')
                os.replace(out/'best.tmp',out/'best.pt')
            history.append(row)
            if session is not None:
                session.commit(out,history,input_digests,previous+time.perf_counter()-start)
    fit_time=previous+time.perf_counter()-start
    peak=max(r[9] for r in history)
    cache=max(r[10] for r in history)
    if session is not None:
        session.validating()
    net.load_state_dict(torch.load(out/'best.pt',map_location=dev,weights_only=True))
    evaluated=vi if not pilot else vi[:200]
    t=time.perf_counter()
    ev=loader(val_set,evaluated,args,args.seed)
    clean=evaluate_shifts(net,ev,dev,out,evaluated)
    eval_time=time.perf_counter()-t
    if not pilot: assert abs(best-clean)<1e-6
    write_json(out/'summary.json',dict(stage=args.stage,model=args.model,seed=args.seed,params=params,
        input_sha256=input_digests,mac_per_image=macs(args.model),best_val_pct=best,best_epoch=best_epoch,fit_seconds=fit_time,
        shift_split='validation',shift_n=len(evaluated),shift_clean_pct=clean,shift_seconds=eval_time,
        peak_alloc_mib=peak,peak_reserved_mib=cache,train_n=len(ti),val_n=len(vi),
        last_epoch_s=times[-1][0],last_val_s=times[-1][1],
        checkpoint_sha256=hashlib.sha256((out/'best.pt').read_bytes()).hexdigest()))

def test(args,out,dev):
    source=Path(args.fit)
    cfg=json.loads((source/'config.json').read_text(encoding='utf-8'))
    summary=json.loads((source/'summary.json').read_text(encoding='utf-8'))
    assert cfg['stage']=='fit' and summary['stage']=='fit' and cfg['source']==source_hash()
    assert hashlib.sha256((source/'best.pt').read_bytes()).hexdigest()==summary['checkpoint_sha256']
    net=TinyViT(cfg['model']).to(dev)
    net.load_state_dict(torch.load(source/'best.pt',map_location=dev,weights_only=True))
    ds=dataset(args.data,False,False,False)
    assert len(ds)==10000
    ids=np.arange(len(ds))
    acc=evaluate_shifts(net,loader(ds,ids,args,cfg['seed']),dev,out,ids)
    write_json(out/'summary.json',dict(stage='test',fit=args.fit,seed=cfg['seed'],model=cfg['model'],
        checkpoint_sha256=summary['checkpoint_sha256'],shift_split='test',shift_n=len(ds),shift_clean_pct=acc))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['pilot','fit','test'])
    p.add_argument('--model',choices=NAMES)
    p.add_argument('--out',required=True)
    p.add_argument('--data',default='data')
    p.add_argument('--fit',help='completed fit folder, test only')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--epochs',type=int)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--lr',type=float,default=5e-4)
    p.add_argument('--fp32',action='store_true')
    p.add_argument('--download',action='store_true')
    p.add_argument('--cpu-ok',action='store_true',help='explicit CPU opt-in')
    args=p.parse_args()
    if args.stage=='test':
        if not args.fit or args.download or args.model: p.error('test needs --fit only, no download or model')
    elif not args.model or args.fit: p.error('pilot/fit need --model and no --fit')
    if args.epochs is None: args.epochs=2 if args.stage=='pilot' else 30
    if not 1<=args.batch<=512 or args.epochs<1 or args.workers<0 or args.lr<=0: p.error('invalid training option')
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dev.type=='cpu' and not args.cpu_ok: p.error('CUDA unavailable. Check environment first.')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    if args.stage=='test': test(args,out,dev)
    else: train(args,out,dev)

if __name__=='__main__': main()
