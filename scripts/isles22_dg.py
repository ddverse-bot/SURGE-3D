import argparse, json, math, os, random, re, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi
from scipy.ndimage import binary_erosion, distance_transform_edt
from tqdm.auto import tqdm

PATCH = 96
CHANNELS = 2
SEEDS_DEFAULT = [1, 2, 3, 4, 5]


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def monai_imports():
    from monai.data import Dataset, DataLoader, list_data_collate
    from monai.transforms import (Compose, CastToTyped, SpatialPadd, RandCropByPosNegLabeld,
        RandFlipd, RandAffined, RandGaussianNoised, RandGaussianSmoothd,
        RandAdjustContrastd, RandScaleIntensityd, RandShiftIntensityd)
    from monai.inferers import sliding_window_inference
    from monai.losses import DiceCELoss
    from monai.networks.nets import DynUNet
    return locals()


def make_model(device):
    DynUNet = monai_imports()["DynUNet"]
    return DynUNet(
        spatial_dims=3, in_channels=2, out_channels=2,
        kernel_size=[3, 3, 3, 3, 3], strides=[1, 2, 2, 2, 2],
        upsample_kernel_size=[2, 2, 2, 2],
        norm_name=("INSTANCE", {"affine": True}),
        deep_supervision=True, deep_supr_num=2, res_block=True,
    ).to(device)


def seg_loss_fn():
    return monai_imports()["DiceCELoss"](
        to_onehot_y=True, softmax=True, include_background=False,
        batch=True, lambda_ce=1.0, lambda_dice=1.0)


def unpack_logits(out):
    # DynUNet deep supervision: training returns (B, heads, C, D, H, W).
    return out[:, 0] if out.ndim == 6 else out


def loss_with_ds(out, y, loss_fn):
    if out.ndim == 6:
        weights = [1.0, 0.5, 0.25][:out.shape[1]]
        return sum(w * loss_fn(out[:, i].float(), y) for i, w in enumerate(weights)) / sum(weights)
    return loss_fn(out.float(), y)


# ------------------------------ DG method cores ------------------------------
class RandConv3d(nn.Module):
    """Per-sample random 3-D convolution; identity in eval mode."""
    def __init__(self, variant="mix", p_orig=.5, kernels=(1, 3, 5, 7), standardize=True):
        super().__init__()
        self.variant, self.p_orig = variant, p_orig
        self.kernels, self.standardize = kernels, standardize

    def one(self, x):
        if self.variant == "img" and torch.rand((), device=x.device) < self.p_orig:
            return x
        k = self.kernels[int(torch.randint(len(self.kernels), (1,), device=x.device))]
        c = x.shape[1]
        if self.standardize:
            mu = x.mean((2, 3, 4), keepdim=True)
            sd = x.std((2, 3, 4), keepdim=True).clamp_min(1e-6)
            z = (x - mu) / sd
        else:
            mu, sd, z = 0., 1., x
        weight = torch.randn(c, c, k, k, k, device=x.device, dtype=x.dtype) / math.sqrt(c * k**3)
        y = F.conv3d(z, weight, padding=k // 2)
        if self.standardize:
            y = y * sd + mu
        if self.variant == "mix":
            a = torch.rand((), device=x.device)
            y = a * x + (1 - a) * y
        return y

    def forward(self, x):
        if not self.training:
            return x
        return torch.cat([self.one(x[i:i+1]) for i in range(x.shape[0])], 0)


def randconv_consistency(logits, lam):
    if len(logits) < 2 or lam == 0:
        return logits[0].new_zeros(())
    logps = [F.log_softmax(z.float(), dim=1) for z in logits]
    mean_p = torch.stack([z.exp() for z in logps]).mean(0).clamp_min(1e-8)
    log_mean = mean_p.log()
    return lam * sum((p.exp() * (p - log_mean)).sum(1).mean() for p in logps)


def mixstyle_3d(x, alpha=.1, eps=1e-6):
    if x.ndim != 5:
        raise ValueError(f"Expected B,C,D,H,W, got {tuple(x.shape)}")
    if x.shape[0] < 2:
        return x
    mu = x.mean((2, 3, 4), keepdim=True).detach()
    sig = (x.var((2, 3, 4), keepdim=True, unbiased=False) + eps).sqrt().detach()
    norm = (x - mu) / sig
    perm = torch.randperm(x.shape[0], device=x.device)
    lam = torch.distributions.Beta(alpha, alpha).sample((x.shape[0],)).to(x.device, x.dtype)
    lam = lam.view(-1, 1, 1, 1, 1)
    return norm * (lam * sig + (1-lam) * sig[perm]) + (lam * mu + (1-lam) * mu[perm])


def install_dynunet_mixstyle(model, layers=(0, 1, 2), alpha=.1, prob=.5):
    """
    DynUNet-specific hooks. Attach to early downsample blocks (not the MSD UNet
    paths). Handles are returned and must be removed after training.
    """
    blocks = list(model.downsamples)
    if not blocks:
        raise RuntimeError("This MONAI DynUNet exposes no downsamples; inspect model.named_modules().")
    handles = []
    for idx in layers:
        if idx < 0 or idx >= len(blocks):
            raise ValueError(f"MixStyle layer {idx} unavailable; DynUNet has {len(blocks)} downsample blocks")
        block = blocks[idx]
        def hook(_module, _inputs, output, alpha=alpha, prob=prob):
            if not _module.training or torch.rand((), device=output.device) >= prob:
                return output
            if not torch.is_tensor(output) or output.ndim != 5:
                raise TypeError(f"MixStyle hook expected a 5-D tensor, got {type(output)}")
            return mixstyle_3d(output, alpha)
        handles.append(block.register_forward_hook(hook))
    return handles


# SLAug: generalised to both DWI and ADC channels. The original foreground
# threshold x>0 is applied independently to each channel; labels define LLA regions.
def trunc_normal(mean, std, k=2.):
    while True:
        z = float(torch.randn(()))
        if abs(z) <= k:
            return mean + std*z


def bezier_map(v, lo, hi, inverse, n=512):
    t = torch.linspace(0, 1, n, device=v.device)
    p = torch.rand(4, device=v.device) * (hi-lo) + lo
    y0, y3 = (hi, lo) if inverse else (lo, hi)
    b0, b1, b2, b3 = (1-t)**3, 3*(1-t)**2*t, 3*(1-t)*t**2, t**3
    xs = (b0*lo + b1*p[0] + b2*p[2] + b3*hi).sort().values
    ys = (b0*y0 + b1*p[1] + b2*p[3] + b3*y3).sort(descending=inverse).values
    ix = torch.bucketize(v, xs).clamp(1, n-1)
    x0, x1 = xs[ix-1], xs[ix]
    w = ((v-x0)/(x1-x0).clamp_min(1e-8)).clamp(0, 1)
    return ys[ix-1] + w*(ys[ix]-ys[ix-1])


class SLAug:
    def __init__(self, sigma1=.1, sigma2=.5, p_inv=.5, min_vox=16):
        self.s1, self.s2, self.p_inv, self.min_vox = sigma1, sigma2, p_inv, min_vox

    def region_transform(self, vol, mask, inverse):
        vals = vol[mask]
        if vals.numel() < self.min_vox or float(vals.max()-vals.min()) < 1e-6:
            return None
        lo, hi = vals.min(), vals.max()
        mapped = bezier_map(vals, float(lo), float(hi), inverse)
        return trunc_normal(1., self.s1)*mapped + trunc_normal(0., self.s2)

    @torch.no_grad()
    def gla(self, x):
        out = x.clone()
        for b in range(x.shape[0]):
            for c in range(x.shape[1]):
                mask = x[b, c] > 0
                v = self.region_transform(x[b, c], mask, False)
                if v is not None: out[b, c][mask] = v
        return out

    @torch.no_grad()
    def lla(self, x, y):
        out = x.clone()
        for b in range(x.shape[0]):
            for c in range(x.shape[1]):
                fg = x[b, c] > 0
                for cls in (0, 1):
                    inv = (torch.rand(()) < (1.0 if cls == 0 else self.p_inv)).item()
                    mask = fg & (y[b, 0] == cls)
                    v = self.region_transform(x[b, c], mask, inv)
                    if v is not None: out[b, c][mask] = v
        return out


def saliency_map(model, x, y, loss_fn, grid=3):
    if grid <= 1:
        return torch.ones((x.shape[0], 1, *x.shape[2:]), device=x.device)
    xin = x.detach().clone().requires_grad_(True)
    with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=x.is_cuda):
        out = model(xin)
    loss = loss_with_ds(out, y, loss_fn)
    grad, = torch.autograd.grad(loss, xin)
    g = grad.float().norm(dim=1, keepdim=True)
    if not torch.isfinite(g).all() or float(g.max()) == 0:
        return torch.ones_like(g)
    sm = F.interpolate(F.adaptive_avg_pool3d(g, grid), size=x.shape[2:], mode="trilinear", align_corners=False)
    mn, mx = sm.amin((2,3,4), keepdim=True), sm.amax((2,3,4), keepdim=True)
    return ((sm-mn)/(mx-mn).clamp_min(1e-12)).detach()


# ------------------------------ data and preprocessing ----------------------
def discover_isles(data_dir):
    pat = re.compile(r"(sub-strokecase\d+)_ses-(\d+)_(dwi|adc|msk|mask)\.nii(?:\.gz)?$", re.I)
    found = {}
    for f in Path(data_dir).rglob("*.nii*"):
        m = pat.search(f.name)
        if m:
            key = (m.group(1), m.group(2))
            found.setdefault(key, {})[m.group(3).lower().replace("mask", "msk")] = str(f)
    return [dict(id=f"{s}_ses-{ses}", subject=s, dwi=d["dwi"], adc=d["adc"], label=d["msk"])
            for (s, ses), d in sorted(found.items()) if all(k in d for k in ("dwi", "adc", "msk"))]


def prepare_cache(cases, cache_dir, spacing=2.0):
    import nibabel as nib
    from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd, ResampleToMatchd
    cache_dir = Path(cache_dir) / f"sp{spacing}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pre = Compose([
        LoadImaged(keys=["dwi","adc","label"], image_only=True),
        EnsureChannelFirstd(keys=["dwi","adc","label"]),
        Orientationd(keys=["dwi","adc","label"], axcodes="RAS"),
        Spacingd(keys=["dwi"], pixdim=(spacing,)*3, mode="bilinear"),
        ResampleToMatchd(keys=["adc","label"], key_dst="dwi", mode=("bilinear","nearest")),
    ])
    for c in tqdm(cases, desc="ISLES preprocessing"):
        out = cache_dir / f"{c['id']}.pt"
        if out.exists(): continue
        d = pre({"dwi":c["dwi"],"adc":c["adc"],"label":c["label"]})
        dwi, adc = d["dwi"].as_tensor()[0].float(), d["adc"].as_tensor()[0].float()
        lab = d["label"].as_tensor()[0] > .5
        brain = (dwi > 0) | (adc > 0)
        if int(brain.sum()) < 1000 or int(lab.sum()) == 0:
            print("Skipping invalid case:", c["id"]); continue
        idx = torch.nonzero(brain)
        mn = (idx.min(0).values-4).clamp(min=0)
        mx = torch.minimum(idx.max(0).values+5, torch.tensor(brain.shape))
        sl = tuple(slice(int(a),int(b)) for a,b in zip(mn,mx))
        dwi, adc, lab, brain = dwi[sl], adc[sl], lab[sl], brain[sl]
        chans=[]
        for vol in (dwi,adc):
            valid = brain & (vol > 0)
            vals = vol[valid if int(valid.sum()) > 1000 else brain]
            chans.append(((vol-float(vals.mean()))/(float(vals.std())+1e-6)).clamp(-5,5)*brain)
        torch.save({"image":torch.stack(chans).half(),"label":lab[None].to(torch.uint8)},out)
    return cache_dir


def load_split(split_file, cases):
    split = json.load(open(split_file, encoding="utf-8"))
    byid = {c["id"]:c for c in cases}
    absent = [i for part in ("train","val","test") for i in split[part] if i not in byid]
    if absent: raise RuntimeError(f"{len(absent)} IDs in split not found in data; first: {absent[:5]}")
    sets = {k:set(split[k]) for k in ("train","val","test")}
    assert not (sets["train"]&sets["val"] or sets["train"]&sets["test"] or sets["val"]&sets["test"])
    return {k:[byid[i] for i in split[k]] for k in ("train","val","test")}


def read_cached(cache_dir, case):
    d = torch.load(Path(cache_dir)/f"{case['id']}.pt", map_location="cpu", weights_only=True)
    return {"image":d["image"],"label":d["label"],"id":case["id"]}


def make_train_loader(train_cases, cache_dir, seed, batch_size=2, num_samples=1, workers=0):
    M=monai_imports()
    train_data=[read_cached(cache_dir,c) for c in train_cases]
    keys=["image","label"]
    tf=M["Compose"]([
        M["CastToTyped"](keys=keys,dtype=(torch.float32,torch.long)),
        M["SpatialPadd"](keys=keys,spatial_size=(PATCH,)*3),
        M["RandCropByPosNegLabeld"](keys=keys,label_key="label",spatial_size=(PATCH,)*3,
                                  pos=2,neg=1,num_samples=num_samples),
        M["RandAffined"](keys=keys,prob=.3,rotate_range=(.35,)*3,scale_range=(.15,)*3,
                         mode=("bilinear","nearest"),padding_mode="border"),
        M["RandFlipd"](keys=keys,prob=.5,spatial_axis=0),
        M["RandFlipd"](keys=keys,prob=.5,spatial_axis=1),
        M["RandFlipd"](keys=keys,prob=.5,spatial_axis=2),
        M["RandGaussianNoised"](keys="image",prob=.15,std=.05),
        M["RandGaussianSmoothd"](keys="image",prob=.1,sigma_x=(.5,1.),sigma_y=(.5,1.),sigma_z=(.5,1.)),
        M["RandAdjustContrastd"](keys="image",prob=.15,gamma=(.7,1.5)),
        M["RandScaleIntensityd"](keys="image",factors=.25,prob=.15),
        M["RandShiftIntensityd"](keys="image",offsets=.1,prob=.15),
    ])
    tf.set_random_state(seed)
    ds=M["Dataset"](train_data,tf)
    gen=torch.Generator().manual_seed(seed)
    sampler=torch.utils.data.RandomSampler(ds,replacement=True,num_samples=100*batch_size)
    return M["DataLoader"](ds,batch_size=batch_size,sampler=sampler,num_workers=workers,
                           collate_fn=M["list_data_collate"],persistent_workers=workers>0)


# -------------------------------- inference / metrics ------------------------
@torch.no_grad()
def infer(model, image, device, overlap=.5):
    swi=monai_imports()["sliding_window_inference"]
    model.eval()
    with torch.autocast("cuda",dtype=torch.float16,enabled=(device.type=="cuda")):
        logits=swi(image[None].to(device),(PATCH,)*3,4,model,overlap=overlap,mode="gaussian")
    return torch.softmax(unpack_logits(logits).float(),1)[0]


def dice_score(p,g):
    if int(g.sum())==0: return float("nan")
    return float(2*(p&g).sum()/(p.sum()+g.sum()).clamp_min(1))


def surface_scores(pred, gt, spacing=(2.,2.,2.), tol=2.):
    if not pred.any() or not gt.any(): return float("nan"),float("nan"),float("nan")
    ps=pred & ~binary_erosion(pred,border_value=1)
    gs=gt & ~binary_erosion(gt,border_value=1)
    d1=distance_transform_edt(~gs,sampling=spacing)[ps]
    d2=distance_transform_edt(~ps,sampling=spacing)[gs]
    ds=np.r_[d1,d2]
    return float(np.percentile(ds,95)),float(ds.mean()),float((ds<=tol).mean())


def binary_ece(prob, target, bins=15):
    p=prob.reshape(-1).float(); y=target.reshape(-1).float()
    edges=torch.linspace(0,1,bins+1,device=p.device)
    ece=p.new_zeros(())
    for i in range(bins):
        mask=(p>=edges[i]) & (p<(edges[i+1] if i<bins-1 else edges[i+1]+1e-6))
        if mask.any(): ece += mask.float().mean()*(p[mask].mean()-y[mask].mean()).abs()
    return float(ece)


@torch.no_grad()
def evaluate_cached(model, cases, cache_dir, device, dataset_name):
    rows=[]
    for c in tqdm(cases,desc=f"evaluate {dataset_name}"):
        d=read_cached(cache_dir,c); gt=d["label"][0].bool().to(device)
        probs=infer(model,d["image"].float(),device)
        pred=probs[1]>=.5
        hd,asd,nsd=surface_scores(pred.cpu().numpy(),gt.cpu().numpy())
        rows.append(dict(case=c["id"],dice=dice_score(pred,gt),
            iou=float((pred & gt).sum()/(pred|gt).sum().clamp_min(1)),
            precision=float((pred & gt).sum()/pred.sum().clamp_min(1)),
            recall=float((pred & gt).sum()/gt.sum().clamp_min(1)),
            hd95=hd,asd=asd,nsd=nsd,ece=binary_ece(probs[1],gt)))
    return pd.DataFrame(rows)


def discover_soop(soop_dir):
    root=Path(soop_dir); out=[]
    for mask in sorted(root.rglob("*_space-TRACE_desc-lesionAcute_mask.nii*")):
        # expected derivatives/lesion_masks/sub-X/dwi/sub-X_space-TRACE_desc-lesionAcute_mask.nii.gz
        sub=mask.name.split("_space-")[0]
        dwi= root/sub/"dwi"/f"{sub}_rec-TRACE_dwi.nii.gz"
        adc= root/sub/"dwi"/f"{sub}_rec-ADC_dwi.nii.gz"
        if dwi.exists() and adc.exists():
            out.append(dict(id=sub,dwi=str(dwi),adc=str(adc),label=str(mask)))
    return out


def prepare_soop_case(case, spacing=2.0):
    from monai.transforms import Compose,LoadImaged,EnsureChannelFirstd,Orientationd,Spacingd,ResampleToMatchd
    keys=["dwi","adc","label"]
    pre=Compose([LoadImaged(keys=keys,image_only=True),EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys,axcodes="RAS"),Spacingd(keys=["dwi"],pixdim=(spacing,)*3,mode="bilinear"),
        ResampleToMatchd(keys=["adc","label"],key_dst="dwi",mode=("bilinear","nearest"))])
    d=pre({k:case[k] for k in keys})
    dwi,adc=d["dwi"].as_tensor()[0].float(),d["adc"].as_tensor()[0].float()
    lab=d["label"].as_tensor()[0]>.5; brain=(dwi>0)|(adc>0)
    idx=torch.nonzero(brain)
    if idx.numel()==0: raise RuntimeError(f"Empty brain mask: {case['id']}")
    mn=(idx.min(0).values-4).clamp(min=0); mx=torch.minimum(idx.max(0).values+5,torch.tensor(brain.shape))
    sl=tuple(slice(int(a),int(b)) for a,b in zip(mn,mx))
    dwi,adc,lab,brain=dwi[sl],adc[sl],lab[sl],brain[sl]
    imgs=[]
    for v in (dwi,adc):
        valid=brain&(v>0); vals=v[valid if int(valid.sum())>1000 else brain]
        imgs.append(((v-float(vals.mean()))/(float(vals.std())+1e-6)).clamp(-5,5)*brain)
    return torch.stack(imgs),lab


@torch.no_grad()
def evaluate_soop(model, cases, device):
    rows=[]
    for c in tqdm(cases,desc="evaluate SOOP"):
        img,gt=prepare_soop_case(c)
        gt=gt.to(device); probs=infer(model,img,device); pred=probs[1]>=.5
        hd,asd,nsd=surface_scores(pred.cpu().numpy(),gt.cpu().numpy(),spacing=(2.,2.,2.))
        rows.append(dict(case=c["id"],dice=dice_score(pred,gt),
            iou=float((pred & gt).sum()/(pred|gt).sum().clamp_min(1)),
            precision=float((pred & gt).sum()/pred.sum().clamp_min(1)),
            recall=float((pred & gt).sum()/gt.sum().clamp_min(1)),
            hd95=hd,asd=asd,nsd=nsd,ece=binary_ece(probs[1],gt)))
    return pd.DataFrame(rows)


# -------------------------------- training ------------------------------------
def train(args):
    if not torch.cuda.is_available(): raise RuntimeError("CUDA GPU required for training.")
    device=torch.device("cuda"); seed_all(args.seed)
    run_root=Path(args.run_root); run_root.mkdir(parents=True,exist_ok=True)
    cases=discover_isles(args.data_dir)
    if not cases: raise FileNotFoundError(f"No ISLES cases discovered under {args.data_dir}")
    cache_dir=Path(args.cache_dir)/f"sp{args.spacing}"
    if args.preprocess or not cache_dir.exists():
        cache_dir=prepare_cache(cases,args.cache_dir,args.spacing)
    split_file=Path(args.split_file) if args.split_file else run_root/"splits"/"split_isles22.json"
    if not split_file.exists(): raise FileNotFoundError(f"Expected existing split JSON: {split_file}")
    files=load_split(split_file,cases)
    # Only train/val partitions enter training. Test is held out.
    train_cases, val_cases=files["train"],files["val"]
    print("split:",{k:len(v) for k,v in files.items()},"| cache:",cache_dir)
    M=monai_imports(); model=make_model(device); loss_fn=seg_loss_fn()
    method=args.method
    if method=="randconv":
        aug=RandConv3d(args.rc_variant,args.p_orig,standardize=True).to(device)
        n_views=args.n_aug
    elif method=="mixstyle":
        handles=install_dynunet_mixstyle(model,tuple(args.layers),args.alpha,args.mix_prob)
    else:
        aug=SLAug(args.sigma1,args.sigma2)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-5)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
    scaler=torch.amp.GradScaler("cuda")
    tag=f"{method.upper()}_ISLES_s{args.seed}"
    out=Path(args.out_dir) if args.out_dir else run_root/"checkpoints"/tag
    out.mkdir(parents=True,exist_ok=True)
    last,best_path=out/"last.pt",out/"best.pt"
    start,best,logs=0,-1.,[]
    if last.exists() and not args.restart:
        ck=torch.load(last,map_location=device,weights_only=False)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["opt"])
        scheduler.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start,best,logs=ck["epoch"]+1,ck["best"],ck["log"]
        print("Resuming at epoch",start)
    config=vars(args).copy(); config.update({"method":method,"split_file":str(split_file),"cache_dir":str(cache_dir)})
    json.dump(config,open(out/"config.json","w"),indent=2,default=str)
    if method == "randconv":
        loader_batch, crop_samples = 1, 2
    elif method == "mixstyle":
        # MixStyle needs at least two independently sampled source patches per batch.
        loader_batch, crop_samples = max(2, args.batch_size), 1
    else:
        loader_batch, crop_samples = 1, 2
    loader=make_train_loader(train_cases,cache_dir,args.seed,batch_size=loader_batch,
                             num_samples=crop_samples,workers=args.workers)
    handles=locals().get("handles",[])
    try:
        for ep in range(start,args.epochs):
            model.train(); t0=time.time(); losses=[]; conses=[]
            for batch in loader:
                x=batch["image"].to(device).float(); y=batch["label"].to(device).long()
                optimizer.zero_grad(set_to_none=True)
                if method=="randconv":
                    views=torch.cat([aug(x) for _ in range(n_views)],0)
                    with torch.autocast("cuda",dtype=torch.float16):
                        out_all=model(views)
                    # split batch dimension after selecting full-resolution deep-supervision head
                    logits=unpack_logits(out_all)
                    chunks=logits.chunk(n_views,dim=0)
                    task=loss_fn(chunks[0].float(),y)
                    cons=randconv_consistency(chunks,args.lam)
                    loss=task+cons
                elif method=="slaug":
                    xg,xl=aug.gla(x),aug.lla(x,y)
                    if args.variant=="gla": xs=xg; ys=y
                    elif args.variant=="lla": xs=xl; ys=y
                    elif args.variant=="no_sbf": xs=torch.cat([xg,xl]); ys=y.repeat(2,1,1,1,1)
                    else:
                        sal=saliency_map(model,xg,y,loss_fn,args.grid)
                        xs=torch.cat([xg,sal*xg+(1-sal)*xl]); ys=y.repeat(2,1,1,1,1)
                    with torch.autocast("cuda",dtype=torch.float16): model_output=model(xs)
                    loss=loss_with_ds(model_output,ys,loss_fn); cons=x.new_zeros(())
                else:
                    with torch.autocast("cuda",dtype=torch.float16): model_output=model(x)
                    loss=loss_with_ds(model_output,y,loss_fn); cons=x.new_zeros(())
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                losses.append(float(loss.detach())); conses.append(float(cons.detach()))
            scheduler.step()
            rec={"epoch":ep+1,"loss":float(np.mean(losses)),"consistency":float(np.mean(conses)),
                 "seconds":time.time()-t0}
            if (ep+1)%args.val_interval==0 or ep+1==args.epochs:
                model.eval(); vals=[]
                for c in tqdm(val_cases,desc="validation",leave=False):
                    d=read_cached(cache_dir,c); gt=d["label"][0].bool().to(device)
                    probs=infer(model,d["image"].float(),device); vals.append(dice_score(probs[1]>=.5,gt))
                rec["val_dice"]=float(np.nanmean(vals))
                if rec["val_dice"]>best:
                    best=rec["val_dice"]; torch.save(model.state_dict(),best_path)
            logs.append(rec)
            torch.save({"model":model.state_dict(),"opt":optimizer.state_dict(),"sched":scheduler.state_dict(),
                        "scaler":scaler.state_dict(),"epoch":ep,"best":best,"log":logs},last)
            print(f"{tag} epoch {ep+1}/{args.epochs} loss={rec['loss']:.4f} "
                  f"val_dice={rec.get('val_dice',float('nan')):.4f}")
        json.dump(logs,open(out/"log.json","w"),indent=2)
    finally:
        for h in handles: h.remove()


def evaluate(args):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_root=Path(args.run_root); cases=discover_isles(args.data_dir) if args.eval_isles else []
    if args.eval_isles:
        cache_dir=Path(args.cache_dir)/f"sp{args.spacing}"
        split_file=Path(args.split_file) if args.split_file else run_root/"splits"/"split_isles22.json"
        files=load_split(split_file,cases); eval_cases=files["test"]
    soop_cases=discover_soop(args.soop_dir) if args.eval_soop else []
    if args.eval_soop and not soop_cases: raise FileNotFoundError(f"No SOOP DWI/ADC/mask triples found under {args.soop_dir}")
    summaries=[]
    for seed in args.seeds:
        ckpt=Path(args.checkpoint_dir) / f"{args.method.upper()}_ISLES_s{seed}" / "best.pt"
        if not ckpt.exists(): raise FileNotFoundError(f"Checkpoint missing: {ckpt}")
        model=make_model(device); state=torch.load(ckpt,map_location=device,weights_only=True); model.load_state_dict(state); model.eval()
        if args.eval_isles:
            df=evaluate_cached(model,eval_cases,cache_dir,device,"ISLES-test")
            out=run_root/"results"; out.mkdir(parents=True,exist_ok=True)
            df.to_csv(out/f"{args.method}_s{seed}_isles_test.csv",index=False)
            summaries.append({"method":args.method,"seed":seed,"dataset":"ISLES-test","n":len(df),
                              **df.mean(numeric_only=True).to_dict()})
        if args.eval_soop:
            df=evaluate_soop(model,soop_cases,device)
            out=run_root/"results"; out.mkdir(parents=True,exist_ok=True)
            df.to_csv(out/f"{args.method}_s{seed}_soop.csv",index=False)
            summaries.append({"method":args.method,"seed":seed,"dataset":"SOOP","n":len(df),
                              **df.mean(numeric_only=True).to_dict()})
        del model; torch.cuda.empty_cache()
    pd.DataFrame(summaries).to_csv(run_root/"results"/f"{args.method}_summary.csv",index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


def selftest():
    torch.manual_seed(0)
    x=torch.randn(4,2,16,16,16)
    for variant in ("mix","img"):
        aug=RandConv3d(variant).train(); y=aug(x)
        assert y.shape==x.shape and torch.isfinite(y).all()
        aug.eval(); assert torch.equal(aug(x),x)
    y=mixstyle_3d(x); assert y.shape==x.shape and torch.isfinite(y).all()
    assert torch.equal(mixstyle_3d(x[:1]),x[:1])
    sl=SLAug(); m=torch.randint(0,2,(4,1,16,16,16))
    assert sl.gla(x).shape==x.shape and sl.lla(x,m).shape==x.shape
    print("ISLES DG core self-tests passed")


def parser():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="cmd",required=True)
    sub.add_parser("selftest")
    t=sub.add_parser("train")
    t.add_argument("--method",choices=["randconv","mixstyle","slaug"],required=True)
    t.add_argument("--data-dir",required=True); t.add_argument("--run-root",required=True)
    t.add_argument("--cache-dir",required=True); t.add_argument("--split-file")
    t.add_argument("--out-dir"); t.add_argument("--seed",type=int,default=1)
    t.add_argument("--epochs",type=int,default=100); t.add_argument("--val-interval",type=int,default=10)
    t.add_argument("--spacing",type=float,default=2.0); t.add_argument("--preprocess",action="store_true")
    t.add_argument("--batch-size",type=int,default=2); t.add_argument("--workers",type=int,default=0)
    t.add_argument("--lr",type=float,default=3e-4); t.add_argument("--restart",action="store_true")
    # RandConv
    t.add_argument("--rc-variant",choices=["mix","img"],default="mix")
    t.add_argument("--p-orig",type=float,default=.5); t.add_argument("--lam",type=float,default=10.)
    t.add_argument("--n-aug",type=int,default=3)
    # MixStyle
    t.add_argument("--layers",type=int,nargs="+",default=[0,1,2])
    t.add_argument("--alpha",type=float,default=.1); t.add_argument("--mix-prob",type=float,default=.5)
    # SLAug
    t.add_argument("--variant",choices=["full","no_sbf","gla","lla"],default="full")
    t.add_argument("--grid",type=int,default=3); t.add_argument("--sigma1",type=float,default=.1)
    t.add_argument("--sigma2",type=float,default=.5)
    e=sub.add_parser("eval")
    e.add_argument("--method",choices=["randconv","mixstyle","slaug"],required=True)
    e.add_argument("--seeds",type=int,nargs="+",default=SEEDS_DEFAULT)
    e.add_argument("--run-root",required=True); e.add_argument("--checkpoint-dir",required=True)
    e.add_argument("--data-dir"); e.add_argument("--cache-dir"); e.add_argument("--split-file")
    e.add_argument("--soop-dir"); e.add_argument("--eval-isles",action="store_true")
    e.add_argument("--eval-soop",action="store_true"); e.add_argument("--spacing",type=float,default=2.)
    return ap


if __name__=="__main__":
    args=parser().parse_args()
    if args.cmd=="selftest": selftest()
    elif args.cmd=="train": train(args)
    else: evaluate(args)

