import os, glob, random, argparse
import numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageOps
from skimage.color import rgb2lab, lab2rgb
import segmentation_models_pytorch as smp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_ab_bins(grid=10):
    vals = np.arange(-110, 111, grid)
    keep = []
    for av in vals:
        for bv in vals:
            for Lv in (20., 50., 80.):
                rgb = lab2rgb(np.array([[[Lv, av, bv]]], dtype=np.float64))[0, 0]
                if rgb.min() >= -1e-3 and rgb.max() <= 1 + 1e-3:
                    keep.append([av, bv]); break
    return np.array(keep, dtype=np.float32)


def soft_encode(ab_lr, bins, sigma, K, device, Q):
    B, _, h, w = ab_lr.shape
    flat = ab_lr.permute(0, 2, 3, 1).reshape(-1, 2).to(device)
    d2 = torch.cdist(flat, bins)
    vals, idx = torch.topk(d2, K, dim=1, largest=False)
    wts = torch.exp(-(vals ** 2) / (2 * sigma ** 2)); wts /= wts.sum(1, keepdim=True)
    soft = torch.zeros(flat.size(0), Q, device=device)
    soft.scatter_(1, idx, wts)
    return soft.reshape(B, h, w, Q).permute(0, 3, 1, 2).contiguous()


def rebalanced_ce(logits, soft, weights):
    logp = F.log_softmax(logits, dim=1)
    ce = -(soft * logp).sum(1)
    wmap = weights[soft.argmax(1)]
    return (wmap * ce).mean()


@torch.no_grad()
def decode_rgb(logits, Lr, bins, T=0.38):
    prob = F.softmax(logits.float() / T, dim=1)
    ab = torch.einsum('bqhw,qc->bchw', prob, bins)
    lab = torch.cat([Lr.to(ab.device), ab], dim=1)
    return [np.clip(lab2rgb(lab[i].permute(1, 2, 0).cpu().numpy()), 0, 1)
            for i in range(lab.size(0))]


@torch.no_grad()
def compute_weights(loader, bins, Q, device, lam=0.5, loss_res=64, n_batches=50):
    counts = torch.zeros(Q, device=device)
    for i, (_, ab, _) in enumerate(loader):
        ab_s = F.interpolate(ab, size=loss_res).to(device)
        idx = torch.cdist(ab_s.permute(0, 2, 3, 1).reshape(-1, 2), bins).argmin(1)
        counts += torch.bincount(idx, minlength=Q).float()
        if i >= n_batches:
            break
    p = counts / counts.sum()
    w = 1.0 / ((1 - lam) * p + lam / Q)
    return w / (p * w).sum()


class FaceColorDS(Dataset):
    def __init__(self, paths, size, train=False):
        self.paths, self.size, self.train = paths, size, train

    def __len__(self): return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB").resize((self.size, self.size), Image.BICUBIC)
        except Exception:
            img = Image.new("RGB", (self.size, self.size))
        if self.train and random.random() < 0.5:
            img = ImageOps.mirror(img)
        arr = np.asarray(img).astype("float32") / 255.0
        lab = rgb2lab(arr).astype("float32")
        L, ab = lab[:, :, 0:1], lab[:, :, 1:3]
        Ln = torch.from_numpy(L / 50.0 - 1.0).permute(2, 0, 1)
        ab = torch.from_numpy(ab).permute(2, 0, 1)
        Lr = torch.from_numpy(L).permute(2, 0, 1)
        return Ln.repeat(3, 1, 1), ab, Lr


def save_preview(model, loader, bins, device, path, n=4):
    model.eval()
    L3, ab, Lr = next(iter(loader))
    with torch.no_grad():
        logits = model(L3[:n].to(device))
    outs = decode_rgb(logits, Lr[:n], bins)
    H, W = Lr.shape[-2], Lr.shape[-1]
    fig, axs = plt.subplots(n, 3, figsize=(9, 3 * n))
    for i in range(n):
        gray = np.clip(lab2rgb(torch.cat([Lr[i], torch.zeros(2, H, W)], 0).permute(1, 2, 0).numpy()), 0, 1)
        gt = np.clip(lab2rgb(torch.cat([Lr[i], ab[i]], 0).permute(1, 2, 0).numpy()), 0, 1)
        for j, (im, t) in enumerate([(gray, "input"), (outs[i], "pred"), (gt, "gt")]):
            axs[i, j].imshow(im); axs[i, j].axis("off")
            if i == 0: axs[i, j].set_title(t)
    plt.tight_layout(); plt.savefig(path, dpi=90); plt.close()
    model.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="./runs/teacher")
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--loss_res", type=int, default=64)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--encoder", default="tu-resnet34")
    ap.add_argument("--max_images", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    sigma, K, lam = 5.0, 5, 0.5

    bins = torch.from_numpy(build_ab_bins(10)).to(device); Q = bins.shape[0]
    print(f"[bins] Q={Q}", flush=True)

    exts = ("*.jpg", "*.jpeg", "*.png", "*.webp")
    paths = []
    for e in exts:
        paths += glob.glob(os.path.join(args.data_dir, "**", e), recursive=True)
    random.seed(42); random.shuffle(paths)
    if args.max_images > 0:
        paths = paths[:args.max_images]
    val_paths, train_paths = paths[:500], paths[500:]
    print(f"[data] train={len(train_paths)} val={len(val_paths)}", flush=True)

    tl = DataLoader(FaceColorDS(train_paths, args.img_size, True), args.batch, shuffle=True,
                    num_workers=args.num_workers, pin_memory=True, drop_last=True,
                    persistent_workers=args.num_workers > 0)
    vl = DataLoader(FaceColorDS(val_paths, args.img_size, False), args.batch, shuffle=False,
                    num_workers=2, pin_memory=True)

    model = smp.Unet(args.encoder, encoder_weights="imagenet",
                     in_channels=3, classes=Q, activation=None).to(device)
    try:
        model.encoder.model.set_grad_checkpointing(False)
        print("[vram] gradient checkpointing OFF", flush=True)
    except Exception:
        pass
    nparams = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] {args.encoder}, {Q}-bin head, {nparams:.1f}M params (~{nparams*4:.0f}MB fp32)", flush=True)

    print("[weights] computing class-rebalancing weights ...", flush=True)
    weights = compute_weights(tl, bins, Q, device, lam, args.loss_res)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler()
    start_ep, best = 1, 1e9
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start_ep = ck["epoch"] + 1; best = ck.get("best", 1e9)
        if "weights" in ck: weights = ck["weights"].to(device)
        if "bins" in ck: bins = ck["bins"].to(device)
        print(f"[resume] {args.resume} -> epoch {start_ep}", flush=True)

    for ep in range(start_ep, args.epochs + 1):
        model.train(); run = 0.0; opt.zero_grad()
        for it, (L3, ab, _) in enumerate(tl):
            L3 = L3.to(device, non_blocking=True)
            with torch.cuda.amp.autocast():
                logits = model(L3)
            logits_s = F.interpolate(logits, size=args.loss_res, mode='bilinear', align_corners=False).float()
            with torch.no_grad():
                ab_s = F.interpolate(ab, size=args.loss_res, mode='bilinear', align_corners=False)
                soft = soft_encode(ab_s, bins, sigma, K, device, Q)
            loss = rebalanced_ce(logits_s, soft, weights) / args.accum
            scaler.scale(loss).backward()
            if (it + 1) % args.accum == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad()
            run += loss.item() * args.accum * L3.size(0)
            if it % 200 == 0:
                print(f"  ep{ep} it{it}/{len(tl)} loss {loss.item()*args.accum:.4f}", flush=True)
        tr = run / len(train_paths)

        model.eval(); vrun = 0.0
        with torch.no_grad():
            for L3, ab, _ in vl:
                with torch.cuda.amp.autocast():
                    logits = model(L3.to(device))
                logits_s = F.interpolate(logits, size=args.loss_res, mode='bilinear', align_corners=False).float()
                ab_s = F.interpolate(ab, size=args.loss_res, mode='bilinear', align_corners=False)
                soft = soft_encode(ab_s, bins, sigma, K, device, Q)
                vrun += rebalanced_ce(logits_s, soft, weights).item() * L3.size(0)
        va = vrun / len(val_paths)
        print(f"[epoch {ep}] train {tr:.4f} | val {va:.4f}", flush=True)

        ck = {"epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(),
              "best": best, "bins": bins.cpu(), "weights": weights.cpu(),
              "encoder": args.encoder, "Q": Q}
        torch.save(ck, os.path.join(args.out_dir, "teacher_last.pth"))
        if va < best:
            best = va; ck["best"] = best
            torch.save(ck, os.path.join(args.out_dir, "teacher_best.pth"))
        if ep % 2 == 0:
            save_preview(model, vl, bins, device, os.path.join(args.out_dir, f"preview_ep{ep}.png"))


if __name__ == "__main__":
    main()
