import os, glob, random, argparse
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
from train_colorizer import FaceColorDS, soft_encode, rebalanced_ce, save_preview


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--teacher", default="./runs/teacher/teacher_best.pth")
    ap.add_argument("--out_dir", default="./runs/student")
    ap.add_argument("--student_encoder", default="mobilenet_v2")
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--loss_res", type=int, default=64)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--T_kd", type=float, default=2.0)     # distillation temperature
    ap.add_argument("--alpha", type=float, default=0.8)    # weight on KD vs hard loss
    ap.add_argument("--max_images", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    sigma, K = 5.0, 5

    # --- load frozen teacher + its bins/weights ---
    ck = torch.load(args.teacher, map_location=device)
    bins = ck["bins"].to(device); Q = ck["Q"]; weights = ck["weights"].to(device); tenc = ck["encoder"]
    teacher = smp.Unet(tenc, encoder_weights=None, in_channels=3, classes=Q, activation=None).to(device)
    teacher.load_state_dict(ck["model"]); teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"[teacher] {tenc}, Q={Q} loaded (frozen)")

    # --- student ---
    student = smp.Unet(args.student_encoder, encoder_weights="imagenet",
                       in_channels=3, classes=Q, activation=None).to(device)
    sp = sum(p.numel() for p in student.parameters()) / 1e6
    print(f"[student] {args.student_encoder} U-Net, {sp:.1f}M params (~{sp*4:.0f}MB fp32)")

    # --- data ---
    exts = ("*.jpg", "*.jpeg", "*.png", "*.webp")
    paths = []
    for e in exts:
        paths += glob.glob(os.path.join(args.data_dir, "**", e), recursive=True)
    random.seed(42); random.shuffle(paths)
    if args.max_images > 0:
        paths = paths[:args.max_images]
    val_paths, train_paths = paths[:500], paths[500:]
    tl = DataLoader(FaceColorDS(train_paths, args.img_size, True), args.batch, shuffle=True,
                    num_workers=args.num_workers, pin_memory=True, drop_last=True,
                    persistent_workers=args.num_workers > 0)
    vl = DataLoader(FaceColorDS(val_paths, args.img_size, False), args.batch, shuffle=False,
                    num_workers=2, pin_memory=True)
    print(f"[data] train={len(train_paths)} val={len(val_paths)}")

    opt = torch.optim.Adam(student.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler()
    start_ep, best = 1, 1e9
    if args.resume and os.path.exists(args.resume):
        rk = torch.load(args.resume, map_location=device)
        student.load_state_dict(rk["model"]); opt.load_state_dict(rk["opt"])
        start_ep = rk["epoch"] + 1; best = rk.get("best", 1e9)
        print(f"[resume] epoch {start_ep}")

    for ep in range(start_ep, args.epochs + 1):
        student.train(); run = 0.0; opt.zero_grad()
        for it, (L3, ab, _) in enumerate(tl):
            L3 = L3.to(device, non_blocking=True)
            with torch.no_grad(), torch.cuda.amp.autocast():
                tlogits = teacher(L3)
            tlogits_s = F.interpolate(tlogits.float(), size=args.loss_res, mode='bilinear', align_corners=False)
            with torch.cuda.amp.autocast():
                slogits = student(L3)
            slogits_s = F.interpolate(slogits, size=args.loss_res, mode='bilinear', align_corners=False).float()

            Tk = args.T_kd
            p_T = F.softmax(tlogits_s / Tk, dim=1)
            logp_S = F.log_softmax(slogits_s / Tk, dim=1)
            kd = (p_T * (p_T.clamp_min(1e-8).log() - logp_S)).sum(1).mean() * (Tk * Tk)

            with torch.no_grad():
                ab_s = F.interpolate(ab, size=args.loss_res, mode='bilinear', align_corners=False)
                soft = soft_encode(ab_s, bins, sigma, K, device, Q)
            hard = rebalanced_ce(slogits_s, soft, weights)

            loss = (args.alpha * kd + (1 - args.alpha) * hard) / args.accum
            scaler.scale(loss).backward()
            if (it + 1) % args.accum == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad()
            run += loss.item() * args.accum * L3.size(0)
            if it % 200 == 0:
                print(f"  ep{ep} it{it}/{len(tl)} loss {loss.item()*args.accum:.4f} (kd {kd.item():.3f} hard {hard.item():.3f})", flush=True)
        tr = run / len(train_paths)

        student.eval(); vrun = 0.0
        with torch.no_grad():
            for L3, ab, _ in vl:
                with torch.cuda.amp.autocast():
                    slogits = student(L3.to(device))
                slogits_s = F.interpolate(slogits.float(), size=args.loss_res, mode='bilinear', align_corners=False)
                ab_s = F.interpolate(ab, size=args.loss_res, mode='bilinear', align_corners=False)
                soft = soft_encode(ab_s, bins, sigma, K, device, Q)
                vrun += rebalanced_ce(slogits_s, soft, weights).item() * L3.size(0)
        va = vrun / len(val_paths)
        print(f"[epoch {ep}] train {tr:.4f} | val {va:.4f}", flush=True)

        sk = {"epoch": ep, "model": student.state_dict(), "opt": opt.state_dict(),
              "best": best, "bins": bins.cpu(), "weights": weights.cpu(),
              "encoder": args.student_encoder, "Q": Q}
        torch.save(sk, os.path.join(args.out_dir, "student_last.pth"))
        if va < best:
            best = va; sk["best"] = best
            torch.save(sk, os.path.join(args.out_dir, "student_best.pth"))
        save_preview(student, vl, bins, device, os.path.join(args.out_dir, f"student_ep{ep}.png"))


if __name__ == "__main__":
    main()
