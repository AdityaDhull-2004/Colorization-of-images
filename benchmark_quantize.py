"""
Benchmark the teacher vs. the distilled student on the validation set
(PSNR / SSIM / LPIPS + model size + CPU latency) and export the compressed
deployable student (fp16, and INT8-ONNX if onnxruntime is available).

    python benchmark_quantize.py --data_dir ./data --n 200
"""
import argparse, glob, random, time, os
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from skimage.color import rgb2lab, lab2rgb
from skimage.metrics import peak_signal_noise_ratio as psnr_fn, structural_similarity as ssim_fn
import segmentation_models_pytorch as smp

try:
    import lpips as lpips_mod
    HAS_LPIPS = True
except Exception:
    HAS_LPIPS = False


def load_model(ckpt, device):
    ck = torch.load(ckpt, map_location=device)
    bins = ck["bins"].to(device); Q = ck["Q"]; enc = ck["encoder"]
    m = smp.Unet(enc, encoder_weights=None, in_channels=3, classes=Q, activation=None).to(device)
    m.load_state_dict(ck["model"]); m.eval()
    return m, bins, ck


@torch.no_grad()
def colorize(model, bins, L3, Lr, ab_res=64, T=0.38):
    logits = model(L3)
    logits = F.interpolate(logits.float(), size=ab_res, mode='bilinear', align_corners=False)
    prob = F.softmax(logits / T, dim=1)
    ab = torch.einsum('bqhw,qc->bchw', prob, bins)
    ab = F.interpolate(ab, size=Lr.shape[-2:], mode='bilinear', align_corners=False)
    lab = torch.cat([Lr, ab], dim=1)[0].permute(1, 2, 0).cpu().numpy()
    return np.clip(lab2rgb(lab), 0, 1).astype("float32")


def prep(path, size, device):
    img = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    arr = np.asarray(img).astype("float32") / 255.0
    L = rgb2lab(arr).astype("float32")[:, :, 0:1]
    Lr = torch.from_numpy(L).permute(2, 0, 1).unsqueeze(0).to(device)
    L3 = torch.from_numpy(L / 50.0 - 1.0).permute(2, 0, 1).unsqueeze(0).repeat(1, 3, 1, 1).to(device)
    return L3, Lr, arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./data")
    ap.add_argument("--teacher", default="./runs/teacher/teacher_best.pth")
    ap.add_argument("--student", default="./runs/student/student_best.pth")
    ap.add_argument("--out_dir", default="./runs/deploy")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    teacher, tbins, tck = load_model(args.teacher, device)
    student, sbins, sck = load_model(args.student, device)

    exts = ("*.jpg", "*.jpeg", "*.png", "*.webp")
    paths = []
    for e in exts:
        paths += glob.glob(os.path.join(args.data_dir, "**", e), recursive=True)
    random.seed(42); random.shuffle(paths)
    val = paths[:500][:args.n]
    print(f"[eval] {len(val)} validation images", flush=True)

    lpips_fn = lpips_mod.LPIPS(net='alex').to(device) if HAS_LPIPS else None
    def lp_in(rgb):
        return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1

    metrics = {}
    for name, model, bins in [("teacher", teacher, tbins), ("student", student, sbins)]:
        ps, ss, lp = [], [], []
        for p in val:
            L3, Lr, gt = prep(p, args.size, device)
            pred = colorize(model, bins, L3, Lr)
            ps.append(psnr_fn(gt, pred, data_range=1.0))
            ss.append(ssim_fn(gt, pred, channel_axis=2, data_range=1.0))
            if lpips_fn is not None:
                lp.append(lpips_fn(lp_in(gt), lp_in(pred)).item())
        metrics[name] = (float(np.mean(ps)), float(np.mean(ss)),
                         float(np.mean(lp)) if lp else float('nan'))
        print(f"[{name}] PSNR {metrics[name][0]:.2f}  SSIM {metrics[name][1]:.3f}  LPIPS {metrics[name][2]:.3f}", flush=True)

    def cpu_latency(ckpt, runs=25):
        m, b, _ = load_model(ckpt, "cpu")
        L3, Lr, _ = prep(val[0], args.size, "cpu")
        for _ in range(3): colorize(m, b, L3, Lr)
        t0 = time.time()
        for _ in range(runs): colorize(m, b, L3, Lr)
        return (time.time() - t0) / runs * 1000
    t_lat, s_lat = cpu_latency(args.teacher), cpu_latency(args.student)

    tp = sum(p.numel() for p in teacher.parameters()) / 1e6
    spar = sum(p.numel() for p in student.parameters()) / 1e6
    base = {"bins": sbins.cpu(), "Q": sck["Q"], "encoder": sck["encoder"]}
    fp32_path = os.path.join(args.out_dir, "student_deploy.pth")
    torch.save({"model": student.state_dict(), **base}, fp32_path)
    fp16 = {k: (v.half() if v.is_floating_point() else v) for k, v in student.state_dict().items()}
    fp16_path = os.path.join(args.out_dir, "student_deploy_fp16.pth")
    torch.save({"model": fp16, **base}, fp16_path)
    fp32_mb = os.path.getsize(fp32_path) / 1e6
    fp16_mb = os.path.getsize(fp16_path) / 1e6

    int8_mb = None
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        student.to("cpu").eval()
        onnx_path = os.path.join(args.out_dir, "student.onnx")
        torch.onnx.export(student, torch.randn(1, 3, args.size, args.size), onnx_path,
                          opset_version=13, input_names=["L3"], output_names=["logits"],
                          dynamic_axes={"L3": {0: "b"}, "logits": {0: "b"}})
        int8_path = os.path.join(args.out_dir, "student_int8.onnx")
        quantize_dynamic(onnx_path, int8_path, weight_type=QuantType.QInt8)
        int8_mb = os.path.getsize(int8_path) / 1e6
        student.to(device)
    except Exception as e:
        print("[int8] skipped:", e, flush=True)

    L = []
    L.append("================= BENCHMARK (teacher vs student) =================")
    L.append(f"{'metric':<16}{'teacher':>12}{'student':>12}")
    L.append(f"{'PSNR dB (up)':<16}{metrics['teacher'][0]:>12.2f}{metrics['student'][0]:>12.2f}")
    L.append(f"{'SSIM (up)':<16}{metrics['teacher'][1]:>12.3f}{metrics['student'][1]:>12.3f}")
    L.append(f"{'LPIPS (down)':<16}{metrics['teacher'][2]:>12.3f}{metrics['student'][2]:>12.3f}")
    L.append(f"{'params (M)':<16}{tp:>12.1f}{spar:>12.1f}")
    L.append(f"{'weights MB':<16}{tp*4:>12.1f}{fp32_mb:>12.1f}")
    L.append(f"{'CPU ms/img':<16}{t_lat:>12.1f}{s_lat:>12.1f}")
    L.append("------------------------------------------------------------------")
    L.append(f"student fp16: {fp16_mb:.1f} MB" + (f"   |   student INT8 (ONNX): {int8_mb:.1f} MB" if int8_mb else ""))
    comp = f"compression vs teacher: {tp*4/fp16_mb:.1f}x (fp16)" + (f", {tp*4/int8_mb:.1f}x (INT8)" if int8_mb else "")
    L.append(comp)
    table = "\n".join(L)
    print("\n" + table)
    with open(os.path.join(args.out_dir, "results.txt"), "w") as f:
        f.write(table + "\n")
    print(f"\nSaved -> {args.out_dir}/ : student_deploy.pth, student_deploy_fp16.pth" +
          (", student_int8.onnx" if int8_mb else "") + ", results.txt")


if __name__ == "__main__":
    main()
