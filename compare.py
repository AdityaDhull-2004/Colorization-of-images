import argparse, glob, random
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from skimage.color import rgb2lab, lab2rgb
import segmentation_models_pytorch as smp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_model(ckpt, device):
    ck = torch.load(ckpt, map_location=device)
    bins = ck["bins"].to(device); Q = ck["Q"]; enc = ck["encoder"]
    m = smp.Unet(enc, encoder_weights=None, in_channels=3, classes=Q, activation=None).to(device)
    m.load_state_dict(ck["model"]); m.eval()
    return m, bins


@torch.no_grad()
def colorize(model, bins, L_norm3, L_raw, ab_res=64, T=0.38):
    logits = model(L_norm3)
    logits = F.interpolate(logits.float(), size=ab_res, mode='bilinear', align_corners=False)
    prob = F.softmax(logits / T, dim=1)
    ab = torch.einsum('bqhw,qc->bchw', prob, bins)
    ab = F.interpolate(ab, size=L_raw.shape[-2:], mode='bilinear', align_corners=False)
    lab = torch.cat([L_raw, ab], dim=1)[0].permute(1, 2, 0).cpu().numpy()
    return np.clip(lab2rgb(lab), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./data")
    ap.add_argument("--student", default="./runs/student/student_best.pth")
    ap.add_argument("--teacher", default="./runs/teacher/teacher_best.pth")
    ap.add_argument("--out", default="comparison.png")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--ab_res", type=int, default=64)
    args = ap.parse_args()

    device = "cpu"
    student, sbins = load_model(args.student, device)
    teacher, tbins = load_model(args.teacher, device)

    paths = []
    for e in ("*.png", "*.jpg", "*.jpeg"):
        paths += glob.glob(f"{args.data_dir}/**/{e}", recursive=True)
    random.seed(0); random.shuffle(paths); paths = paths[:args.n]

    cols = ["input (gray)", "student", "teacher", "ground truth"]
    fig, axs = plt.subplots(args.n, 4, figsize=(12, 3 * args.n))
    for i, p in enumerate(paths):
        img = Image.open(p).convert("RGB").resize((args.size, args.size))
        arr = np.asarray(img).astype("float32") / 255.0
        lab = rgb2lab(arr).astype("float32")
        L = lab[:, :, 0:1]
        L_raw = torch.from_numpy(L).permute(2, 0, 1).unsqueeze(0).to(device)
        L_norm3 = torch.from_numpy(L / 50.0 - 1.0).permute(2, 0, 1).unsqueeze(0).repeat(1, 3, 1, 1).to(device)
        gray = np.clip(lab2rgb(np.concatenate([L, np.zeros_like(lab[:, :, 1:3])], 2)), 0, 1)
        spred = colorize(student, sbins, L_norm3, L_raw, args.ab_res)
        tpred = colorize(teacher, tbins, L_norm3, L_raw, args.ab_res)
        for j, im in enumerate([gray, spred, tpred, arr]):
            axs[i, j].imshow(im); axs[i, j].axis("off")
            if i == 0: axs[i, j].set_title(cols[j])
    plt.tight_layout(); plt.savefig(args.out, dpi=100); plt.close()
    print("saved", args.out)


if __name__ == "__main__":
    main()
