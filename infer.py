import argparse
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from skimage.color import rgb2lab, lab2rgb
import segmentation_models_pytorch as smp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="colorized.png")
    ap.add_argument("--model_res", type=int, default=256)
    ap.add_argument("--ab_res", type=int, default=64)   # decode color at this low res, then upsample
    ap.add_argument("--T", type=float, default=0.38)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device)
    bins = ck["bins"].to(device); Q = ck["Q"]; enc = ck["encoder"]
    model = smp.Unet(enc, encoder_weights=None, in_channels=3, classes=Q, activation=None).to(device)
    model.load_state_dict(ck["model"]); model.eval()

    img = Image.open(args.image).convert("RGB")
    W, H = img.size
    arr = np.asarray(img).astype("float32") / 255.0
    L_full = rgb2lab(arr)[:, :, 0:1].astype("float32")

    small = img.resize((args.model_res, args.model_res), Image.BICUBIC)
    Ls = rgb2lab(np.asarray(small).astype("float32") / 255.0)[:, :, 0:1].astype("float32")
    Ln = torch.from_numpy(Ls / 50.0 - 1.0).permute(2, 0, 1).unsqueeze(0).repeat(1, 3, 1, 1).to(device)

    with torch.no_grad():
        logits = model(Ln)                                                              # (1,Q,256,256)
        logits = F.interpolate(logits.float(), size=args.ab_res, mode='bilinear', align_corners=False)  # smooth at supervised res
        prob = F.softmax(logits / args.T, dim=1)
        ab = torch.einsum('bqhw,qc->bchw', prob, bins)                                  # (1,2,ab_res,ab_res)
        ab = F.interpolate(ab, size=(H, W), mode='bilinear', align_corners=False)[0]    # upsample smooth ab

    L_full_t = torch.from_numpy(L_full).permute(2, 0, 1).to(device)
    lab = torch.cat([L_full_t, ab], 0).permute(1, 2, 0).cpu().numpy()
    rgb = np.clip(lab2rgb(lab), 0, 1)
    Image.fromarray((rgb * 255).astype("uint8")).save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
