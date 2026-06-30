# Face Image Colorization with Knowledge Distillation

**Author:** Aditya Dhull · adityadhull@iisc.ac.in

Automatic colorization of grayscale face photographs, using a deep CNN trained in
the **CIE-Lab** colour space with a **classification + class-rebalancing** objective
(after Zhang *et al.*, *Colorful Image Colorization*, ECCV 2016). A large **ResNet-34
teacher** is trained on **FFHQ (70k faces)**, then **distilled** into a **3.6× smaller
MobileNetV2 student** that matches — and slightly exceeds — the teacher's quality at
**7.2× smaller** storage.

![results](samples/comparison.png)

*Columns: grayscale input · student prediction · teacher prediction · ground truth.*

---

## Headline result

| Metric | Teacher (ResNet-34) | Student (MobileNetV2) |
|---|---|---|
| **PSNR** ↑ | 22.81 dB | **23.48 dB** |
| **SSIM** ↑ | 0.921 | **0.926** |
| **LPIPS** ↓ | 0.127 | **0.120** |
| Parameters | 24.5 M | **6.7 M** (3.6× fewer) |
| Weights (fp32) | 98 MB | 27 MB |
| Weights (fp16) | — | **13.6 MB** (7.2× smaller) |

The **6.7 M-parameter student beats the 24.5 M-parameter teacher on all three quality
metrics** — distillation acts as a regulariser, and the teacher had mildly overfit.
*(Measured on 200 held-out FFHQ validation faces. Full write-up in
[`report/report.pdf`](report/report.pdf).)*

---

## How it works

Colorization is posed as **per-pixel classification over a quantized colour space**,
not regression — this avoids the desaturated/sepia results that L2 regression produces:

1. **Lab colour space** — the model receives only the lightness channel **L** and predicts
   the two chroma channels **a, b**. Structure/brightness (L) is given; only colour is learned.
2. **Quantized colour bins** — the `ab` plane is discretized into in-gamut bins; the network
   outputs a probability distribution over bins per pixel.
3. **Class rebalancing** — rare/vivid colours are up-weighted so the model doesn't collapse
   toward the dominant (here, majority skin-tone) colour. This is also a **fairness** measure.
4. **Annealed-mean decoding** (T = 0.38) collapses the distribution into a vivid yet
   spatially-coherent colour. Colour is decoded at low resolution and upsampled (colour is
   low-frequency), then recombined with the full-resolution L for a sharp result.
5. **Knowledge distillation** — the student is trained on the teacher's softened per-pixel
   distributions (temperature KL, weight 0.8) plus the rebalanced ground-truth loss (0.2).

## Repository layout

```
.
├── train_colorizer.py     # train the ResNet-34 teacher (classification + rebalancing)
├── distill_student.py     # distil the teacher into the MobileNetV2 student
├── benchmark_quantize.py  # PSNR/SSIM/LPIPS benchmark + fp16/INT8 export
├── infer.py               # colorize a single image with a trained checkpoint
├── compare.py             # build the input|student|teacher|gt comparison grid
├── models/
│   └── student_deploy_fp16.pth   # the shipped 13.6 MB student
├── samples/
│   └── comparison.png
├── report/
│   ├── report.tex
│   ├── report.pdf         # full methodology + results write-up
│   └── results.txt        # raw benchmark output
└── requirements.txt
```

## Setup

```bash
python -m venv venv
venv/bin/python -m pip install -r requirements.txt   # Windows: venv\Scripts\python
```

## Colorize an image

```bash
python infer.py --ckpt models/student_deploy_fp16.pth --image my_photo.jpg --out colorized.png
```
Works on CPU (~1–3 s/image) — no GPU required. Accepts any grayscale or colour photo.

## Reproduce training

```bash
# 1. Teacher (train on a folder of face images, e.g. FFHQ-256)
python train_colorizer.py --data_dir ./data --out_dir ./runs/teacher --epochs 8 --encoder tu-resnet34

# 2. Distil the student
python distill_student.py --data_dir ./data --teacher ./runs/teacher/teacher_best.pth --epochs 6

# 3. Benchmark + export compressed models
python benchmark_quantize.py --data_dir ./data --n 200
```

## Reference

R. Zhang, P. Isola, A. A. Efros. *Colorful Image Colorization*, ECCV 2016 (arXiv:1603.08511).
