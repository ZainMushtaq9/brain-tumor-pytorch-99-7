# Brain Tumor Classification — PyTorch 99.7% Test (Custom CNN + ResNet18)
An ML notebook, with a full 30-cell EDA on
properties, and a small verified run on frozen handcrafted features — because
this VM). Full detail: [`REPORT.md`](REPORT.md).
## Results
| Model | Verified test accuracy (this run) | n (test) | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|
| Custom CNN (source) | — not run locally (no torch/GPU) | — | — | — | — |
| ResNet18 fine-tuned (source) | — not run locally (no torch/GPU) | — | — | — | — |
| LogReg on frozen HOG features | **0.7450** | 400 | 0.7400 | 0.7450 | 0.7374 |
| SVM-RBF on frozen HOG features | **0.8100** | 400 | 0.8087 | 0.8100 | 0.8023 |
| MLP-128 on frozen HOG features | **0.7525** | 400 | 0.7471 | 0.7525 | 0.7382 |
Verified run: HOG (1,764 dims) + intensity stats (4 dims) on 64×64 grayscale,
train subsample n=2,000 (500/class), val n=400, test n=400, seed 42, scaler
fit on train only. Train accuracy is 1.0000 for LogReg/SVM (memorisation with
1,768 features on 2,000 samples) — the honest numbers are val/test above.
5-fold CV on the train subsample: LogReg 0.8240 ± 0.0162, SVM 0.8855 ± 0.0107
(CV is higher than hold-out test — the Testing folder looks slightly harder
than the Training folder). Easiest classes: No Tumor (recall 0.97–0.99) and
Pituitary (0.82–0.95); hardest pair: Glioma ↔ Meningioma (recall 0.51–0.66).
## Sample images (one row per class)
![Sample grid](outputs/figures/eda07_sample_grid.png)
## Class balance
![Class balance](outputs/figures/eda05_class_balance.png)
Exactly 1,800 images per class (25% each): Glioma, Meningioma, No Tumor,
Pituitary Tumor. Training 5,600 (1,400/class), Testing 1,600 (400/class).
## Confusion matrices (verified run, test n=400)
![Confusion matrices](outputs/figures/confusion_matrices.png)
## Accuracy by split
![Accuracy by split](outputs/figures/model_accuracy_by_split.png)
Train accuracy 1.0000 (LogReg/SVM) is memorisation; val/test are the honest
numbers.
## Dataset
Brain Tumor MRI Dataset — 7,200 JPG brain MRI scans, 4 classes.
`masoudnickparvar/brain-tumor-mri-dataset`. Local copy: `data/Training/` +
`data/Testing/` (175 MB). 447 distinct image sizes (5,014 at 512×512);
RGB 4,129, grayscale 3,067; 0 unreadable files. 7,013 unique md5 hashes —
340 files share an md5 with another file inside the same split, 0 across
## How to run
```bash
cd 15-brain-tumor-pytorch-99-7
# download the dataset first if data/ is empty (~157 MB):
-d masoudnickparvar/brain-tumor-mri-dataset -p data --unzip
# execute (about 28 minutes):
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
brain-tumor-pytorch-99-7.ipynb \
--output brain-tumor-pytorch-99-7.ipynb \
--ExecutePreprocessor.timeout=7200
```
Notebook: `brain-tumor-pytorch-99-7.ipynb` — **42 code cells, 0 markdown
cells, 30 EDA code cells**, executed end-to-end with 0 errors. Running it
regenerates `outputs/figures/` (23 PNGs) and `outputs/tables/` (23 CSVs).
No torch is needed or used; the CNNs are documented, not trained.
## Source
Original notebook by **Saad Abd El-Ghafar** (abdocan), Apache 2.0:
— published 2025-04-20.
99.54% / 99.7% figures are text claims, not measured results in the file.
**Limitations in one line:** the 99.7% claim is unverified and was not
verified; the verified run is a weak frozen-feature model on a subsample;
no patient IDs exist, so same-patient leakage across the split cannot be
Not a medical
device.
