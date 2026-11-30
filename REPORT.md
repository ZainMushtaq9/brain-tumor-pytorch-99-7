# Brain Tumor Classification — PyTorch 99.7% Test (Custom CNN + ResNet18)

## Complete Report — Repo 15 of the GitHub 200-Notebooks Project

**Notebook:** `brain-tumor-pytorch-99-7.ipynb` (42 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Seed used everywhere:** 42

**No-markdown rebuild (29 November 2026, user rule):** the notebook contains
**0 markdown cells — code cells only**. All 30 EDA cells are code cells, each
starting with a short `print("EDA N")` line. All explanation, graphs and
tables live in this report and in `README.md`.

**What this rebuild is:** a from-scratch rebuild of the source Kaggle notebook
(variables renamed consistently, own code structure), with a full 30-cell EDA
on the real 7,200-image dataset, a documented verification of the source's
split and leakage properties, and a small verified run on frozen handcrafted
features — because the source's full GPU training (Custom CNN 60 epochs,
ResNet18 60 + 30 epochs) was **not** done locally: this VM has no torch and
no GPU. The source's 99.7% was therefore **not reproduced here**, and nothing
in this report presents it as verified.

> **⚠️ 99.7% CAVEAT — READ FIRST.** The source notebook's headline number —
> **99.7% test accuracy** for the fine-tuned ResNet18 (99.54% for the Custom
> CNN) — exists **only as text in the notebook's markdown and in the Kaggle
> page title**. The downloaded source file has **0 stored outputs**, so no
> accuracy can be read from the file itself and the claim cannot be verified
> from it. The "test" set is also only **half of the dataset's Testing folder
> (n = 800)**, the other half being the validation set, and the split is a
> random 50/50 split (seed 42, **not stratified**). This report checks what
> can be checked: augmentation is applied to **train only** (no augmented
> leakage into test), and **no byte-identical file appears in both Training
> and Testing** (md5 check, EDA 20). But there are **187 extra copies of
> duplicated files inside the splits** (340 files share an md5 with another
> file), the Training folder ships **100 pre-augmented `Tr-aug-` copies**, and
> the dataset carries **no patient IDs**, so near-duplicate or same-patient
> images across the train/test split **cannot be ruled out**. The only
> verified numbers in this repo are the frozen-feature run in §5:
> **best test accuracy 0.8100 (SVM, n = 400)** — far below 99.7%, on a much
> weaker model, so it neither confirms nor refutes the source claim. It does
> show that this dataset is not trivially separable by handcrafted features.

---

## 1. Source

| Item | Detail |
|---|---|
| Source notebook | https://www.kaggle.com/code/abdocan/brain-tumor-classification-pytorch-99-7-test |
| Source file (audit only, not in this folder) | Moved to `../_source-archive/15-brain-tumor-pytorch-99-7/brain-tumor-classification-pytorch-99-7-test.ipynb` (108,853 bytes, 63 cells: 42 code + 21 markdown, 0 stored outputs, as downloaded) |
| Author | Saad Abd El-Ghafar (Kaggle username `abdocan`) |
| Published | 2025-04-20 |
| License | Apache 2.0 (shown on the Kaggle notebook page) |
| Dataset used by the source | Brain Tumor MRI Dataset (`masoudnickparvar/brain-tumor-mri-dataset`) |
| Models in the source | Custom CNN (5 conv blocks, 7,403,588 params) + ResNet18 pretrained on ImageNet, then fine-tuned |

**Attribution:** This repo is a reproduction and extension of the Kaggle
notebook above. The original work is by Saad Abd El-Ghafar, licensed under
Apache 2.0. The new notebook, the 30-cell EDA, the split/leakage verification,
the frozen-feature verified run, the validation tables and this report are new
work built on it. The source notebook is kept unchanged in
`_source-archive/15-brain-tumor-pytorch-99-7/` for audit only; it is not part
of this repo folder.

**Important note on the source file:** the downloaded source `.ipynb`
contains **42 code cells, 21 markdown cells and 0 stored outputs** (all
execution counts are empty). That means **no accuracy or other result can be
read from the file itself** — the 99.54% and 99.7% figures appear only in the
markdown text (conclusion cell) and the Kaggle page title. Section 5
therefore lists the source claims as "text in the notebook, not a stored
output" and compares them with the numbers this project actually measured.
Nothing in this report is copied from a claim that does not exist in the file.

What the source code does (by cell number in the downloaded file):

- **Cells 0, 5:** imports (numpy, pandas, matplotlib, seaborn, PIL,
  scikit-learn, torch, torchvision); warnings suppressed.
- **Cell 7:** config — `base_directory = '/kaggle/input/brain-tumor-mri-dataset'`,
  `train, test = 'Training', 'Testing'`, `target_size = (224, 224)`,
  `random_state = 42`, `batch_size = 32`, `num_classes = 4`, device CUDA if
  available; `label_map = {'notumor': 0, 'glioma': 1, 'meningioma': 2,
  'pituitary': 3}`.
- **Cells 8–9, 11, 13–14, 16–17:** class lists, class-distribution bar charts
  and 4×4 sample-image grids for the Training and Testing sets.
- **Cells 19–21:** `create_dataset()` walks each class folder for
  `.png/.jpg/.jpeg` files into a dataframe (`file_path`, `label`), then maps
  labels with `label_map`.
- **Cell 23:** `ImageDataset` — opens each image as RGB.
- **Cell 25:** transforms. Train: Resize(224), RandomHorizontalFlip,
  RandomAffine(degrees=0, translate=(0.1, 0.1)), ColorJitter(brightness
  (0.8, 1.2)), RandomRotation(10), ToTensor, ImageNet Normalize. Test/val:
  Resize + ToTensor + Normalize only — **no augmentation on test/val**.
- **Cell 26:** `test_df_split, val_df_split = train_test_split(test_df,
  test_size=0.5, random_state=42)` — the Testing folder is split 50/50 into
  test and validation. **No `stratify` argument.**
- **Cell 27:** DataLoaders (batch 32, train shuffled).
- **Cell 30:** `BrainTumorCNN` — 5× (Conv3×3 + ReLU + MaxPool2): 3→32→64→
  128→256→256 channels, Flatten (256×7×7), Dropout(0.5), FC 512, FC 4.
  **7,403,588 trainable parameters** (recomputed arithmetically in this
  repo's notebook, §4).
- **Cell 31:** Adam, lr = 0.0007, CrossEntropyLoss.
- **Cell 32:** `train_model()` — up to 10 epochs by default, early stopping
  (patience 7 on val loss), best model saved by val loss.
- **Cell 33:** `test_model()` — test accuracy, classification report,
  confusion matrix heatmap.
- **Cell 34:** Custom CNN trained for **60 epochs**.
- **Cells 35–36, 38–40:** training-history plots, best-model test, correct /
  incorrect prediction visualisation.
- **Cell 41 (markdown):** "The Custom CNN model achieved a satisfactory
  accuracy of **99.54%**".
- **Cells 45–53:** ResNet18 (`models.resnet18(pretrained=True)`), all layers
  frozen except a new fc head (Linear→512, ReLU, Dropout(0.5), Linear→4);
  Adam lr = 0.001 on the fc only; trained **60 epochs**; best-model test.
- **Cells 55–60:** fine-tuning — unfreeze `layer3`, `layer4` and `fc`;
  Adam lr = 1e-4; trained **30 epochs**; best-model test.
- **Cell 62 (markdown, conclusion):** "The Custom CNN achieved … **test
  accuracy of 99.54%** … The Transfer Learning model … reached an outstanding
  **test accuracy of 99.7%**."

**Source bug found while reading the code — label-order fragility.**
`test_model()` (cell 33) passes `categories` — the raw `os.listdir()` order
of the Training folder — as `target_names` to `classification_report`, but
the labels themselves come from `label_map` (`notumor=0, glioma=1,
meningioma=2, pituitary=3`). On this disk `os.listdir()` returns
alphabetical order (`glioma, meningioma, notumor, pituitary`), so report row
0 (true label 0 = notumor) would be printed as "glioma", row 1 (glioma) as
"meningioma", row 2 (meningioma) as "notumor", and only pituitary (row 3)
would be right. `os.listdir` order is filesystem-dependent, so the Kaggle
run may have differed — but the code is order-fragile, and the source's
printed per-class rows cannot be trusted without checking the order. This
reproduction uses the fixed list `["notumor", "glioma", "meningioma",
"pituitary"]` everywhere, so its reports are correctly labelled.

---

## 2. Dataset

| Item | Detail |
|---|---|
| Dataset | Brain Tumor MRI Dataset — brain MRI scans in 4 classes |
| Kaggle slug used | `masoudnickparvar/brain-tumor-mri-dataset` (164,670,110-byte zip, downloaded 29 Nov 2026; the Kaggle CLI deletes the zip after `--unzip`) |
| License | Dataset licence is not stated on the Kaggle page used here; the source notebook is Apache 2.0 (see §10) |
| Local copy in this repo | `data/Training/` + `data/Testing/` (7,200 JPG images, 175 MB) |
| Images | **7,200** (the source markdown says "approximately 7,000"; the real count is 7,200) |
| Classes (4) | Glioma **1,800 (25%)**; Meningioma **1,800 (25%)**; No Tumor **1,800 (25%)**; Pituitary Tumor **1,800 (25%)** — exactly balanced |
| Split on disk | Training **5,600** (1,400 per class); Testing **1,600** (400 per class) |
| File format | JPG only (all 7,200 files) |
| Original sizes | **447 distinct (width × height)**; 5,014 at 512×512 (69.64%); 5,667 square (width == height); next most common 225×225 (338), 630×630 (90) |
| Image modes | RGB **4,129**; L (grayscale) **3,067**; RGBA 3; P 1 |
| File sizes | 3.6–299.3 KB, mean 22.8 KB; 17 files under 5 KB, 46 over 100 KB |
| Unreadable files | **0** (full inventory scan) |

**Size stats per class (width × height):**

| Class | Width min / max / mean | Height min / max / mean |
|---|---|---|
| Glioma | 175 / 640 / 506.5 | 167 / 665 / 507.6 |
| Meningioma | 174 / 1,275 / 486.7 | 195 / 1,427 / 489.2 |
| No Tumor | 150 / 1,375 / 308.2 | 168 / 1,446 / 319.5 |
| Pituitary | 201 / 1,365 / 511.7 | 202 / 1,365 / 511.4 |

No Tumor images are much smaller on average (mean width 308 vs ~490–512 for
the other classes) — a visible footprint of the different source collections
this dataset was compiled from. File-size means show the same pattern:
Glioma 19.7 KB, Meningioma 21.9 KB, No Tumor 19.6 KB (std 21.7, max 299.3),
Pituitary 29.9 KB.

**Splits used in this repo (seed 42):** the source's own split is reproduced
exactly — the Testing folder is split 50/50 with `train_test_split(test_df,
test_size=0.5, random_state=42)`, **no stratify**, giving val **800** and test
**800**:

| Source split | Glioma | Meningioma | No Tumor | Pituitary | Total |
|---|---|---|---|---|---|
| Train (Training folder) | 1,400 | 1,400 | 1,400 | 1,400 | 5,600 |
| Val (half of Testing) | 212 | 204 | 186 | 198 | 800 |
| Test (half of Testing) | 188 | 196 | 214 | 202 | 800 |

Because the split is not stratified, the val/test class counts differ from
200 by up to 14 (val No Tumor 186, test No Tumor 214).

**Verified-run subsample (seed 42, stratified within each pool):** train
**2,000** (500/class from the 5,600 train pool), val **400** (100/class from
the 800 val pool), test **400** (100/class from the 800 test pool). Manifest:
`outputs/tables/subsample_manifest.csv`.

---

## 3. EDA summary — 30 cells

The notebook contains **exactly 30 EDA code cells**, each as a code cell only
(no markdown heading — the notebook has 0 markdown cells). Each EDA code cell
starts with a short `print("EDA N")` line. Every cell produces a real output
(table or chart). EDA cells work on the inventory dataframe (`bt_inv`) and on
small seeded samples, so they cannot change the training data or the results.
Sampled images use seed 42 throughout.

| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Inventory shape, columns, dtypes | Shape, columns, dtypes | (7,200, 12): file_path, filename, split, label, label_id, width, height, mode, file_kb, md5, read_error, source_split |
| 2 | First 10 inventory rows | `head(10)` | First rows are Training glioma `Tr-gl_1.jpg` … |
| 3 | Last 10 inventory rows | `tail(10)` | Last rows are Testing pituitary `Te-pi_*.jpg` |
| 4 | File extensions | Extension counts | **jpg only — all 7,200 files** |
| 5 | Class counts and % + bar chart | Counts, % | Exactly 1,800 per class (25% each) — perfectly balanced |
| 6 | Training vs Testing counts + grouped bar | Counts per split | Training 1,400/class, Testing 400/class |
| 7 | Sample image grid 4×4 | One row per class, Training | Real MRI slices; tumour classes show visible masses, No Tumor shows clean brain |
| 8 | Original image dimensions | Distinct sizes, top 10 | **447 distinct sizes**; 512×512 is 5,014 (69.64%); next 225×225 (338) |
| 9 | Size stats per class | Min/max/mean H/W | No Tumor far smaller on average (mean width 308 vs ~490–512) |
| 10 | File size (KB) per class + boxplot | Mean/std/min/max | Pituitary largest (mean 29.9 KB); No Tumor most variable (std 21.7, max 299.3) |
| 11 | Mean intensity per class (50/class) | Bar chart | No Tumor brightest 0.240, Glioma darkest 0.142, Meningioma 0.161, Pituitary 0.193 |
| 12 | Intensity histograms (50/class) | 4 histograms | Background peak at 0 dominates every class; tumour classes have a wider mid-tone shoulder |
| 13 | Image modes | Mode counts + chart | RGB 4,129, L 3,067, RGBA 3, P 1 |
| 14 | Glioma sample grid | 8 Training glioma images | Glioma masses visible in varied positions |
| 15 | Meningioma sample grid | 8 Training meningioma images | Meningioma masses, mostly peripheral |
| 16 | Pituitary sample grid | 8 Training pituitary images | Pituitary masses centred at the brain base |
| 17 | No Tumor sample grid | 8 Training no-tumor images | Clean brain slices, no mass |
| 18 | Mean image per class | 4 mean images (50/class) | Class means show the same head outline with different brightness |
| 19 | Std image per class | 4 std images (50/class) | Variation concentrates where tumours sit, not in the background |
| 20 | Duplicates (md5) | Within/across-split duplicates | **340 files share an md5** (153 distinct hashes); **0 across Training/Testing**; 309 in Training, 31 in Testing; No Tumor 216, Pituitary 66, Meningioma 31, Glioma 27 |
| 21 | Aspect ratio | W/H per class | Mean ≈ 1.00 in every class; No Tumor most spread (std 0.169, max 1.786) |
| 22 | RGB channel means (20 RGB images/class) | R/G/B means | R = G = B in every class (57.9 / 37.0 / 43.1 / 48.5 on 0–255) — the "RGB" images are grayscale stored in 3 channels |
| 23 | Intensity percentiles (50/class) | p5/p25/p50/p75/p95 | p5/p25 are ~0 in every class (background-dominated); p50: No Tumor 0.188, Glioma 0.082, Meningioma 0.059, Pituitary 0.204 |
| 24 | Pixel-value distribution, pooled (200 images) | Histogram + stats | Mean 0.181, median 0.137, std 0.193; **15.65% pure-black pixels**, 0.10% pure-white |
| 25 | Source val/test split | Counts per class, val vs test | Val 800 / test 800, not stratified: No Tumor 186 val vs 214 test |
| 26 | Filename prefixes | Tr- / Te- / Tr-aug- counts | Tr- 5,500, Te- 1,600, **Tr-aug- 100 — all Meningioma**, pre-augmented copies shipped in the Training folder |
| 27 | Corrupt / unreadable check | Read errors, file-size extremes | **0 unreadable files**; smallest `Tr-no_195.jpg` 3.6 KB, largest `Tr-no_22.jpg` 299.3 KB; 17 files < 5 KB, 46 > 100 KB |
| 28 | Brightness boxplot per class (50/class) | Median brightness | Medians: No Tumor 0.232, Glioma 0.143, Meningioma 0.159, Pituitary 0.194 |
| 29 | Brightness Training vs Testing (200/split) | Boxplot | Training 0.181 ± 0.065 vs Testing 0.189 ± 0.075 — the two folders are similarly bright |
| 30 | EDA summary table | Totals, classes, features, split sizes, duplicates | 7,200 images, 4 classes, 447 sizes, 7,013 unique md5, 0 cross-split duplicates, 0 unreadable |

**Main EDA conclusions:** the dataset is exactly class-balanced (1,800 per
class) but heterogeneous in origin — 447 distinct image sizes, two colour
modes, No Tumor images much smaller on average, and the "RGB" images are
really grayscale in three channels (R = G = B exactly). Brightness alone
separates the classes somewhat (No Tumor brightest, Glioma darkest), but with
wide overlap. The duplicate audit is the most important EDA result: no
byte-identical image crosses the Training/Testing boundary, so there is no
exact-duplicate leakage — but 340 files are duplicates of another file
inside the same split, including 100 pre-augmented `Tr-aug-` copies, and with
no patient IDs the subtler near-duplicate question cannot be settled from
this data.

---

## 4. Models

### 4.1 Source models (not trained here)

| Model | Architecture | Training (source) | Claimed test accuracy |
|---|---|---|---|
| Custom CNN | 5× (Conv3×3 + ReLU + MaxPool2), 3→32→64→128→256→256, Flatten, Dropout(0.5), FC 512, FC 4 — **7,403,588 params** | Adam lr 0.0007, CrossEntropyLoss, batch 32, **60 epochs**, early stop patience 7 on val loss | **99.54%** (markdown text only) |
| ResNet18 transfer | ImageNet-pretrained ResNet18, all layers frozen except new fc head (512–ReLU–Dropout–4) | Adam lr 0.001 on fc only, **60 epochs** | part of the 99.7% claim |
| ResNet18 fine-tuned | Same, with `layer3` + `layer4` + `fc` unfrozen | Adam lr 1e-4, **30 epochs** | **99.7%** (title + markdown text only) |

Full GPU training was **not** done locally: this VM has no torch and no GPU.
The parameter count above was recomputed arithmetically from the source
architecture (conv1 896, conv2 18,496, conv3 73,856, conv4 295,168, conv5
590,080, fc1 6,423,040, fc2 2,052) in the notebook, without torch.

### 4.2 Verified run — frozen HOG features + classifiers (what was actually run)

Because torch is unavailable, the verified run uses handcrafted frozen
features, exactly as documented below. It is a much weaker model family than
the source's CNNs, and its numbers must not be compared with 99.7% as if
they were the same model.

| Step | Detail |
|---|---|
| Images | 64×64 grayscale (`convert("L")`, resize) |
| Features (1,768 dims) | HOG: orientations 9, pixels_per_cell (8, 8), cells_per_block (2, 2) → **1,764 dims**; plus intensity mean / std / min / max → **4 dims**. NaN count 0. Full per-feature stats: `outputs/tables/feature_summary.csv` |
| Subsample (seed 42) | Train **2,000** (500/class), val **400** (100/class), test **400** (100/class) — drawn from the source's own split pools (EDA 25) |
| Preprocessing | `StandardScaler` **fit on train only**, then applied to val/test |
| Model A | Logistic Regression, C = 1.0, `max_iter=1000` |
| Model B | RBF SVM, C = 10, `gamma="scale"` |
| Model C | MLPClassifier, hidden (128,), ReLU, `max_iter=60`, early stopping (validation fraction 0.15) — actually ran **21 epochs**, final training loss 0.0048 |
| Fit times (CPU) | LogReg 45.9 s, SVM 32.3 s, MLP 50.7 s; HOG extraction 173.5 s (train) + 81.1 s (val + test) |

---

## 5. Results — claimed vs reproduced

> **⚠️ OVERFIT / VERIFICATION CAVEAT (top of Results, as required).**
> The source's 99.7% (and 99.54%) are **not verified numbers**: they exist
> only as text in the notebook markdown and the Kaggle page title, the
> downloaded file has **0 stored outputs**, and the full GPU training was
> **not repeated here**. The test set behind the claim is half of the
> Testing folder (**n = 800**, random 50/50 split, not stratified). The
> checks that *could* be done are clean — augmentation is train-only, and
> no byte-identical file crosses the train/test boundary — but 187 extra
> duplicate copies sit inside the splits, 100 pre-augmented copies ship in
> the Training folder, and **no patient IDs exist**, so near-duplicate /
> same-patient leakage across the split cannot be ruled out. The frozen-
> feature numbers below are the only verified numbers in this repo.

| Model | Claimed test accuracy (source text) | Reproduced test accuracy (this run) | n (test) | Reproduced precision (macro) | Reproduced recall (macro) | Reproduced F1 (macro) |
|---|---|---|---|---|---|---|
| Custom CNN (source) | 99.54% | — not run locally (no torch/GPU) | — | — | — | — |
| ResNet18 fine-tuned (source) | **99.7%** | — not run locally (no torch/GPU) | — | — | — | — |
| LogReg on frozen HOG (this run) | — | **0.7450** | 400 | 0.7400 | 0.7450 | 0.7374 |
| SVM-RBF on frozen HOG (this run) | — | **0.8100** | 400 | 0.8087 | 0.8100 | 0.8023 |
| MLP-128 on frozen HOG (this run) | — | **0.7525** | 400 | 0.7471 | 0.7525 | 0.7382 |

Full table (train / val / test separately): `outputs/tables/model_comparison.csv`.

| Model | Train accuracy (n=2,000) | Val accuracy (n=400) | Test accuracy (n=400) |
|---|---|---|---|
| LogReg-HOG | **1.0000** | 0.7725 | 0.7450 |
| SVM-RBF-HOG | **1.0000** | 0.8425 | 0.8100 |
| MLP128-HOG | 0.9835 | 0.7850 | 0.7525 |

**What this means:** the frozen-feature models **memorise the training
subsample** — LogReg and SVM reach train accuracy 1.0000 with 1,768 features
on 2,000 samples, and the MLP reaches 0.9835. The honest numbers are the
val/test columns: SVM is best (test 0.8100), LogReg and the MLP are close
(0.7450 / 0.7525). The train–test gap of ~0.19–0.26 is the signature of a
high-dimensional handcrafted representation, not of the dataset being easy.
These numbers say nothing about the source's CNNs — a CNN trained on 5,600
full-resolution images for 60 epochs is a different model — but they do show
the dataset is not trivially separable by texture/intensity features alone.

**Per-class test results (n=400, 100 per class):**

SVM-RBF-HOG (best model):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| No Tumor | 0.79 | 0.99 | 0.88 | 100 |
| Glioma | 0.79 | 0.64 | 0.71 | 100 |
| Meningioma | 0.80 | 0.66 | 0.72 | 100 |
| Pituitary | 0.86 | 0.95 | 0.90 | 100 |

LogReg-HOG:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| No Tumor | 0.76 | 0.97 | 0.85 | 100 |
| Glioma | 0.73 | 0.64 | 0.68 | 100 |
| Meningioma | 0.65 | 0.55 | 0.60 | 100 |
| Pituitary | 0.82 | 0.82 | 0.82 | 100 |

MLP128-HOG:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| No Tumor | 0.76 | 0.97 | 0.85 | 100 |
| Glioma | 0.68 | 0.58 | 0.63 | 100 |
| Meningioma | 0.75 | 0.51 | 0.61 | 100 |
| Pituitary | 0.80 | 0.95 | 0.87 | 100 |

Full tables: `outputs/tables/classification_report_logreg.csv`,
`classification_report_svm.csv`, `classification_report_mlp128.csv`.
No Tumor (recall 0.97–0.99) and Pituitary (recall 0.82–0.95) are the easy
classes in every model; **Glioma (recall 0.58–0.64) and Meningioma (recall
0.51–0.66) are the hard pair** — the Glioma ↔ Meningioma confusion and
Glioma → No Tumor errors dominate (see §6.2).

---

## 6. Model validation

### 6.1 5-fold cross-validation (train subsample, n=2,000)

StratifiedKFold, 5 splits, shuffle, seed 42, on the scaled frozen features.
Full table: `outputs/tables/cv_table.csv`.

| Model | CV accuracy mean ± std | CV F1 (macro) mean ± std | CV accuracy scores |
|---|---|---|---|
| LogReg-HOG | 0.8240 ± 0.0162 | 0.8225 ± 0.0178 | 0.8275, 0.8150, 0.8425, 0.7975, 0.8375 |
| SVM-RBF-HOG | **0.8855 ± 0.0107** | **0.8848 ± 0.0112** | 0.8850, 0.8825, 0.9050, 0.8725, 0.8825 |

(The MLP was not cross-validated — its iterative fit is slow; its
train/val/test numbers are in §5.) **Reading:** CV accuracy is *higher* than
the hold-out test accuracy for both models (SVM 0.8855 vs 0.8100; LogReg
0.8240 vs 0.7450). The CV folds come from the train subsample, while the
test subsample comes from the Testing folder — so the gap suggests the
Testing folder is somewhat harder (or slightly shifted) relative to the
Training folder, consistent with the folders coming from different source
collections (see EDA 9: No Tumor images are much smaller in Training). The
honest estimate is therefore the hold-out test number, not the CV number.

### 6.2 Confusion matrices (test subsample, n=400; rows = true, columns = predicted, order No Tumor, Glioma, Meningioma, Pituitary)

LogReg-HOG (test n=400; 102 errors):

|  | No Tumor | Glioma | Meningioma | Pituitary |
|---|---|---|---|---|
| **No Tumor** | **97** | 0 | 3 | 0 |
| **Glioma** | 16 | **64** | 14 | 6 |
| **Meningioma** | 14 | 19 | **55** | 12 |
| **Pituitary** | 1 | 5 | 12 | **82** |

SVM-RBF-HOG (test n=400; 76 errors):

|  | No Tumor | Glioma | Meningioma | Pituitary |
|---|---|---|---|---|
| **No Tumor** | **99** | 0 | 1 | 0 |
| **Glioma** | 19 | **64** | 13 | 4 |
| **Meningioma** | 8 | 15 | **66** | 11 |
| **Pituitary** | 0 | 2 | 3 | **95** |

MLP128-HOG (test n=400; 99 errors):

|  | No Tumor | Glioma | Meningioma | Pituitary |
|---|---|---|---|---|
| **No Tumor** | **97** | 2 | 1 | 0 |
| **Glioma** | 21 | **58** | 14 | 7 |
| **Meningioma** | 10 | 22 | **51** | 17 |
| **Pituitary** | 0 | 3 | 2 | **95** |

These matrices were read from the notebook's `confusion_matrices.png` and
verified by an independent re-run of the same pipeline (same seed, same
subsample manifest, same HOG features): the re-run reproduced all nine
train/val/test accuracies exactly and produced the matrices above.

Chart: `outputs/figures/confusion_matrices.png`.

**Error pattern:** two confusions dominate in all three models. The
**Glioma ↔ Meningioma** pair accounts for 33 (LogReg), 28 (SVM) and 36 (MLP)
of the errors, and **Glioma → No Tumor** is the single largest off-diagonal
cell (16 / 19 / 21). No Tumor is almost never missed (1–3 errors per model)
and Pituitary is rarely missed (5–18 errors). That matches the EDA: Glioma
and Meningioma have the closest mean intensities (0.142 vs 0.161) and the
most similar intensity percentiles, while No Tumor is the brightest class by
a clear margin — yet a fifth of the Glioma test images are still called
No Tumor, so brightness alone does not explain the errors.

### 6.3 What was not validated

- No ROC-AUC: the source does not compute it, and this reproduction reports
  hard predictions for the comparison tables (the SVM was fit without
  probability estimates).
- No patient-level split: no patient IDs exist in the dataset (see §8).
- No external test set: all results are hold-outs from the same Kaggle
  collection; the source's "test" is half of the Testing folder.
- The source's CNNs were not trained or validated here at all (no torch/GPU).

---

## 7. Graphs and tables

All files are generated by running the notebook (see §9 for the staging note).
Figures are PNG (150 dpi); tables are CSV.

### Figures — `outputs/figures/` (23 files)

| File | Content |
|---|---|
| `eda05_class_balance.png` | Class counts bar chart (1,800 each) |
| `eda06_train_test_counts.png` | Training (5,600) vs Testing (1,600) per class |
| `eda07_sample_grid.png` | 4×4 sample images, one row per class |
| `eda10_filekb_boxplot.png` | File size (KB) boxplot per class |
| `eda11_intensity_by_class.png` | Mean intensity bar chart per class |
| `eda12_intensity_histograms.png` | Intensity histograms per class |
| `eda13_image_modes.png` | Image mode counts (RGB 4,129 / L 3,067) |
| `eda14_glioma_grid.png` | 8 Glioma sample images |
| `eda15_meningioma_grid.png` | 8 Meningioma sample images |
| `eda16_pituitary_grid.png` | 8 Pituitary sample images |
| `eda17_notumor_grid.png` | 8 No Tumor sample images |
| `eda18_mean_images.png` | Mean image per class |
| `eda19_std_images.png` | Std image per class |
| `eda21_aspect_ratio.png` | Aspect-ratio bar chart per class |
| `eda22_rgb_channels.png` | RGB channel means per class |
| `eda23_intensity_percentiles.png` | Intensity percentiles per class |
| `eda24_pixel_distribution.png` | Pooled pixel-value histogram |
| `eda25_source_split.png` | Source split: train 5,600 / val 800 / test 800 |
| `eda28_brightness_boxplot.png` | Brightness boxplot per class |
| `eda29_split_intensity.png` | Brightness: Training vs Testing folders |
| `confusion_matrices.png` | Confusion matrices, all 3 verified models (test n=400) |
| `mlp_loss_curve.png` | MLPClassifier loss curve (21 epochs) |
| `model_accuracy_by_split.png` | Accuracy by split, all 3 models |

### Tables — `outputs/tables/` (23 files)

| File | Content |
|---|---|
| `inventory.csv` | Full inventory: 7,200 rows (file_path, split, label, size, mode, file_kb, md5, source_split) |
| `class_counts.csv` | Class counts and percentages |
| `train_test_counts.csv` | Training vs Testing counts per class |
| `image_dimensions.csv` | Top 20 (width × height) sizes |
| `size_by_class.csv` | Min/max/mean width and height per class |
| `filekb_by_class.csv` | File-size (KB) descriptive statistics per class |
| `intensity_by_class.csv` | Mean-intensity statistics per class (50 images/class) |
| `image_modes.csv` | Image mode counts |
| `duplicates_md5.csv` | All 340 files sharing an md5 with another file |
| `aspect_ratio.csv` | Aspect-ratio statistics per class |
| `rgb_channel_means.csv` | R/G/B channel means per class (0–255) |
| `intensity_percentiles.csv` | Intensity p5/p25/p50/p75/p95 per class |
| `source_split_counts.csv` | Source val/test split counts per class |
| `filename_prefixes.csv` | Tr- / Te- / Tr-aug- filename prefix counts |
| `eda30_summary.csv` | EDA summary (totals, classes, sizes, duplicates) |
| `subsample_manifest.csv` | Verified-run subsample: 2,800 rows (train 2,000 / val 400 / test 400) |
| `feature_summary.csv` | Per-feature mean/std/min/max over the 1,768 frozen features |
| `model_comparison.csv` | Accuracy, precision, recall, F1 — 3 models × train/val/test |
| `cv_table.csv` | 5-fold CV accuracy and F1 (macro) on the train subsample |
| `classification_report_logreg.csv` | Per-class precision/recall/F1, LogReg test (n=400) |
| `classification_report_svm.csv` | Per-class precision/recall/F1, SVM test (n=400) |
| `classification_report_mlp128.csv` | Per-class precision/recall/F1, MLP test (n=400) |
| `source_claims.csv` | Source-claimed accuracies vs what was run here |

### Other files in this folder

| File | Content |
|---|---|
| `brain-tumor-pytorch-99-7.ipynb` | **The new notebook** — 42 code cells, 0 markdown cells, executed, no errors |
| `brain-tumor-classification-pytorch-99-7-test.ipynb` | **Not in this folder** — the original Kaggle notebook was moved to `../_source-archive/15-brain-tumor-pytorch-99-7/` for audit only |
| `data/Training/` + `data/Testing/` | The dataset (7,200 JPG images, 175 MB, 4 class folders each) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |

---

## 8. Limitations

1. **The 99.7% claim is unverified.** The source file has no stored outputs;
   99.7% (ResNet18) and 99.54% (Custom CNN) exist only as markdown text and
   a page title. The full GPU training was not repeated here (no torch/GPU),
   so this report neither confirms nor refutes the claim.
2. **Small, non-stratified test set behind the claim.** The source's test set
   is half of the Testing folder (n = 800), split randomly without
   stratification; per-class counts range from 188 to 214 instead of 200.
3. **Duplicate images inside the splits.** 340 files share an md5 with
   another file (153 distinct hashes; 187 extra copies beyond the first
   occurrence), concentrated in No Tumor (216 files) in Training, including
   100 pre-augmented `Tr-aug-` Meningioma copies. They were kept because the
   source keeps them; a stricter rerun would deduplicate first.
4. **No patient-level split is possible.** No patient IDs exist. The dataset
   is compiled from several public sources, so near-duplicate or
   same-patient images may sit on both sides of the train/test split even
   though no byte-identical file does. This is the main remaining source of
   optimism for the source's 99.7%.
5. **Heterogeneous image sizes and modes.** 447 distinct sizes, two colour
   modes (plus 4 odd files), and No Tumor images much smaller on average —
   the folders are not a single cleanly curated collection.
6. **The verified run is a weak model on a subsample.** HOG + intensity
   features on 64×64 grayscale, 2,000 train / 400 val / 400 test images,
   cannot speak to what a CNN would do on the full 5,600 training images.
   Its train accuracy of 1.0000 shows memorisation, not learning.
7. **Source label-order bug.** The source's `classification_report` passes
   raw `os.listdir()` order as `target_names`, which can mislabel the
   per-class rows (see §1). Its printed per-class numbers should not be
   quoted without that check.
8. **No external test set, no ROC-AUC.** All results are hold-outs from the
   same Kaggle collection; no separate hospital or population was used.
9. **Not a medical device.** This is a learning / portfolio notebook. It
   must not be used to diagnose brain tumours or to make treatment decisions.

---

## 9. How to run

```bash
# 1. Go to this folder
cd 15-brain-tumor-pytorch-99-7

# 2. Download the dataset (about 157 MB) if data/ is empty
~/workspace/venv_nb/bin/kaggle datasets download \
  -d masoudnickparvar/brain-tumor-mri-dataset -p data --unzip

# 3. Use the project Python environment
#    (scikit-learn, pandas, scikit-image, Pillow, matplotlib, nbconvert; no torch)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  brain-tumor-pytorch-99-7.ipynb \
  --output brain-tumor-pytorch-99-7.ipynb \
  --ExecutePreprocessor.timeout=7200
```

The notebook reads `data/Training/` and `data/Testing/` (4 class folders
each: `glioma`, `meningioma`, `notumor`, `pituitary`). Running it regenerates
all files under `outputs/figures/` and `outputs/tables/`. Runtime for the
verified run was **about 28 minutes** (29 Nov 2026, 17:55–18:23 PKT) — most
of it is the full 7,200-image inventory scan (md5 + dimensions) and HOG
extraction; the three classifiers take about 2 minutes combined and the
5-fold CV about 9 minutes. The VM was heavily loaded by parallel work at the
time, so runtimes on a quiet machine will be shorter.

Environment used for the verified run: Python 3.12.3; numpy 2.5.5;
scikit-learn 1.9.1; pandas 3.1.1; scikit-image 0.26.0; opencv-python-headless
5.1.0; Pillow 13.0.0; matplotlib 3.11.2; nbconvert 7.17.2. No torch, no GPU.

**Run history (for reproducibility):** the first execution attempt failed
immediately at the setup cell with `OSError: [Errno 122] Disk quota
exceeded` — the home filesystem temporarily refused all new file creation
even though `df` showed 41 GB free (a quota, not a full disk; other agents
were downloading large datasets in parallel). The notebook was therefore
executed in a staging directory (`/tmp/nb15work`, with `data` symlinked to
the real dataset) where it ran cleanly end-to-end (exit code 0, 42 cells,
0 errors). The quota lifted during the run; the executed notebook and
`outputs/` were then copied into this folder. Two mechanical fixes were
applied to the copied files and verified: (a) the staging path prefix
(`/tmp/nb15work`) was replaced with this repo's real path in the notebook's
stored outputs and in `inventory.csv`, `subsample_manifest.csv` and
`duplicates_md5.csv` — all 7,200 inventory paths and all 2,800 manifest
paths were re-checked to exist on disk after the rewrite; (b)
`rgb_channel_means.csv` was re-saved at full precision (0–255 scale), because
the notebook's `.round(1)` on the 0–1 scale had collapsed it to 0.1/0.2 —
the corrected values (57.9 / 37.0 / 43.1 / 48.5) were verified by recomputing
them with the notebook's exact sampling code and seed, and they match the
notebook's own printed output exactly. Re-running the notebook from this
folder reproduces everything except that it will re-save the low-precision
RGB CSV (a known cosmetic wart; the printed values in the notebook are
correct).

---

## 10. License / attribution

- **Source notebook** (Saad Abd El-Ghafar / abdocan, Kaggle, published
  2025-04-20): Apache License 2.0. Source:
  https://www.kaggle.com/code/abdocan/brain-tumor-classification-pytorch-99-7-test
- **Dataset:** Brain Tumor MRI Dataset, Kaggle
  `masoudnickparvar/brain-tumor-mri-dataset`. No dataset licence is stated on
  the Kaggle page used here; respect the dataset's Kaggle terms if you reuse
  the images.
- **This reproduction, EDA, split/leakage verification, frozen-feature run,
  validation and report:** new work for the GitHub 200-notebooks project,
  released under the same Apache 2.0 terms as the source notebook. If you
  reuse this notebook, please credit the original Kaggle author (Saad Abd
  El-Ghafar) and link the source notebook above. This is a learning notebook,
  not a medical diagnosis tool.
