# CNNs vs Vision Transformers: a hands-on tutorial

Course tutorial for **IE 582** (Penn State). Nine Jupyter notebooks build a convolutional network
and a Vision Transformer from scratch in PyTorch, train both on CIFAR-10 with one shared recipe, and
then take them apart: inductive bias, positional embeddings, patch size, interpretability, errors,
calibration, robustness, data scale and pre-training. Every notebook explains each step in text
first, then implements it.

Every notebook opens directly in Google Colab (choose *Runtime → Change runtime type → GPU*):

| # | Notebook | Contents | |
|---|---|---|---|
| 00 | Setup and data | CIFAR-10, train/validation/test discipline, augmentation, loaders | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ie582-fall2026/ie582-cnn-vs-vit-tutorial/blob/main/notebooks/00_setup_data.ipynb) |
| 01 | Convolutions and a small CNN | cross-correlation from scratch, padding/stride, pooling, equivariance tests, receptive fields, BatchNorm, SmallCNN, MACs | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ie582-fall2026/ie582-cnn-vs-vit-tutorial/blob/main/notebooks/01_convolution_cnn.ipynb) |
| 02 | Attention and the Transformer block | attention as kernel regression, scaled dot-product and multi-head attention, permutation equivariance, positional encodings, LayerNorm, Pre-LN vs Post-LN | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ie582-fall2026/ie582-cnn-vs-vit-tutorial/blob/main/notebooks/02_attention_transformer.ipynb) |
| 03 | The Vision Transformer | patches, patch embedding = strided convolution, class token, SmallViT, cost vs patch size, set invariance without positions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ie582-fall2026/ie582-cnn-vs-vit-tutorial/blob/main/notebooks/03_vision_transformer.ipynb) |
| 04 | Training both models | cross-entropy, AdamW, warm-up + cosine, training loop, reading training curves, augmentation, Mixup and CutMix | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ie582-fall2026/ie582-cnn-vs-vit-tutorial/blob/main/notebooks/04_training.ipynb) |
| 05 | Inductive bias | translation, patch shuffling, positional-embedding and patch-size ablations, learned position maps, attention distance, effective receptive fields, small-data ViT fixes | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ie582-fall2026/ie582-cnn-vs-vit-tutorial/blob/main/notebooks/05_inductive_bias.ipynb) |
| 06 | Interpretability | saliency, Integrated Gradients, occlusion, Grad-CAM, attention maps and rollout, randomization sanity checks, CKA | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ie582-fall2026/ie582-cnn-vs-vit-tutorial/blob/main/notebooks/06_interpretability.ipynb) |
| 07 | Errors, calibration, robustness | test-set evaluation, confusion, confident errors, calibration and temperature scaling, corruptions, Fourier view | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ie582-fall2026/ie582-cnn-vs-vit-tutorial/blob/main/notebooks/07_error_analysis_robustness.ipynb) |
| 08 | Data scale and pre-training | the ViT paper's scaling argument, data-scaling curves for our models, fine-tuning pre-trained ResNet-18 and ViT-B/16 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ie582-fall2026/ie582-cnn-vs-vit-tutorial/blob/main/notebooks/08_scale_pretraining.ipynb) |

**Mini-Project IV starter:** `notebooks/assignment_starter.ipynb` runs on Colab's free T4 GPU, downloads
every trained model of the assignment and gives a code skeleton for every task.
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ie582-fall2026/ie582-cnn-vs-vit-tutorial/blob/main/notebooks/assignment_starter.ipynb)

## How the notebooks work

* **Saved outputs.** All notebooks were executed end to end on one NVIDIA RTX A6000; the figures and
  numbers you see when you open them are from that run.
* **Shared code.** Code cells that begin with `#| export` are collected into `ie582_tutorial.py` (the
  idea of d2l's `#@save`; Colab reserves `#@` comments for its forms, so we use the nbdev spelling). Later notebooks `from ie582_tutorial import *` instead of
  repeating earlier code. No model is imported from a library, except the pre-trained networks in
  Notebook 08.
* **Trained models.** Notebook 04 (and 05, 08) train models. Each trained model is also published as
  an asset of the [`v1` release](https://github.com/ie582-fall2026/ie582-cnn-vs-vit-tutorial/releases/tag/v1),
  and the notebooks download it instead of retraining, so you can open Notebook 06 directly.
* **Illustrations.** Every concept is introduced with a figure: diagrams drawn for this tutorial
  (`tools/figures/fig_NN.py`, modelled on the clearest designs in d2l, Prince's *Understanding Deep
  Learning*, Bishop & Bishop, Goodfellow et al. and the original papers), animated GIFs, and a few
  original figures from *Dive into Deep Learning* (CC BY-SA 4.0), `conv_arithmetic` (MIT) and the
  official ViT repository (Apache 2.0); see `figures/third_party/README.md`. Cells marked
  `# Interactive:` contain ipywidgets controls (they work in Colab and Jupyter, not in GitHub's preview;
  the saved outputs show each control's starting setting as a static figure, because `tools/run.sh`
  executes the notebooks with `IE582_HEADLESS=1`).
* **Switches** in the first code cell of every notebook:
  * `QUICK = True`: every training run uses 2,000 images and 2 epochs (minutes on a free Colab GPU;
    results are then only illustrative). Also settable with the environment variable `IE582_QUICK=1`.
  * `RETRAIN = True`: ignore saved models and train everything again.

## Running locally

```bash
git clone https://github.com/ie582-fall2026/ie582-cnn-vs-vit-tutorial.git
cd ie582-cnn-vs-vit-tutorial
pip install -r requirements.txt
jupyter lab notebooks/
```

CIFAR-10 (about 170 MB) is downloaded to `data/` on first use.

## Repository layout

```
notebooks/        the nine tutorial notebooks (generated, with outputs)
sources/          the notebook sources (*.nbsrc: "%% md" / "%% code" cells)
ie582_tutorial.py shared code collected from `#| export` cells (generated)
results/<run>/    config.json, history.csv, summary.json for every training run
tools/build.py    sources -> notebooks + ie582_tutorial.py
tools/run.sh      execute notebooks in place
tools/release.sh  upload trained checkpoints to the GitHub release
tools/figures/    figure scripts (python tools/figures/make_all.py) -> figures/
figures/          illustrations (figures/third_party/ keeps its own licenses)
```

To change a notebook, edit `sources/NN_*.nbsrc`, run `python tools/build.py` (outputs of unchanged
cells are kept), then re-execute with `bash tools/run.sh notebooks/NN_*.ipynb`.

## References

The tutorial's structure and several explanations follow *Dive into Deep Learning* (Zhang, Lipton,
Li, Smola; https://d2l.ai), *Deep Learning* (Goodfellow, Bengio, Courville, 2016),
*Understanding Deep Learning* (Prince, 2023) and *Deep Learning: Foundations and Concepts* (Bishop &
Bishop, 2024). Paper references are listed at the end of each notebook.

## License

Code: MIT (`LICENSE`). Text and our own figures: CC BY 4.0 (`LICENSE-TEXT.md`). Files in
`figures/third_party/` keep their original licenses (CC BY-SA 4.0, MIT, Apache 2.0), listed in
`figures/third_party/README.md`.
