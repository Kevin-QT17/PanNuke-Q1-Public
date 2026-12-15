# PanNuke Q1 Public

A research framework for instance segmentation and classification of nuclei in histology images. This release provides a PyTorch training loop, checkpoint selection, evaluation metrics, and a CPU walkthrough using synthetic masks.

**Reproducibility scope.** The public release does not provide the team's internal split, manifest, or exact experiment configurations. It supports independent experiments on separately defined cohorts and reproduces the synthetic walkthrough. It does not reproduce the team's exact experiments or results.

The [leakage audit](LEAKAGE_AUDIT.md) documents DINOv2 retrieval, independent image verification, benchmark results, and patient/slide provenance limits. The command-line implementation accepts an image collection you are authorized to audit.

## PanNuke dataset

PanNuke is an H&E histology benchmark with **7,901 RGB patches** of **256 × 256 pixels**, covering **19 tissue types** and **five nucleus classes**. The classes are neoplastic, inflammatory, connective, dead, and epithelial. [PanNuke Dataset Extension](https://arxiv.org/abs/2003.10778) · [PanNuke release statistics](https://huggingface.co/datasets/RationAI/PanNuke)

The [official University of Warwick download page](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/) provides the archives and the original benchmark protocols. Download from Warwick to a separate directory under your control. Record the archive hashes and the partition protocol you choose for your own experiment. Import authorized images and labels into your own loader and keep related samples together when verified group metadata is available.

## Getting started

Use Python 3.12 with a [PyTorch build](https://pytorch.org/get-started/locally/) that matches your device. The walkthrough runs on CPU and requires no dataset download.

```sh
git clone https://github.com/Kevin-QT17/PanNuke-Q1-Public.git
cd PanNuke-Q1-Public
python -m pip install -r requirements.txt
python -m src.public_demo
```

The walkthrough trains a small model on synthetic images, evaluates it, saves a checkpoint in a temporary directory, and resumes from it. The [walkthrough notebook](notebooks/Public_Walkthrough.ipynb) also shows direct evaluation of five-channel instance masks.

## Integrate a model

1. Supply three PyTorch loaders in this order: optimization, training evaluation, and held-out validation. The training-evaluation loader should cover the optimization cohort without stochastic augmentation.
2. Implement the adapter methods `forward(model, batch)`, `loss(outputs, batch)`, and `decode(outputs, batch)`. Define architecture-specific normalization and losses in the adapter. See [Experimental Settings](EXPERIMENTAL_SETTINGS.md) for data shapes and selection rules.
3. Create the model, optimizer, optional scheduler, and `RunOptions`. Move the model to its device before creating the optimizer. Call `src.pannuke_training.train(model, adapter, optimizer, scheduler, loaders, options, directory)`. Keep the run identity and settings consistent when resuming.
4. Score independently produced masks with `Metrics.add(reference, prediction, tissue)` and `Metrics.summary()` from [pannuke_metrics.py](src/pannuke_metrics.py). Report the split, data provenance, evaluation protocol, and hardware alongside your results.

## Use and citation

See [research-use permissions](LICENSE.md) for this repository. The dataset follows [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and Warwick's usage rules. Cite both PanNuke publications when reporting work with the dataset. Cite the repository URL and the commit you used when reporting experiments with this framework.

- Gamper et al. (2019), *PanNuke: An Open Pan-Cancer Histology Dataset for Nuclei Instance Segmentation and Classification*. [DOI](https://doi.org/10.1007/978-3-030-23937-4_2)
- Gamper et al. (2020), *PanNuke Dataset Extension, Insights and Baselines*. [arXiv](https://arxiv.org/abs/2003.10778)
- Tissue Image Analytics Centre, University of Warwick, *PanNuke evaluation code*. [Official repository](https://github.com/TissueImageAnalytics/PanNuke-metrics)
