# PanNuke Q1 Public

A research framework for instance segmentation and classification of nuclei in histology images. This release provides a PyTorch training loop, checkpoint selection, evaluation metrics, and a CPU walkthrough using synthetic masks.

**Reproducibility scope.** The public release does not provide the team's internal split, manifest, or exact experiment configurations. It supports independent experiments on separately defined cohorts and reproduces the synthetic walkthrough. It does not reproduce the team's exact experiments or results.

The [leakage audit](LEAKAGE_AUDIT.md) documents DINOv2 retrieval, independent image verification, benchmark results, and patient/slide provenance limits. The command-line implementation accepts an image collection you are authorized to audit.

## Training and local runtimes

Run `python -m src.public_demo` to verify the training interface on synthetic patches. Run `python -m src.check_training_resume` to compare uninterrupted and epoch-boundary resumed training with a weighted sampler. Use `--device cuda` on a compatible CUDA system. The test checks sample order, model and optimizer tensors, scheduler and scaler state, and Python, NumPy, PyTorch, sampler and loader RNG states. This fixture uses deterministic operations. Record model-specific nondeterminism separately.

The shared trainer saves the best eligible, best unconstrained, minimum validation loss and latest checkpoints. Selections from the same epoch share a weights file through filesystem hard links when supported. The latest checkpoint additionally holds optimizer, scheduler, scaler, RNG and sampler state. Resume an interrupted run from that checkpoint with the same configuration and loader setup. A legacy weighted-sampler checkpoint without RNG state cannot recover the exact interrupted trajectory.

On Windows, use the same account for training and local reporting. Check that a second process under that account can open and replace a disposable summary in the output directory before a long run. Save validation metrics and inference timings before plotting. Use `MPLBACKEND=Agg` for unattended Matplotlib rendering, and record plotting and publication separately from training and checkpoint selection. A saved checkpoint and its epoch history can be used to rebuild plots after a rendering failure.

With Matplotlib available, `src.learning_curves.plot_curves` renders the shared history with a headless canvas. It marks the eligible, unconstrained and minimum-validation-loss checkpoints and accepts optional gradient summaries. The figure uses saved metrics and can be rebuilt on CPU.

### Use Colab as a local interface

If the existing environment has Jupyter Notebook 7 and Jupyter Server, start it in a foreground terminal from your project directory. Use the same interpreter and local dependencies as your training environment.

```powershell
python -m notebook --no-browser --ServerApp.ip=127.0.0.1 --ServerApp.port=8888 --ServerApp.port_retries=0 --ServerApp.allow_origin=https://colab.research.google.com --ServerApp.allow_credentials=True
```

Keep Jupyter token authentication enabled. In Colab, choose **Connect → Connect to local runtime** and paste the loopback URL shown in the terminal into the connection dialog. Keep the token out of cells, logs and source control. Enable **Omit code cell output when saving** in Notebook settings before executing trusted project cells. Treat the local notebook as the authoritative file. Export any intended notebook edits with outputs cleared and review them before saving them locally. [Google Colab local runtime documentation](https://research.google.com/colaboratory/local-runtimes.html)

Verify the connection with a small, trusted cell that checks the interpreter, local working directory and CUDA device. Test writing and deleting a disposable file in the intended local output directory. Run long jobs from a separate local foreground terminal. Artifacts then remain available when the browser disconnects.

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

For adapters that regress distances within sampled intervals, [the masked interval loss](src/lsp_radial.py) selects supervised elements before applying `log1p` and the hinge loss. It accepts unbounded upper intervals and returns a differentiable zero when a batch has no supervised elements. Prediction, matching and evaluation remain the adapter's responsibilities.

See [research-use permissions](LICENSE.md) for this repository. The dataset follows [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and Warwick's usage rules. Cite both PanNuke publications when reporting work with the dataset. Cite the repository URL and the commit you used when reporting experiments with this framework.

- Gamper et al. (2019), *PanNuke: An Open Pan-Cancer Histology Dataset for Nuclei Instance Segmentation and Classification*. [DOI](https://doi.org/10.1007/978-3-030-23937-4_2)
- Gamper et al. (2020), *PanNuke Dataset Extension, Insights and Baselines*. [arXiv](https://arxiv.org/abs/2003.10778)
- Tissue Image Analytics Centre, University of Warwick, *PanNuke evaluation code*. [Official repository](https://github.com/TissueImageAnalytics/PanNuke-metrics)
