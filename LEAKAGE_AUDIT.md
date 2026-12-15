# PanNuke patch-level leakage audit

The audit has two stages. A pre-split audit used decoded-pixel SHA-256, perceptual hashes and geometric verification on the eligible PanNuke release. A separate follow-up added frozen DINOv2 retrieval on the authorized development cohort. The follow-up assessed patch-level duplication and overlap. It had no access to the locked evaluation cohort.

## Retrieval and verification

Each RGB patch is resized over its full field of view to 224 × 224 pixels and normalized with the DINOv2 release's channel statistics. The frozen ViT-S/14 encoder produces a CLS vector for each of eight rotations and reflections. L2-normalized CLS vectors are averaged and normalized again. Exact blockwise cosine search retrieves the three nearest neighbors per image. Each unordered pair is evaluated once alongside eligible historical flags and decoded-pixel SHA-256 matches. [DINOv2 paper](https://arxiv.org/abs/2304.07193)

Cosine proposes candidates. Exact duplication requires matching decoded-pixel SHA-256 and array equality. The direct near-duplicate rule uses at least two of pHash, dHash and Haar hash within four bits after orientation selection, SSIM ≥ 0.96 and NCC ≥ 0.95. It also requires at least three 36 × 36 tiles with matching local structure after subtracting a Gaussian illumination field (σ = 2 pixels on the 144 × 144 verifier raster). Each tile must have residual RMS ≥ 1 in both images and residual NCC ≥ 0.65. The affine branch uses mutual SIFT ratio matches, RANSAC and registered SSIM/NCC. It evaluates both native and reflected registrations. The nominal overlap rule requires ≥6 inliers, an inlier ratio ≥0.75, spatial support ≥0.05, estimated overlap ≥0.55 and <0.94, median reprojection error ≤2 resized pixels, SSIM ≥0.90 and NCC ≥0.93. Near-full registrations require stronger support, more inliers and higher photometric agreement. [Implementation and thresholds](src/leakage_audit.py)

For same-tissue development pairs, sufficient texture, weak geometric correspondence in both orientations, and D4-aligned NCC below 0.65 support a moderate-confidence similar-tissue assessment for the transforms tested. Other unverified pairs remain unresolved. No image-based score establishes common patient or slide identity.

## Run on an authorized collection

Use Python 3.12 and the repository's [base dependencies](requirements.txt). Install the audit dependencies from `requirements-audit.txt`. For PanNuke, obtain the source files and usage terms from [University of Warwick](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/). Supply a directory of decoded RGB patches that you can lawfully analyze.

Download only `config.json`, `preprocessor_config.json` and `model.safetensors` from the [pinned DINOv2 release](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) into a local weights directory. The program verifies the configuration blob identifiers and the weights SHA-256 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1` before loading the checkpoint offline. The release is Apache-2.0. Dataset and model files are distributed by their respective publishers.

```bash
python -m pip install -r requirements.txt -r requirements-audit.txt
python -m src.leakage_audit --self-check
python -m src.leakage_audit --images ./rgb --weights ./dinov2-small --device cpu --output ./pairs.jsonl
python -m src.leakage_audit --images ./rgb --weights ./dinov2-small --benchmark-csv ./controls.csv --output ./controls.json
```

Use `--device cuda` with a compatible PyTorch installation. Reduce `--batch` for smaller GPUs. `pairs.jsonl` contains local filenames and pair evidence. Use the aggregate benchmark JSON when sharing results.

For controlled verification, supply CSV columns `image,group,tissue,partition` with unique filenames, reliable group identifiers, tissue labels, and a partition of `fit` or `check`. Assign each group to just one partition. Include same-tissue examples from distinct groups in each partition. The benchmark generates transformations of known common patches, unrelated procedural textures, and nearest same-tissue pairs from different supplied groups. Treat the latter as negative proxies because their true slide or patient relationships may be unknown. The fit partition selects a cosine-only operating point for ablation. Verification uses the separate check partition. Strict and relaxed verification gates are sensitivity analyses around the nominal multi-evidence rule.

## Observed results

| Measure | Historical pre-split audit | Development follow-up |
|---|---:|---:|
| Eligible RGB patches | 7,901 | 6,321 |
| Candidate pairs evaluated | 78,964 | 15,017 |
| Confirmed exact pairs | 0 | 0 |
| Near-duplicate flags meeting the rule used for that stage | 2 | 0 |
| Confirmed spatial overlaps | 0 | 0 |
| Components formed by the stage's accepted edges | 1 | 0 |
| Unresolved candidate pairs | 70 | 3,128 |

The historical audit attempted geometric verification on 25,310 pairs. Top-three DINOv2 retrieval produced 14,979 unique pairs, of which 14,332 were absent from historical candidates. All 48 eligible historical uncertain pairs remained unresolved. The follow-up classified 11,889 candidates as similar tissue with moderate confidence for the tested transforms. It found no confirmed edge across development validation folds.

Four low-texture pairs passed the original direct hash and photometric rule. Two were historical flags and two were new retrievals. Strong normalized grayscale agreement co-occurred with absent or weak matching local structure and no supported affine fit. The refined rule retains all four as unresolved. This safeguard was added during error review. The affected groups were excluded from the subsequent controlled benchmark.

### Controlled verification and ablation

Each group-disjoint partition used 24 anchors and 240 pairs. The held-out partition included 192 transformed positive pairs, 24 independently generated procedural negatives, and 24 same-tissue hard negative proxies. The cosine-only rule selected a threshold of 0.99 on the fit partition under a 5% FPR constraint. The multi-evidence verifier uses no cosine cutoff.

| Rule on the held-out pairs | TP / 192 | FP / 48 | Precision | Recall | F1 | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exact SHA-256 | 0 | 0 | — | 0.000 | 0.000 | 0.000 | 1.000 |
| Two perceptual hashes | 142 | 0 | 1.000 | 0.740 | 0.850 | 0.000 | 0.260 |
| Affine plus registered photometry | 179 | 0 | 1.000 | 0.932 | 0.965 | 0.000 | 0.068 |
| DINOv2 cosine ≥0.99 | 119 | 0 | 1.000 | 0.620 | 0.765 | 0.000 | 0.380 |
| Multi-evidence verification | 184 | 0 | 1.000 | 0.958 | 0.979 | 0.000 | 0.042 |

The SHA-256 ablation used transformed positives; pixel equality also passed a separate synthetic fixture. The strict, nominal, and relaxed verification rules each accepted 184 positives with zero observed false positives in the held-out controls. For cosine cutoffs 0.93, 0.95, 0.97 and 0.99, the corresponding TP/FP counts were 187/36, 178/30, 169/20 and 119/0. The choice of cosine cutoff materially changes the trade-off.

Using the held-out development gallery, top-three retrieval found the original anchor for 190/192 positive queries. The complete retrieval-plus-verification check passed 184/192. Top-three retrieval was 24/24 for rotation by multiples of 90°, reflection, resizing, JPEG, brightness/contrast and the optical-density stain proxy, and 23/24 for small-angle rotation and cropped input. The verifier accepted 23/24 pairs for each transformation. Crop retrieval used the original patch as the gallery target, and the verification comparison used two overlapping crops. The eight verifier misses all lacked enough mutual SIFT matches for affine verification and did not meet the direct rule. The nominal verifier accepted 0/24 in each negative stratum.

## Limitations for reporting

The public repository omits cohort membership and internal split material. Users can reproduce the workflow and evaluate their own cohorts. Exact project-level results require the protected development artifacts. The controlled benchmark estimates behavior for its chosen perturbations and proxy negatives. It does not measure real-world recall across all image pairs. Top-three retrieval may miss retrievable relationships, and affine SIFT can miss low-texture, very small, non-affine, or severely altered overlap. Results among augmentations of a shared patch are correlated.

The PanNuke publications discuss source slides and patch generation. The released Warwick fold archives supply RGB patches, masks and tissue types. The audited release and the authors' metric materials provide no verified mapping from released patches to patient, slide, WSI or source coordinates. Patient- and WSI-level independence therefore remains unverified. [PanNuke original paper](https://doi.org/10.1007/978-3-030-23937-4_2), [PanNuke extension](https://arxiv.org/abs/2003.10778), [Warwick distribution](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/), [Authors' metrics](https://github.com/TissueImageAnalytics/PanNuke-metrics)

When using the audit, cite both PanNuke papers, the DINOv2 paper by Oquab et al., and this repository at the commit used. See [research-use permissions](LICENSE.md).
