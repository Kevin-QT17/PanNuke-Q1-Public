# Public experimental settings

## Data and validation

The training framework takes caller-supplied loaders. Define and document your independent evaluation partitions before running experiments. Keep known related patches from the same patient, slide, or duplicate group together when the relationships are verifiable. State which grouping metadata is unavailable. Use the optimization cohort only for fitting parameters, preprocessing statistics, and class weights. Keep independent assessment data outside development and checkpoint selection.

A batch supplies `image` as a float tensor B×3×H×W, `foreground` as a nonnegative integer tensor B×H×W×5, and `tissue` as one string per image. Image normalization is adapter-specific. In the five mask channels, 0 is background and positive values identify individual nuclei. The channel order is neoplastic, inflammatory, connective, dead, epithelial. Decode predictions at the same spatial resolution as the reference.

## Training and selection

- Log the data source, independent partition design, initialization, model revision, optimization settings, preprocessing, augmentation, seeds chosen for your experiment, batch size, accumulation, runtime, and hardware.
- Evaluate the optimization cohort and validation cohort using the same loss and metrics in evaluation mode. Use identical metric and checkpoint rules across methods in a comparison.
- The framework's gap eligibility rule requires each absolute train-evaluation–validation gap in loss, Dice and IoU to be strictly below 0.10. Rank eligible checkpoints by highest instance Macro-F1, highest Dice, highest IoU, lowest validation loss, then earliest epoch.
- Set an epoch budget and early-stopping patience before training. The loop stops when neither validation rank nor validation loss improves within patience. A small gap is a generalization check; report the observed absolute quality separately.
- Compare results under the same declared data, inference and evaluation conditions. Save the checkpoint provenance and history even when no candidate qualifies.

## Metric conventions

Instance matching is one-to-one at IoU strictly greater than 0.50. The assignment maximizes the number of accepted matches and then their total IoU. Instance Macro-F1 pools class counts across images before averaging the available foreground classes. A mismatched class contributes both a class-specific false positive and a false negative. Detection F1 ignores categories. Dice and IoU use pooled foreground pixels. The metric module also reports AJI, AJI+, per-class and per-tissue PQ, bPQ and mPQ. Consult the code for empty-ground-truth handling and averaging. [PanNuke reference scoring](https://github.com/TissueImageAnalytics/PanNuke-metrics)
