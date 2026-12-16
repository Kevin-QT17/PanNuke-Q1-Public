"""Headless learning curves for the shared training-history schema."""


def plot_curves(history, telemetry, result, destination):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(14, 11), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 3).flatten()
    epochs = [row["epoch"] for row in history]
    panels = (
        ("Loss", (("Optimization", "optimization_loss"), ("Train eval", "training_evaluation_loss"), ("Selection", "validation_loss"))),
        ("Dice", (("Train eval", "training_dice"), ("Selection", "validation_dice"))),
        ("IoU", (("Train eval", "training_iou"), ("Selection", "validation_iou"))),
        ("Instance Macro-F1", (("Train eval", "training_instance_macro_f1"), ("Selection", "validation_instance_macro_f1"))),
        ("Detection and PQ", (("Detection F1", "instance_detection_f1"), ("mPQ", "mPQ"), ("bPQ", "bPQ"))),
        ("Absolute gap", (("Loss", "gap_loss"), ("Dice", "gap_dice"), ("IoU", "gap_iou"))),
        ("Learning rate", (("LR", "learning_rate"),)),
        ("Gradient norm before clipping", (("Mean", "gradient_norm_mean"), ("Maximum", "gradient_norm_max"))),
    )
    markers = (("Best eligible", "best_eligible", "#22724c", "--"),
               ("Best unconstrained", "best_unconstrained", "#8d471e", ":"),
               ("Minimum selection loss", "minimum_validation_loss", "#613384", "-."))
    for axis, (title, series) in zip(axes, panels):
        for label, key in series:
            y = [row.get(key, row.get("validation_metrics", {}).get(key, telemetry.get(str(row["epoch"]), {}).get(key)))
                 for row in history]
            axis.plot(epochs, y, label=label, marker=".")
        if title == "Absolute gap":
            axis.axhline(.1, color="#555555", linewidth=.8)
        for _, key, color, style in markers:
            checkpoint = result.get(key)
            if checkpoint:
                axis.axvline(checkpoint["epoch"], color=color, linestyle=style, alpha=.7)
        axis.axvline(epochs[-1], color="#555555", linewidth=.7)
        axis.set(title=title, xlabel="Epoch")
        axis.legend(loc="best", fontsize=7)
    for label, key, color, style in markers:
        record = result.get(key)
        axes[-1].plot([], [], color=color, linestyle=style, label=f"{label}: {record['epoch'] if record else 'unavailable'}")
    axes[-1].plot([], [], color="#555555", label=f"Stop: {epochs[-1]} ({result.get('stop_reason', 'unknown')})")
    axes[-1].legend(loc="center", frameon=False)
    axes[-1].axis("off")
    figure.savefig(destination, dpi=135)
