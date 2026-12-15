"""Image similarity and geometric verification for user-supplied image collections."""

import argparse
import csv
from collections import defaultdict
from hashlib import file_digest, sha1, sha256
from itertools import combinations
import json
import math
from pathlib import Path

import cv2
import numpy as np


CFG = dict(side=144, sift_features=100, min_matches=6, lowe_ratio=.78,
           ransac_seed=147, ransac_error_px=3.)
BITS = np.array([int(value).bit_count() for value in range(256)], dtype=np.uint8)
sift = cv2.SIFT_create(nfeatures=CFG["sift_features"])
BF_L2 = cv2.BFMatcher(cv2.NORM_L2)

MODEL_ID = "facebook/dinov2-small"
MODEL_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
WEIGHT_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
MODEL_CONFIG_BLOBS = {
    "config.json": "5664b325e6258d3960fad8c4c1cff958f3cc2272",
    "preprocessor_config.json": "ff5b47c2edcd1d3556d63c01a65d93b58b9efce1",
}
ENCODER_PROTOCOL = "cls-normalize-average-8-d4-full-field-224-v1"
VERIFIER_PROTOCOL = "d4-phash-dhash-whash-sift-affine-structure-v2"
NEAR = dict(hash_bits=4, ssim=.96, ncc=.95)
SPATIAL = dict(inliers=6, inlier_ratio=.75, support_fraction=.05, overlap_fraction=.55,
               near_overlap_limit=.94, reprojection_px=2., ssim=.90, ncc=.93)
NEAR_RELAXED = dict(hash_bits=6, ssim=.93, ncc=.93)
SPATIAL_RELAXED = dict(inliers=6, inlier_ratio=.65, support_fraction=.04, overlap_fraction=.50,
                       near_overlap_limit=.95, reprojection_px=2.5, ssim=.86, ncc=.89)
NEAR_STRICT = dict(hash_bits=3, ssim=.98, ncc=.97)
SPATIAL_STRICT = dict(inliers=10, inlier_ratio=.80, support_fraction=.08, overlap_fraction=.60,
                      near_overlap_limit=.94, reprojection_px=1.5, ssim=.93, ncc=.96)
STRUCTURE = dict(tile_side=36, residual_sigma=2.0, min_tile_rms=1.0, min_tile_ncc=.65, min_tiles=3)


def verify_weights(folder):
    folder = Path(folder)
    for name, expected in MODEL_CONFIG_BLOBS.items():
        raw = (folder / name).read_bytes()
        actual = sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if actual != expected:
            raise ValueError(f"Unexpected DINOv2 release file: {name}")
    with (folder / "model.safetensors").open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != WEIGHT_SHA256:
            raise ValueError("DINOv2 weight SHA-256 does not match the pinned release.")


class DinoEncoder:
    def __init__(self, folder, device="cuda"):
        import torch
        from transformers import Dinov2Model

        verify_weights(folder)
        self.torch = torch
        self.device = torch.device(device)
        self.model = Dinov2Model.from_pretrained(str(folder), use_safetensors=True, local_files_only=True)
        self.model = self.model.requires_grad_(False).eval().to(self.device)
        cfg = json.loads((Path(folder) / "preprocessor_config.json").read_text(encoding="utf-8"))
        self.mean = torch.as_tensor(cfg["image_mean"], device=self.device)[None, :, None, None]
        self.std = torch.as_tensor(cfg["image_std"], device=self.device)[None, :, None, None]

    def encode(self, images, batch=24):
        if not images or batch < 1:
            raise ValueError("Provide images and positive DINO inference batch size.")
        torch = self.torch
        resized = [cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA) for image in images]
        views = [(i, j) for i in range(len(resized)) for j in range(8)]
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(views), batch):
                array = np.stack([d4(resized[i], j) for i, j in views[start:start+batch]])
                x = torch.from_numpy(array).permute(0, 3, 1, 2).to(self.device, dtype=torch.float32)
                x = (x / 255. - self.mean) / self.std
                with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                    cls = self.model(pixel_values=x).last_hidden_state[:, 0]
                cls = torch.nn.functional.normalize(cls.float(), dim=-1)
                chunks.append(cls.cpu().numpy())
        mean = np.concatenate(chunks).reshape(len(images), 8, -1).mean(axis=1)
        return normalize_embeddings(mean)


def normalize_embeddings(values):
    array = np.asarray(values, dtype=np.float32)
    norm = np.linalg.norm(array, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm < 1e-10):
        raise ValueError("Invalid embedding norm.")
    return array / norm


def nearest_neighbors(values, k=3, block=128):
    """Exact cosine top-k per image, without a saved dense similarity matrix."""
    matrix = normalize_embeddings(values)
    count = len(matrix)
    if count < 2 or k < 1:
        raise ValueError("Provide at least two vectors and a positive k.")
    k = min(k, count-1)
    for first in range(0, count, block):
        scores = matrix[first:first+block] @ matrix.T
        rows = np.arange(len(scores))
        scores[rows, first + rows] = -np.inf
        top = np.argpartition(-scores, k-1, axis=1)[:, :k]
        for row, candidates in zip(rows, top, strict=True):
            cutoff = scores[row, candidates].min()
            better = candidates[scores[row, candidates] > cutoff]
            tied = np.flatnonzero(scores[row] == cutoff)[:k-len(better)]
            candidates = np.concatenate((better, tied))
            values = scores[row, candidates]
            order = np.lexsort((candidates, -values))
            yield first + int(row), [(int(candidates[j]), float(values[j])) for j in order]


def feature(rgb):
    gray = gray_raster(rgb)
    coords, descriptor = describe_gray(gray)
    mirror = np.ascontiguousarray(np.fliplr(gray))
    mirrored_coords, mirrored_descriptor = describe_gray(mirror)
    return dict(gray=gray, hashes=perceptual_hashes(gray), coords=coords, descriptor=descriptor,
                mirrored=dict(gray=mirror, coords=mirrored_coords, descriptor=mirrored_descriptor),
                pixel_sha256=sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest())


def compare(first, second, *, direct_all=False):
    same = first["pixel_sha256"] == second["pixel_sha256"]
    evidence = direct_evidence(first, second, 64 if direct_all else NEAR_RELAXED["hash_bits"])
    geometries = [] if same else [affine_evidence(first, second, mirror) for mirror in (False, True)]
    best = max(geometries, key=affine_rank, default={})
    fields = ("matching_points", "inliers", "inlier_ratio", "reprojection_px", "support_fraction",
              "overlap_fraction", "registered_ssim", "registered_ncc", "affine", "mirror_right_before_registration")
    return dict(evidence, **{field: best.get(field) for field in fields}, exact_pixels=same,
                max_mutual_matches=max((item.get("matching_points", 0) for item in geometries), default=0),
                geometries=geometries)


def relationship(row, near=NEAR, spatial=SPATIAL):
    if row["exact_pixels"]:
        return "EXACT"
    if near_rule(row, near):
        return "NEAR"
    geometries = row.get("geometries", (row,))
    # A nearly full affine match requires both geometry and registered intensity agreement.
    full = dict(spatial, overlap_fraction=spatial["near_overlap_limit"], near_overlap_limit=1.001,
                support_fraction=max(.12, spatial["support_fraction"]),
                inliers=max(12, spatial["inliers"]), ssim=max(.94, spatial["ssim"]),
                ncc=max(.96, spatial["ncc"]))
    if any(spatial_rule(item, full) for item in geometries):
        return "NEAR"
    if any(spatial_rule(item, spatial) for item in geometries):
        return "OVERLAP"
    return "UNRESOLVED"


def d4(image, number):
    transformed = np.rot90(image, number % 4)
    return np.ascontiguousarray(np.fliplr(transformed) if number >= 4 else transformed)


def bit_hash(bits):
    return np.packbits(np.asarray(bits).reshape(64)).astype(np.uint8)


def perceptual_hashes(gray):
    hashes = []
    for number in range(8):
        variant = d4(gray, number)
        block = cv2.dct(cv2.resize(variant, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8]
        phash = bit_hash(block > np.median(block.ravel()[1:]))
        small = cv2.resize(variant, (9, 8), interpolation=cv2.INTER_AREA)
        dhash = bit_hash(small[:, 1:] > small[:, :-1])
        # Use three levels of Haar LL on a 64 by 64 grid, centered by the median.
        base = cv2.resize(variant, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        haar_ll = base.reshape(8, 8, 8, 8).mean(axis=(1, 3))
        whash = bit_hash(haar_ll > np.median(haar_ll))
        hashes.append([phash, dhash, whash])
    return np.asarray(hashes, dtype=np.uint8)


def gray_raster(rgb):
    size = (CFG["side"], CFG["side"])
    return cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), size, interpolation=cv2.INTER_AREA)


def describe_gray(gray):
    points, values = sift.detectAndCompute(gray, None)
    if values is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.uint8)
    order = sorted(range(len(points)), key=lambda index: (-points[index].response, points[index].pt, index))
    order = order[:CFG["sift_features"]]
    keypoints = np.asarray([points[index].pt for index in order], dtype=np.float32)
    descriptors = np.clip(values[order], 0, 255).astype(np.uint8)
    return keypoints, descriptors


def best_orientation(first, second):
    distances = BITS[np.bitwise_xor(first[0][None, :, :], second)].sum(axis=2)
    # Choose the orientation by summed Hamming distance and retain the per-hash distances.
    orientation = int(np.argmin(distances.sum(axis=1)))
    return orientation, [int(value) for value in distances[orientation]]


def photo_metrics(first, second, valid=None, normalize_lighting=False):
    full = valid is None
    if full:
        valid = np.ones(first.shape, dtype=bool)
        inner = valid
    else:
        inner = cv2.erode(valid.astype(np.uint8), np.ones((11, 11), dtype=np.uint8)).astype(bool)
    if np.count_nonzero(inner) < 100:
        return None, None
    x = first.astype(np.float32)
    y = second.astype(np.float32)
    xs, ys = x[inner], y[inner]
    xmean, ymean = float(xs.mean()), float(ys.mean())
    xstd, ystd = float(xs.std()), float(ys.std())
    if min(xstd, ystd) < 3.0:
        return None, None
    ncc = float(np.clip(np.mean((xs - xmean) * (ys - ymean)) / (xstd * ystd), -1.0, 1.0))
    if normalize_lighting:
        y = (y - ymean) * (xstd / ystd) + xmean
    blur = lambda image: cv2.GaussianBlur(image, (11, 11), 1.5)
    ux, uy = blur(x), blur(y)
    vx, vy = np.maximum(blur(x * x) - ux * ux, 0), np.maximum(blur(y * y) - uy * uy, 0)
    covariance = blur(x * y) - ux * uy
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    image_ssim = (2 * ux * uy + c1) * (2 * covariance + c2) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
    return float(np.clip(image_ssim[inner].mean(), -1, 1)), ncc


def direct_evidence(first, second, hash_gate):
    orientation, distances = best_orientation(first["hashes"], second["hashes"])
    evidence = {
        "d4_orientation": orientation, "phash_bits": distances[0],
        "dhash_bits": distances[1], "whash_bits": distances[2],
        "direct_ssim": None, "direct_ncc": None, "structured_tiles": 0, "aligned_structure_tiles": 0,
    }
    if sorted(distances)[1] <= hash_gate:
        left, right = first["gray"], d4(second["gray"], orientation)
        ssim, ncc = photo_metrics(left, right, normalize_lighting=True)
        evidence.update(direct_ssim=ssim, direct_ncc=ncc)
        if (ssim is not None and ncc is not None and ssim >= NEAR_RELAXED["ssim"] and ncc >= NEAR_RELAXED["ncc"]
                and sorted(distances)[1] <= NEAR_RELAXED["hash_bits"]):
            eligible, aligned = structure_tiles(left, right)
            evidence.update(structured_tiles=eligible, aligned_structure_tiles=aligned)
    return evidence


def structure_tiles(left, right):
    """Require matching local high-frequency content beyond a common illumination gradient."""
    side = STRUCTURE["tile_side"]
    sigma = STRUCTURE["residual_sigma"]
    residuals = [gray.astype(np.float32) for gray in (left, right)]
    residuals = [gray - cv2.GaussianBlur(gray, (0, 0), sigma) for gray in residuals]
    eligible = aligned = 0
    for y in range(0, left.shape[0], side):
        for x in range(0, left.shape[1], side):
            a, b = [image[y+4:y+side-4, x+4:x+side-4] for image in residuals]
            a, b = a-a.mean(), b-b.mean()
            rms_a, rms_b = (float(np.sqrt(np.mean(tile**2))) for tile in (a, b))
            if min(rms_a, rms_b) >= STRUCTURE["min_tile_rms"]:
                eligible += 1
                aligned += int(float(np.mean(a*b)) / (rms_a * rms_b) >= STRUCTURE["min_tile_ncc"])
    return eligible, aligned


def ratio_matches(left, right):
    floats_left = left.astype(np.float32)
    floats_right = right.astype(np.float32)
    return {
        first.queryIdx: first.trainIdx
        for matches in BF_L2.knnMatch(floats_left, floats_right, k=2)
        if len(matches) == 2
        for first, second in [matches]
        if first.distance < CFG["lowe_ratio"] * second.distance
    }


def affine_evidence(first, second, mirror=False):
    side = CFG["side"]
    if mirror:
        second = second["mirrored"]
    left, right = first["descriptor"], second["descriptor"]
    if min(len(left), len(right)) < CFG["min_matches"]:
        return {}
    forward, backward = ratio_matches(left, right), ratio_matches(right, left)
    mutual = [(a, b) for a, b in sorted(forward.items()) if backward.get(b) == a]
    if len(mutual) < CFG["min_matches"]:
        return {"matching_points": len(mutual)}
    query = np.asarray([first["coords"][a] for a, _ in mutual], dtype=np.float32)
    target = np.asarray([second["coords"][b] for _, b in mutual], dtype=np.float32)
    cv2.setRNGSeed(CFG["ransac_seed"])
    matrix, inliers = cv2.estimateAffine2D(
        query, target, method=cv2.RANSAC, ransacReprojThreshold=CFG["ransac_error_px"],
        maxIters=1000, confidence=0.995, refineIters=10,
    )
    if matrix is None or inliers is None or not np.isfinite(matrix).all():
        return {"matching_points": len(mutual)}
    selected = inliers.ravel().astype(bool)
    inlier_count = int(np.count_nonzero(selected))
    if inlier_count < 3:
        return {"matching_points": len(mutual), "inliers": inlier_count}
    singular = np.linalg.svd(matrix[:, :2], compute_uv=False)
    if singular[1] < 0.45 or singular[0] > 2.2 or singular[0] / singular[1] > 1.8:
        return {"matching_points": len(mutual), "inliers": inlier_count}
    transformed = query[selected] @ matrix[:, :2].T + matrix[:, 2]
    errors = np.linalg.norm(transformed - target[selected], axis=1)
    support = min(
        cv2.contourArea(cv2.convexHull(query[selected])),
        cv2.contourArea(cv2.convexHull(target[selected])),
    ) / (side * side)
    ones = np.ones((side, side), dtype=np.uint8)
    valid = cv2.warpAffine(ones, matrix, (side, side), flags=cv2.INTER_NEAREST).astype(bool)
    inverse = cv2.invertAffineTransform(matrix)
    reverse = cv2.warpAffine(ones, inverse, (side, side), flags=cv2.INTER_NEAREST).astype(bool)
    overlap = float(min(valid.mean(), reverse.mean()))
    aligned = cv2.warpAffine(first["gray"], matrix, (side, side), flags=cv2.INTER_LINEAR)
    ssim, ncc = photo_metrics(second["gray"], aligned, valid, normalize_lighting=True)
    return {
        "matching_points": len(mutual), "inliers": inlier_count, "inlier_ratio": inlier_count / len(mutual),
        "reprojection_px": float(np.median(errors)), "support_fraction": float(support),
        "overlap_fraction": overlap, "registered_ssim": ssim, "registered_ncc": ncc,
        "affine": matrix.ravel().tolist(), "mirror_right_before_registration": bool(mirror),
    }


def affine_rank(evidence):
    if evidence.get("registered_ssim") is None or evidence.get("registered_ncc") is None:
        return (-2.0, evidence.get("matching_points", 0))
    return (min(evidence["registered_ssim"], evidence["registered_ncc"]), evidence["inliers"])


def transformed_rgb(rgb, variant, generator):
    if variant == "rotation":
        return d4(rgb, int(generator.choice([1, 2, 3])))
    if variant == "flip":
        return d4(rgb, int(generator.integers(4, 8)))
    if variant == "resize":
        small = int(round(rgb.shape[0] * generator.uniform(0.55, 0.85)))
        down = cv2.resize(rgb, (small, small), interpolation=cv2.INTER_AREA)
        return cv2.resize(down, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    if variant == "jpeg":
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        succeeded, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(generator.integers(42, 82))])
        if not succeeded:
            raise RuntimeError("Could not encode the JPEG fixture.")
        return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if variant == "brightness_contrast":
        adjusted = rgb * generator.uniform(0.72, 1.25) + generator.uniform(-22, 22)
        return np.clip(adjusted, 0, 255).astype(np.uint8)
    if variant == "stain_proxy":
        # Perturb optical density per RGB channel as a proxy for staining variation.
        density = -np.log((rgb.astype(np.float32) + 1) / 256)
        color = generator.uniform(0.65, 1.35, size=(1, 1, 3))
        return np.clip(256 * np.exp(-density * color) - 1, 0, 255).astype(np.uint8)
    if variant == "small_rotation":
        side = rgb.shape[0]
        degrees = generator.choice((-1, 1)) * generator.uniform(6, 14)
        matrix = cv2.getRotationMatrix2D(((side-1)/2, (side-1)/2), degrees, 1)
        return cv2.warpAffine(rgb, matrix, (side, side), borderMode=cv2.BORDER_REFLECT_101)
    raise KeyError(variant)


def crop_pair(rgb, generator):
    side = rgb.shape[0]
    width = int(round(side * 0.72))
    shift = int(round(generator.uniform(0.14, 0.38) * width))
    x, y = 0, int(generator.integers(0, side - width + 1))
    first = rgb[y:y + width, x:x + width]
    second = rgb[y:y + width, x + shift:x + shift + width]
    assert first.shape == second.shape
    return first, second, (width - shift) / width


def meets(row, field, lower_bound):
    value = row.get(field)
    return value is not None and value >= lower_bound


def near_rule(row, rule):
    if rule is None:
        return False
    return low_frequency_near(row, rule) and row["aligned_structure_tiles"] >= STRUCTURE["min_tiles"]


def low_frequency_near(row, rule=NEAR):
    distances = [row[field] for field in ("phash_bits", "dhash_bits", "whash_bits")]
    return (
        sum(distance <= rule["hash_bits"] for distance in distances) >= 2
        and meets(row, "direct_ssim", rule["ssim"]) and meets(row, "direct_ncc", rule["ncc"])
    )


def spatial_rule(row, rule):
    if rule is None:
        return False
    return (
        meets(row, "inliers", rule["inliers"]) and meets(row, "inlier_ratio", rule["inlier_ratio"])
        and meets(row, "support_fraction", rule["support_fraction"])
        and meets(row, "overlap_fraction", rule["overlap_fraction"])
        and row["overlap_fraction"] < rule["near_overlap_limit"]
        and row.get("reprojection_px", math.inf) <= rule["reprojection_px"]
        and meets(row, "registered_ssim", rule["ssim"]) and meets(row, "registered_ncc", rule["ncc"])
    )


VARIANTS = ("rotation", "flip", "small_rotation", "resize", "jpeg",
            "brightness_contrast", "stain_proxy", "crop")


def procedural_image(generator):
    """An independently generated 256 px raster with colored structures."""
    texture = generator.integers(65, 230, size=(24, 24, 3), dtype=np.uint8)
    rgb = cv2.resize(texture, (256, 256), interpolation=cv2.INTER_CUBIC)
    for _ in range(65):
        x, y = map(int, generator.integers(0, 256, size=2))
        width, height = map(int, generator.integers(2, 19, size=2))
        color = tuple(map(int, generator.integers(30, 240, size=3)))
        cv2.ellipse(rgb, (x, y), (width, height), float(generator.uniform(0, 180)),
                    0, 360, color, -1, cv2.LINE_AA)
    return rgb


def benchmark_evidence(encoder, images, hard_pairs, gallery, generator, batch=24):
    """Evaluate supplied anchors and within-partition proxy-negative index pairs."""
    gallery = normalize_embeddings(gallery)
    features = {i: feature(images[i]) for i in {i for pair in hard_pairs for i in pair}}
    records = []
    for anchor, partner in hard_pairs:
        rgb = images[anchor]
        work = [transformed_rgb(rgb, kind, generator) for kind in VARIANTS[:-1]]
        crop_left, crop_right, overlap = crop_pair(rgb, generator)
        synthetic_left, synthetic_right = (procedural_image(generator) for _ in range(2))
        queries = [*work, crop_left, crop_right, synthetic_left, synthetic_right]
        values = encoder.encode(queries, batch)
        for i, kind in enumerate(VARIANTS):
            crop = kind == "crop"
            query = values[i + int(crop)]
            retrieval = query @ gallery.T
            rank = int(np.count_nonzero(retrieval > retrieval[anchor])) + 1
            left = feature(crop_left) if crop else features[anchor]
            right = feature(crop_right if crop else work[i])
            cosine = float(values[i] @ query) if crop else float(gallery[anchor] @ query)
            records.append(dict(kind=kind, positive=True, cosine=cosine, retrieval_rank=rank,
                                known_crop_overlap=overlap if crop else None,
                                **compare(left, right)))
        records.append(dict(kind="procedural_negative", positive=False, cosine=float(values[-2] @ values[-1]),
                            **compare(feature(synthetic_left), feature(synthetic_right))))
        records.append(dict(kind="same_tissue_proxy_negative", positive=False,
                            cosine=float(gallery[anchor] @ gallery[partner]),
                            **compare(features[anchor], features[partner])))
    return records


def classification_metrics(rows, rule):
    tp = fp = tn = fn = 0
    for row in rows:
        prediction = rule(row)
        if row["positive"]:
            tp += int(prediction)
            fn += int(not prediction)
        else:
            fp += int(prediction)
            tn += int(not prediction)
    ratio = lambda a, b: a / b if b else None
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn),
                fpr=ratio(fp, fp + tn), fnr=ratio(fn, fn + tp))


def failure_pattern(row):
    if low_frequency_near(row) and row["aligned_structure_tiles"] < STRUCTURE["min_tiles"]:
        return "weak_local_structure"
    if row["max_mutual_matches"] < SPATIAL["inliers"]:
        return "too_few_mutual_sift_matches"
    if not any(meets(item, "inliers", SPATIAL["inliers"]) and
               meets(item, "support_fraction", SPATIAL["support_fraction"]) for item in row["geometries"]):
        return "weak_affine_consensus"
    return "registered_photo_or_overlap_gate"


def benchmark_summary(fit, check):
    cutoffs = [round(value / 100, 2) for value in range(55, 100, 2)]
    fit_scores = {t: classification_metrics(fit, lambda row: row["cosine"] >= t) for t in cutoffs}
    eligible = [t for t in cutoffs if fit_scores[t]["fpr"] <= .05]
    cutoff = max(eligible or cutoffs, key=lambda t: (fit_scores[t]["f1"], t))
    verified = lambda row: relationship(row) != "UNRESOLVED"
    geom = lambda row: any(
        spatial_rule(item, dict(SPATIAL, near_overlap_limit=1.001))
        for item in row["geometries"]
    )
    rules = {
        "sha256": lambda row: row["exact_pixels"],
        "two_perceptual_hashes": lambda row: sum(row[k] <= 4 for k in
                                             ("phash_bits", "dhash_bits", "whash_bits")) >= 2,
        "affine_registered": geom,
        "dinov2_only": lambda row: row["cosine"] >= cutoff,
        "multi_evidence_without_structure_guard": lambda row: verified(row) or low_frequency_near(row),
        "multi_evidence": verified,
    }
    return {
        "fit_count": len(fit), "check_count": len(check),
        "dinov2_cutoff": cutoff, "dinov2_fit_fpr_constraint_met": bool(eligible),
        "dinov2_fit": fit_scores[cutoff],
        "dinov2_sensitivity_check": {
            str(t): classification_metrics(check, lambda row: row["cosine"] >= t)
            for t in cutoffs
        },
        "verifier_sensitivity_check": {
            label: classification_metrics(check, lambda row: relationship(row, near, spatial) != "UNRESOLVED")
            for label, near, spatial in [("strict", NEAR_STRICT, SPATIAL_STRICT), ("nominal", NEAR, SPATIAL),
                                         ("relaxed", NEAR_RELAXED, SPATIAL_RELAXED)]
        },
        "ablation_check": {name: classification_metrics(check, rule) for name, rule in rules.items()},
        "positive_failure_patterns": {
            pattern: sum(row["positive"] and not verified(row) and failure_pattern(row) == pattern for row in check)
            for pattern in ("weak_local_structure", "too_few_mutual_sift_matches",
                            "weak_affine_consensus", "registered_photo_or_overlap_gate")
        },
        "strata_check": {
            kind: dict(
                classification_metrics(subset, verified),
                top1=sum(row.get("retrieval_rank", 99999) == 1 for row in subset),
                top3=sum(row.get("retrieval_rank", 99999) <= 3 for row in subset),
                top3_and_verified=sum(row.get("retrieval_rank", 99999) <= 3 and verified(row) for row in subset),
            )
            for kind in (*VARIANTS, "procedural_negative", "same_tissue_proxy_negative")
            if (subset := [row for row in check if row["kind"] == kind])
        },
    }


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not decode {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def collection_audit(encoder, paths, k, batch):
    vectors, features = [], []
    for start in range(0, len(paths), 32):
        rgb = [read_rgb(path) for path in paths[start:start+32]]
        vectors.append(encoder.encode(rgb, batch))
        features.extend(feature(im) for im in rgb)
    embeddings = np.concatenate(vectors)
    pairs = set()
    for i, neighbors in nearest_neighbors(embeddings, k):
        pairs.update(tuple(sorted((i, j))) for j, _ in neighbors)
    by_hash = defaultdict(list)
    for i, item in enumerate(features):
        by_hash[item["pixel_sha256"]].append(i)
    pairs.update(pair for group in by_hash.values() for pair in combinations(group, 2))
    for i, j in sorted(pairs):
        row = compare(features[i], features[j])
        decision = relationship(row)
        if decision == "EXACT" and not np.array_equal(read_rgb(paths[i]), read_rgb(paths[j])):
            raise ValueError("Exact-duplicate claim failed pixel equality.")
        yield dict(left=paths[i].name, right=paths[j].name, cosine=float(embeddings[i] @ embeddings[j]),
                   decision=decision, **row)


def collection_benchmark(encoder, folder, table, batch):
    with table.open(newline="", encoding="utf8") as source:
        rows = list(csv.DictReader(source))
    if not rows or set(rows[0]) != {"image", "group", "tissue", "partition"}:
        raise ValueError("Expected CSV columns image, group, tissue, partition.")
    names = [row["image"] for row in rows]
    if len(names) != len(set(names)) or any(Path(name).name != name or not name for name in names):
        raise ValueError("Image names must be distinct filenames within the supplied directory.")
    if any(not row["group"] or not row["tissue"] or row["partition"] not in {"fit", "check"} for row in rows):
        raise ValueError("Provide a group, tissue, and fit/check role for each image.")
    partitions = [[row for row in rows if row["partition"] == label] for label in ("fit", "check")]
    if {row["group"] for row in partitions[0]} & {row["group"] for row in partitions[1]}:
        raise ValueError("Fit and check groups must be disjoint.")
    evidence = []
    for partition in partitions:
        if not partition:
            raise ValueError("Both benchmark partitions require images.")
        images = [read_rgb(folder / row["image"]) for row in partition]
        if any(image.shape[0] != image.shape[1] or image.shape[0] < 64 for image in images):
            raise ValueError("Use square benchmark anchors of at least 64 px.")
        vectors = np.concatenate([encoder.encode(images[i:i+32], batch) for i in range(0, len(images), 32)])
        pairs = []
        seen = set()
        for i, row in enumerate(partition):
            scores = vectors @ vectors[i]
            for j in np.argsort(-scores, kind="stable"):
                other = partition[j]
                pair = tuple(sorted((i, int(j))))
                if row["tissue"] == other["tissue"] and row["group"] != other["group"] and pair not in seen:
                    seen.add(pair)
                    pairs.append((i, int(j)))
                    break
        if not pairs:
            raise ValueError("Each partition needs same-tissue images from distinct groups for proxy negatives.")
        evidence.append(benchmark_evidence(encoder, images, pairs, vectors, np.random.default_rng(1049+len(evidence)),
                                           batch))
    return benchmark_summary(*evidence)


def self_check():
    rng = np.random.default_rng(42)
    rgb = procedural_image(rng)
    shared = feature(rgb)
    assert relationship(compare(shared, feature(rgb.copy()))) == "EXACT"
    assert relationship(compare(shared, feature(d4(rgb, 5)))) == "NEAR"
    assert relationship(compare(shared, feature(procedural_image(rng)))) == "UNRESOLVED"
    a, b, _ = crop_pair(rgb, rng)
    assert relationship(compare(feature(a), feature(b))) == "OVERLAP"
    gradient = np.broadcast_to((25 + np.arange(256) // 2).astype(np.uint8)[None, :, None], rgb.shape).copy()
    smooth = compare(feature(gradient), feature(gradient + 10))
    assert low_frequency_near(smooth) and relationship(smooth) == "UNRESOLVED"
    nearest = dict(nearest_neighbors(np.array([[1, 0], [1, 0], [0, 1]], np.float32), k=1))
    assert nearest == {0: [(1, 1.)], 1: [(0, 1.)], 2: [(0, 0.)]}
    print("Leakage verifier smoke checks passed.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--images", type=Path, help="Directory of authorized RGB image files.")
    cli.add_argument("--weights", type=Path, help="Local copy of the pinned DINOv2 release files.")
    cli.add_argument("--output", type=Path, help="New JSONL evidence file or JSON benchmark aggregate.")
    cli.add_argument("--benchmark-csv", type=Path, help="Optional disjoint fit/check control specification.")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--batch", default=16, type=int)
    cli.add_argument("--neighbors", default=3, type=int)
    cli.add_argument("--self-check", action="store_true", help="Run a CPU fixture without images or weights.")
    args = cli.parse_args()
    cv2.setNumThreads(2)
    if args.self_check:
        self_check()
        return
    if not (args.images and args.images.is_dir() and args.weights and args.output):
        cli.error("--images, --weights and --output are required for audit or benchmark.")
    if args.output.exists():
        cli.error("Choose a new output path to preserve existing evidence.")
    encoder = DinoEncoder(args.weights, args.device)
    if args.benchmark_csv:
        result = collection_benchmark(encoder, args.images, args.benchmark_csv, args.batch)
        with args.output.open("x", encoding="utf8") as output:
            json.dump(result, output, indent=2, allow_nan=False)
            output.write("\n")
    else:
        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        paths = sorted(path for path in args.images.iterdir() if path.is_file() and path.suffix.lower() in extensions)
        if len(paths) < 2 or args.neighbors < 1:
            cli.error("Provide at least two images and a positive neighbor count.")
        with args.output.open("x", encoding="utf8") as output:
            for row in collection_audit(encoder, paths, args.neighbors, args.batch):
                output.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
