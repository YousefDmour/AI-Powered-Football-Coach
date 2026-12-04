"""Compare a small denoising autoencoder with unprocessed and sharpened frames."""
import argparse

from . import run_continuous_001 as bench
from . import run_targeted_004 as previous

pilot = bench.pilot
cv2, np, torch = bench.cv2, bench.np, bench.torch
nn = torch.nn
ROOT = pilot.WORK / "autoencoder_001"
MODES = ("original", "sharpened", "autoencoder")
PATCH = 128
EPOCHS = 8
SEED = 42


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(8, 12, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(12, 8, 3, padding=1), nn.ReLU(),
            nn.Conv2d(8, 3, 3, padding=1),
        )

    def forward(self, image):
        correction = self.decoder(self.encoder(image))
        correction = nn.functional.interpolate(
            correction, size=image.shape[-2:], mode="bilinear", align_corners=False,
        )
        return (image + correction).clamp(0, 1)


def get_crop(image, point):
    x, y = point
    h, w = image.shape[:2]
    left = min(max(round(x) - PATCH // 2, 0), w - PATCH)
    top = min(max(round(y) - PATCH // 2, 0), h - PATCH)
    return image[top:top + PATCH, left:left + PATCH].copy()


def training_patches():
    run = previous.prior.PRIOR
    records = pilot.read_json(run / "split.json")["development"]
    rng = np.random.default_rng(SEED)
    patches = []
    hashes = set()
    for row in records:
        if row["split"] != "train":
            continue
        source = run / "development" / "images" / "train" / row["image"]
        label = run / "development" / "labels" / "train" / (source.stem + ".txt")
        if pilot.digest(source) != row["image_sha256"] or pilot.digest(label) != row["label_sha256"]:
            raise ValueError(f"Training data changed: {source.name}")
        image = cv2.imread(str(source))
        if image is None or min(image.shape[:2]) < PATCH:
            raise ValueError(f"Invalid training image: {source}")
        h, w = image.shape[:2]
        patches.append(get_crop(image, (rng.uniform(0, w), rng.uniform(0, h))))
        for box in label.read_text().splitlines():
            _, x, y, _, _ = map(float, box.split())
            offset_x, offset_y = rng.integers(-24, 25, 2)
            patches.append(get_crop(image, (x*w+offset_x, y*h+offset_y)))
        hashes.add(row["image_sha256"])
    return patches, hashes


def degrade(image, rng):
    draw = rng.random()
    if draw < .15:
        return image
    if draw < .50:
        image = cv2.GaussianBlur(image, (0, 0), float(rng.uniform(.55, 1.35)))
    elif draw < .75:
        _, compressed = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 66))])
        image = cv2.imdecode(compressed, cv2.IMREAD_COLOR)
    noise = rng.normal(0, rng.uniform(.8, 4), image.shape)
    return (image.astype(np.float32) + noise).clip(0, 255).astype(np.uint8)


def pixels(images):
    return torch.from_numpy(np.asarray(images)).cuda().permute(0, 3, 1, 2).float().div_(255)


def train(patches):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = Denoiser().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    losses = []
    for epoch in range(EPOCHS):
        order = rng.permutation(len(patches))
        total = 0.
        for indices in np.array_split(order, (len(order) + 23) // 24):
            clean = [patches[index] for index in indices]
            target = pixels(clean)
            noisy = pixels([degrade(image, rng) for image in clean])
            prediction = model(noisy)
            intensity = nn.functional.l1_loss(prediction, target)
            edges = nn.functional.l1_loss(prediction.diff(dim=-1), target.diff(dim=-1))
            edges += nn.functional.l1_loss(prediction.diff(dim=-2), target.diff(dim=-2))
            loss = intensity + .25 * edges
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach().item() * len(clean)
        losses.append(total / len(patches))
        print(f"Epoch {epoch+1}/{EPOCHS}: {losses[-1]:.5f}", flush=True)
    return model.eval(), losses


def sharpen(image):
    blurred = cv2.GaussianBlur(image, (0, 0), .9)
    return cv2.addWeighted(image, 1.35, blurred, -.35, 0)


@torch.inference_mode()
def restore(model, image):
    restored = model(pixels([image]))[0].permute(1, 2, 0)
    return restored.mul(255).round().byte().contiguous().cpu().numpy()


def run():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    pilot.choose_device()
    patches, training_hashes = training_patches()
    baseline, weights, cls, size = previous.checkpoint_configs()[0]
    tests = [
        ("reviewed_match", previous.RUN / "holdout_input",
         previous.RUN / "holdout_comparison" / "report.json", baseline),
        ("absence_control", pilot.WORK / "cone_holdout_001",
         pilot.WORK / "cone_holdout_001" / "comparison" / "report.json", "hard_negative_candidate"),
    ]
    for name, root, history, _ in tests:
        prior = pilot.read_json(history)["protocol"]
        for file, key in (("source_manifest.json", "source_sha256"), ("negative_review.json", "review_sha256")):
            if pilot.digest(root / file) != prior[key]:
                raise ValueError(f"Evaluation input changed: {name}/{file}")
        manifest = pilot.read_json(root / "source_manifest.json")
        if any(frame["sha256"] in training_hashes for clip in manifest["clips"] for frame in clip["frames"]):
            raise ValueError(f"Training and evaluation overlap in {name}")
    ROOT.mkdir()
    protocol = {
        "seed": SEED, "epochs": EPOCHS, "training_images": len(training_hashes),
        "training_patches": len(patches), "patch_side_px": PATCH,
        "dataset_split_sha256": pilot.digest(previous.prior.PRIOR / "split.json"),
        "detector_sha256": pilot.digest(weights),
        "transform_scope": "Only ball detector inputs change. Appearance gates and shared person detector use original pixels.",
        "training": "Native patches. Synthetic Gaussian blur, JPEG artifacts and noise, plus 15% identity pairs. Residual L1 and edge loss.",
        "timing_scope": "Person and ball inference, image preprocessing, candidate filters and tracker. Excludes frame I/O and match analysis.",
    }
    pilot.write_json(ROOT / "protocol.json", protocol)
    model, losses = train(patches)
    torch.save(model.state_dict(), ROOT / "denoiser.pt")

    def denoise(image):
        return restore(model, image)

    transforms = {"sharpened": sharpen, "autoencoder": denoise}
    configs = [(mode, weights, cls, size) for mode in MODES]
    summary = {"protocol": protocol, "training_loss": losses, "comparisons": {}}
    for name, root, history, expected_mode in tests:
        output = ROOT / name
        bench.run(root, output, configs, input_transforms=transforms)
        report = pilot.read_json(output / "report.json")
        prior = pilot.read_json(history)
        for seq, clip in report["clips"].items():
            expected = prior["clips"][seq]["details"][expected_mode]
            actual = clip["details"]["original"]
            keys = ("source_frame", "state", "x", "y", "visibility")
            if any([r[k] for r in actual] != [r[k] for r in expected] for k in keys):
                raise ValueError(f"Baseline changed on {seq}")
        for mode, stats in report["models"].items():
            timings = np.array([r["people_ms"] + r["ball_ms"] for clip in report["clips"].values()
                                for r in clip["details"][mode]])
            stats["p95_vision_ms"] = round(float(np.percentile(timings, 95)), 2)
            stats["frames_within_40_ms"] = int((timings <= 40).sum())
        summary["comparisons"][name] = report["models"]
        pilot.write_json(ROOT / "summary.json", summary)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
