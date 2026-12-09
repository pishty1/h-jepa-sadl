"""Predict the encoded scene five recorded moves into official FourRoom task 4."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import v2

EXAMPLE = Path(__file__).resolve().parent
CHECKPOINT = "fourroom_hjepa_l2_object.ckpt"
EXPECTED = {
    CHECKPOINT: "7d3ea8e91dbbd60f5d26ff9ba4c322a56429c56416073a3faa18b5f75cac8ff5",
    "normalizer.pt": "97070b7d5e349d22442b386f9586974f5e9f3d82e94a683f57c29f19cf32c405",
}


def load_artifact(directory, filename):
    path = directory / filename
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != EXPECTED[filename]:
            raise ValueError(f"{filename} differs from the released artifact")
        file.seek(0)
        return torch.load(file, map_location="cpu", weights_only=False)


def scene(filename):
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    with Image.open(EXAMPLE / filename) as image:
        return transform(image.convert("RGB"))[None, None]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="H-JEPA source checkout")
    parser.add_argument("--weights", type=Path, required=True, help="Checkpoint and normalizer directory")
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve() / "h_jepa"))
    torch.set_num_threads(2)
    level = load_artifact(args.weights, CHECKPOINT).eval().get_level(1)
    stats = load_artifact(args.weights, "normalizer.pt")["stats"]["action"]
    moves = torch.tensor(json.loads((EXAMPLE / "actions.json").read_text()))
    normalized = (moves - torch.as_tensor(stats["mean"])) / torch.as_tensor(stats["std"])
    start = level.encode({"pixels": scene("start.png"), "action": normalized.reshape(1, 1, 10)})
    prediction = level.predict(start["embed_0"], start["action_0"])
    actual = level.encode({"pixels": scene("after-five.png")})["embed_0"]
    error = (prediction - actual).square().mean().item()
    print(f"Predicted {prediction.shape[-1]} scene features after five moves.")
    print(f"Mean squared difference from the encoded observed scene: {error:.6f}")


if __name__ == "__main__":
    main()
