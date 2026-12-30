import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.transforms.functional import to_tensor

from rtdetrv2_pytorch.model import load_detector


@torch.inference_mode()
def detect(args):
    model, post = load_detector(args.weights, args.device)
    source = Path(args.source)
    paths = sorted(source.iterdir()) if source.is_dir() else [source]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for path in paths:
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        image = Image.open(path).convert("RGB")
        size = torch.tensor([image.size], device=args.device)
        x = to_tensor(image.resize((640, 640), Image.Resampling.BILINEAR))
        result = post(model(x.unsqueeze(0).to(args.device)), size)[0]
        draw = ImageDraw.Draw(image)
        keep = result["scores"] >= args.conf
        for box, score in zip(result["boxes"][keep].tolist(), result["scores"][keep].tolist()):
            draw.rectangle(box, outline="orange", width=2)
            draw.text(tuple(box[:2]), f"large_coal {score:.2f}", fill="orange")
        dest = output / path.name
        if dest.resolve() == path.resolve():
            raise ValueError("Choose a separate output directory")
        image.save(dest)
        print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect large coal blocks")
    parser.add_argument("--source", required=True)
    parser.add_argument("--weights", default="runs/ldca/best.pth")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--output", default="runs/detect")
    detect(parser.parse_args())
