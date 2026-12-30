import argparse

from rtdetrv2_pytorch.engine import loader, validate
from rtdetrv2_pytorch.model import config, load_detector


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate LDCA-DETR")
    parser.add_argument("--data", default="DsLMF-Large-Coal")
    parser.add_argument("--weights", default="runs/ldca/best.pth")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    model, post = load_detector(args.weights, args.device)
    cfg = config()
    batches = loader(cfg, args.data, args.split, args.workers)
    validate(model, post, cfg, batches, args.device)
