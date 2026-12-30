import argparse

from rtdetrv2_pytorch.engine import train


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LDCA-DETR")
    parser.add_argument("--data", default="DsLMF-Large-Coal")
    parser.add_argument("--coco", default="weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth")
    parser.add_argument("--teacher-dir", default="dinov3")
    parser.add_argument(
        "--teacher-weights", default="weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
    )
    parser.add_argument("--output", default="runs/ldca")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--train-config", help="Path to an alternative training JSON")
    train(**vars(parser.parse_args()))
