"""Scores a trained Marquee Board checkpoint on another message, without training.

    python -m train.marquee_board.eval_message runs/marquee_board_frame_b/best.pt "BLOCK NIGHT. "
"""

import sys

import torch

from .train import MarqueeNet, Target, random_seeds, validate


def main() -> None:
    ckpt = torch.load(sys.argv[1], map_location="cuda", weights_only=False)
    cfg = ckpt["config"]
    net = MarqueeNet(cfg["channels"], cfg["hidden"]).to("cuda").eval()
    net.load_state_dict(ckpt["model"])
    seeds = random_seeds(cfg["val_games"], torch.Generator(device="cuda").manual_seed(12345), "cuda")
    for message in sys.argv[2:]:
        tgt = Target(cfg["spacing"], "cuda", message)
        with torch.no_grad():
            print(repr(message), validate(net, {**cfg, "message": message}, tgt, seeds), flush=True)


if __name__ == "__main__":
    main()
