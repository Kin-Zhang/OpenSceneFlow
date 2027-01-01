"""
# Created: 2027-01-01 14:30
# Copyright (C) 2023-now, RPL, KTH Royal Institute of Technology
# Author: Qingwen Zhang  (https://kin-zhang.github.io/), AI Assistant (Claude Code)
#
# This file is part of OpenSceneFlow (https://github.com/KTH-RPL/OpenSceneFlow).
# If you find this repo helpful, please cite the respective publication as
# listed on the above website.
#
# Description: Run a trained model on a longer range without training it again, e.g. trained at +-38.4 m, evaluated up to 70 m.
# The networks are convolutional, no weight depends on the size of the grid: only the range and the grid in the config of
# the checkpoint change. The voxel size stays the one of the training, so the new range has to be a multiple of it.
#
#   python tools/ckpt_long_range.py model.ckpt model-longadp.ckpt                                  # +-76.8 m
#   python tools/ckpt_long_range.py model.ckpt model-longadp.ckpt --range -76.8 -76.8 -3 76.8 76.8 3
"""

import argparse
import torch
from omegaconf import DictConfig, open_dict

def main(src, dst, pc_range):
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    cfg = DictConfig(ckpt["hyper_parameters"]).cfg
    voxel_size = list(cfg.model.target.voxel_size)
    grid = [(pc_range[i + 3] - pc_range[i]) / voxel_size[i] for i in range(3)]
    if any(abs(g - round(g)) > 1e-4 for g in grid):
        raise ValueError(f"The range {pc_range} is not a multiple of the voxel size {voxel_size} of this checkpoint.")
    with open_dict(cfg):
        cfg.point_cloud_range = pc_range
        cfg.model.target.point_cloud_range = pc_range
        cfg.model.target.grid_feature_size = [round(g) for g in grid]
    ckpt["hyper_parameters"]["cfg"] = cfg
    ckpt["optimizer_states"], ckpt["lr_schedulers"] = [], [] # the new file is for eval.py and save.py, not to continue the training
    torch.save(ckpt, dst)
    print(f"Saved {dst}: range {pc_range}, grid {[round(g) for g in grid]}, voxel size {voxel_size}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("src", help="trained checkpoint")
    parser.add_argument("dst", help="where to save the long-range one")
    parser.add_argument("--range", type=float, nargs=6, default=[-76.8, -76.8, -3, 76.8, 76.8, 4.5], help="x y z min, x y z max [m]")
    args = parser.parse_args()
    main(args.src, args.dst, args.range)
