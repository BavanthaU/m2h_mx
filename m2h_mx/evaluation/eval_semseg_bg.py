# This code is referenced from
# https://github.com/facebookresearch/astmt/
#
# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# License: Attribution-NonCommercial 4.0 International

from __future__ import annotations

import numpy as np
import torch

from .eval_semseg import CITYSCAPES_CATEGORY_NAMES, VOC_CATEGORY_NAMES, NYU_CATEGORY_NAMES


class SemsegMeterWithBackground:
    """SemSeg meter that treats the first class as background (41-class NYUD variant)."""

    def __init__(self, database: str, ignore_idx: int = 255):
        database = database.upper()
        if database == "PASCALCONTEXT":
            n_classes = 21  # background + 20
            cat_names = ["background"] + VOC_CATEGORY_NAMES[1:]
        elif database in {"NYUD", "NYUDV2", "ITC", "ITC_MT"}:
            n_classes = 41  # explicit background + 40 classes
            cat_names = ["background"] + NYU_CATEGORY_NAMES
        elif database == "CITYSCAPES":
            n_classes = 20
            cat_names = ["background"] + CITYSCAPES_CATEGORY_NAMES
        else:
            raise NotImplementedError(f"Unknown database '{database}'")

        self.n_classes = n_classes
        self.cat_names = cat_names
        self.tp = [0] * self.n_classes
        self.fp = [0] * self.n_classes
        self.fn = [0] * self.n_classes
        self.ignore_idx = ignore_idx

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        pred = pred.squeeze().to(torch.int64)
        gt = gt.squeeze().to(torch.int64)
        valid = gt != self.ignore_idx

        for i_part in range(self.n_classes):
            tmp_gt = gt == i_part
            tmp_pred = pred == i_part
            self.tp[i_part] += torch.sum(tmp_gt & tmp_pred & valid).item()
            self.fp[i_part] += torch.sum(~tmp_gt & tmp_pred & valid).item()
            self.fn[i_part] += torch.sum(tmp_gt & ~tmp_pred & valid).item()

    def reset(self):
        self.tp = [0] * self.n_classes
        self.fp = [0] * self.n_classes
        self.fn = [0] * self.n_classes

    def get_score(self, verbose: bool = False):
        jac = [0.0] * self.n_classes
        for i_part in range(self.n_classes):
            denom = float(self.tp[i_part] + self.fp[i_part] + self.fn[i_part])
            jac[i_part] = float(self.tp[i_part]) / max(denom, 1e-8)

        eval_result = {"mIoU": np.mean(jac)}

        if verbose:
            print("\nSemantic Segmentation (bg) mIoU: {0:.4f}\n".format(100 * eval_result["mIoU"]))
            for name, score in zip(self.cat_names, jac):
                print(f"{name:>20s}: {100 * score:.4f}")

        return eval_result


__all__ = ["SemsegMeterWithBackground"]
