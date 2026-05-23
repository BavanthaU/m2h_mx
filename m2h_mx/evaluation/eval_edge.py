# This code is referenced from MTI-Net
# Licensed under the CC BY-NC 4.0 license (https://creativecommons.org/licenses/by-nc/4.0/)

from __future__ import annotations

import torch

from m2h_mx.losses.loss_functions import BalancedBinaryCrossEntropyLoss


class EdgeMeter:
    def __init__(self, pos_weight: float, ignore_index: int):
        self.loss = 0.0
        self.n = 0
        self.loss_function = BalancedBinaryCrossEntropyLoss(pos_weight=pos_weight, ignore_index=ignore_index)
        self.ignore_index = ignore_index
        self._preds: list[torch.Tensor] = []
        self._targets: list[torch.Tensor] = []

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        gt = gt.squeeze()
        valid_mask = gt != self.ignore_index
        pred = pred.squeeze()
        pred = pred[valid_mask]
        gt = gt[valid_mask]

        if valid_mask.numel() == 0:
            return

        # Match MTMamba: operate on probabilities, but compute BCE on logits for stability
        # Accept either logits or already-sigmoided probabilities in [0, 1]
        if pred.min() < 0 or pred.max() > 1:
            prob = torch.sigmoid(pred)
        else:
            prob = pred.clamp(0.0, 1.0)
        logits = torch.logit(prob.clamp(1e-6, 1 - 1e-6))

        loss = self.loss_function(logits, gt).item()
        numel = gt.numel()
        self.n += numel
        self.loss += numel * loss

        probs = prob.detach().cpu().flatten()
        labels = gt.detach().cpu().float().flatten()
        self._preds.append(probs)
        self._targets.append(labels)

    def reset(self):
        self.loss = 0.0
        self.n = 0
        self._preds.clear()
        self._targets.clear()

    def get_score(self, verbose: bool = False):
        eval_dict = {"loss": self.loss / max(self.n, 1)}
        if self._preds:
            preds = torch.cat(self._preds)
            targets = torch.cat(self._targets)
            best_f = 0.0
            best_thr = 0.5
            thresholds = torch.linspace(0.05, 0.95, 19)
            for thr in thresholds:
                pred_bin = (preds >= thr).float()
                tp = (pred_bin * targets).sum().item()
                fp = (pred_bin * (1 - targets)).sum().item()
                fn = ((1 - pred_bin) * targets).sum().item()
                precision = tp / (tp + fp + 1e-8)
                recall = tp / (tp + fn + 1e-8)
                f1 = 2 * precision * recall / (precision + recall + 1e-8)
                if f1 > best_f:
                    best_f = f1
                    best_thr = float(thr)
            eval_dict["ods_f"] = best_f
            eval_dict["ods_threshold"] = best_thr
        if verbose:
            print("\nEdge Detection Evaluation")
            print("Edge Detection Loss %.4f" % (eval_dict["loss"]))
            if "ods_f" in eval_dict:
                print("ODS F-score %.4f @ threshold %.2f" % (eval_dict["ods_f"], eval_dict["ods_threshold"]))
        return eval_dict


__all__ = ["EdgeMeter"]
