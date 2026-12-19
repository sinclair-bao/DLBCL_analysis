"""DLBCL 病灶微调的 nnU-Net trainer。

nnU-Net 只在 nnunetv2.training.nnUNetTrainer 里按类名查找 trainer。
variants/autoPET3_Trainer_DLBCL.py 再导出这里的类。
"""

from __future__ import annotations

from time import time

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join
from torch import autocast, nn
from torch.nn import functional as F

from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import get_tp_fp_fn_tn
from nnunetv2.training.nnUNetTrainer.autoPET3_Trainer import autoPET3_Trainer
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.collate_outputs import collate_outputs
from nnunetv2.utilities.ddp_allgather import AllGatherGrad
from nnunetv2.utilities.helpers import dummy_context, softmax_helper_dim1

try:
    from torch import distributed as dist
except ImportError:  # pragma: no cover
    dist = None


class autoPET3_Trainer_DLBCL_200ep_LR5e4(autoPET3_Trainer):
    """已经跑完的第一轮配置。保留类名，方便读取当时的 checkpoint。"""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 unpack_dataset: bool = True, device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.initial_lr = 5e-4
        self.num_epochs = 200
        self.save_every = 5


class MemoryEfficientTverskyLoss(nn.Module):
    """前景 Tversky。beta 大于 alpha 时，漏检比多检代价更高。"""

    def __init__(self, apply_nonlin, batch_dice: bool, do_bg: bool, smooth: float, ddp: bool,
                 alpha: float, beta: float):
        super().__init__()
        self.apply_nonlin = apply_nonlin
        self.batch_dice = batch_dice
        self.do_bg = do_bg
        self.smooth = smooth
        self.ddp = ddp
        self.alpha = alpha
        self.beta = beta

    def forward(self, x, y, loss_mask=None):
        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)

        axes = tuple(range(2, x.ndim))
        with torch.no_grad():
            if x.ndim != y.ndim:
                y = y.view((y.shape[0], 1, *y.shape[1:]))
            if x.shape == y.shape:
                y_onehot = y
            else:
                y_onehot = torch.zeros(x.shape, device=x.device, dtype=torch.bool)
                y_onehot.scatter_(1, y.long(), 1)
            if not self.do_bg:
                y_onehot = y_onehot[:, 1:]
            sum_gt = y_onehot.sum(axes) if loss_mask is None else (y_onehot * loss_mask).sum(axes)

        if not self.do_bg:
            x = x[:, 1:]
        if loss_mask is None:
            intersect = (x * y_onehot).sum(axes)
            sum_pred = x.sum(axes)
        else:
            intersect = (x * y_onehot * loss_mask).sum(axes)
            sum_pred = (x * loss_mask).sum(axes)

        if self.batch_dice:
            if self.ddp:
                intersect = AllGatherGrad.apply(intersect).sum(0)
                sum_pred = AllGatherGrad.apply(sum_pred).sum(0)
                sum_gt = AllGatherGrad.apply(sum_gt).sum(0)
            intersect = intersect.sum(0)
            sum_pred = sum_pred.sum(0)
            sum_gt = sum_gt.sum(0)

        false_positive = sum_pred - intersect
        false_negative = sum_gt - intersect
        score = (intersect + self.smooth) / torch.clip(
            intersect + self.alpha * false_positive + self.beta * false_negative + self.smooth,
            min=1e-8,
        )
        return -score.mean()


class LesionTverskyCE(nn.Module):
    """病灶头：Tversky 为主，交叉熵降低并加重前景类。"""

    def __init__(self, batch_dice: bool, ddp: bool, alpha: float, beta: float,
                 fg_ce_weight: float, weight_tversky: float = 1.0, weight_ce: float = 0.5):
        super().__init__()
        self.tversky = MemoryEfficientTverskyLoss(
            apply_nonlin=softmax_helper_dim1,
            batch_dice=batch_dice,
            do_bg=False,
            smooth=1.0,
            ddp=ddp,
            alpha=alpha,
            beta=beta,
        )
        self.fg_ce_weight = fg_ce_weight
        self.weight_tversky = weight_tversky
        self.weight_ce = weight_ce

    def forward(self, net_output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        class_weight = net_output.new_tensor([1.0, self.fg_ce_weight])
        ce = F.cross_entropy(net_output, target[:, 0].long(), weight=class_weight)
        return self.weight_tversky * self.tversky(net_output, target) + self.weight_ce * ce


class autoPET3_Trainer_DLBCL_ES_LR1e4(autoPET3_Trainer):
    """较低学习率、早停，并用 Tversky 降低假阴性。

    上一轮 5e-4、200 轮里，Fold 1 和 Fold 3 的 EMA 最佳停在第 0 轮，
    折外假阴性体积升高。这一版：
    - 初始学习率 1e-4，最多 80 轮，验证 Tversky 连续 12 轮没有超过 0.002 就停；
    - checkpoint_best 按硬 Tversky（alpha=0.3, beta=0.7）保存，不再按 EMA Dice；
    - 病灶损失加重漏检，器官损失降到 0.25，batch 内两个 patch 都围绕病灶采样。
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 unpack_dataset: bool = True, device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.initial_lr = 1e-4
        self.num_epochs = 80
        self.save_every = 5
        self.early_stop_patience = 12
        self.early_stop_min_delta = 0.002
        self.tversky_alpha = 0.3
        self.tversky_beta = 0.7
        self.fg_ce_weight = 3.0
        self.organ_loss_weight = 0.25
        self.oversample_foreground_percent = 1.0
        self._set_batch_size_and_oversample()

        self._best_score = None
        self._best_epoch = None
        self._epochs_without_improve = 0
        self._stop_training = False
        self._last_val_tversky = None
        self._last_val_fn_rate = None

        for key in ("val_tversky", "val_fn_rate"):
            self.logger.my_fantastic_logging[key] = []

        self.print_to_log_file(
            "DLBCL early-stop fine-tune: "
            f"lr={self.initial_lr} max_epochs={self.num_epochs} "
            f"patience={self.early_stop_patience} min_delta={self.early_stop_min_delta} "
            f"fg_oversample={self.oversample_foreground_percent} "
            f"tversky_alpha={self.tversky_alpha} tversky_beta={self.tversky_beta} "
            f"fg_ce_weight={self.fg_ce_weight} organ_loss_weight={self.organ_loss_weight}"
        )

    def initialize(self):
        super().initialize()
        self.organ_loss = self.loss
        self.loss = self._build_lesion_loss()

    def _build_lesion_loss(self):
        loss = LesionTverskyCE(
            batch_dice=self.configuration_manager.batch_dice,
            ddp=self.is_ddp,
            alpha=self.tversky_alpha,
            beta=self.tversky_beta,
            fg_ce_weight=self.fg_ce_weight,
        )
        if not self.enable_deep_supervision:
            return loss
        deep_supervision_scales = self._get_deep_supervision_scales()
        weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
        weights[-1] = 0
        weights = weights / weights.sum()
        return DeepSupervisionWrapper(loss, weights)

    def _lesion_and_organ_loss(self, output, target, organ_output, target_organs):
        return self.loss(output, target) + self.organ_loss_weight * self.organ_loss(organ_output, target_organs)

    def train_step(self, batch: dict) -> dict:
        data = batch["data"]
        target = batch["target"]
        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            split = [(i[:, :1].to(self.device, non_blocking=True), i[:, 1:].to(self.device, non_blocking=True))
                     for i in target]
            target, target_organs = zip(*split)
        else:
            raise NotImplementedError("DLBCL trainer expects deep supervision targets")

        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output, organ_output = self.network(data, organ=True)
            loss = self._lesion_and_organ_loss(output, target, organ_output, target_organs)

        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        return {"loss": loss.detach().cpu().numpy()}

    def validation_step(self, batch: dict) -> dict:
        data = batch["data"]
        target = batch["target"]
        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            split = [(i[:, :1].to(self.device, non_blocking=True), i[:, 1:].to(self.device, non_blocking=True))
                     for i in target]
            target, target_organs = zip(*split)
        else:
            target = target.to(self.device, non_blocking=True)

        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output, organ_output = self.network(data, organ=True)
            loss = self._lesion_and_organ_loss(output, target, organ_output, target_organs)

        if self.enable_deep_supervision:
            output = output[0]
            target = target[0]

        axes = [0] + list(range(2, output.ndim))
        output_seg = output.argmax(1)[:, None]
        predicted = torch.zeros(output.shape, device=output.device, dtype=torch.float32)
        predicted.scatter_(1, output_seg, 1)
        tp, fp, fn, _ = get_tp_fp_fn_tn(predicted, target, axes=axes, mask=None)
        tp_hard = tp.detach().cpu().numpy()[1:]
        fp_hard = fp.detach().cpu().numpy()[1:]
        fn_hard = fn.detach().cpu().numpy()[1:]
        return {
            "loss": loss.detach().cpu().numpy(),
            "tp_hard": tp_hard,
            "fp_hard": fp_hard,
            "fn_hard": fn_hard,
        }

    def on_validation_epoch_end(self, val_outputs: list):
        outputs_collated = collate_outputs(val_outputs)
        tp = np.sum(outputs_collated["tp_hard"], 0)
        fp = np.sum(outputs_collated["fp_hard"], 0)
        fn = np.sum(outputs_collated["fn_hard"], 0)
        if self.is_ddp:
            world_size = dist.get_world_size()
            gathered = {}
            for name, value in (("tp", tp), ("fp", fp), ("fn", fn)):
                bucket = [None for _ in range(world_size)]
                dist.all_gather_object(bucket, value)
                gathered[name] = np.vstack([i[None] for i in bucket]).sum(0)
            tp, fp, fn = gathered["tp"], gathered["fp"], gathered["fn"]
            losses_val = [None for _ in range(world_size)]
            dist.all_gather_object(losses_val, outputs_collated["loss"])
            loss_here = np.vstack(losses_val).mean()
        else:
            loss_here = np.mean(outputs_collated["loss"])

        dice = [2 * i / (2 * i + j + k) for i, j, k in zip(tp, fp, fn)]
        mean_fg_dice = np.nanmean(dice)
        self.logger.log("mean_fg_dice", mean_fg_dice, self.current_epoch)
        self.logger.log("dice_per_class_or_region", dice, self.current_epoch)
        self.logger.log("val_losses", loss_here, self.current_epoch)

        tp_sum = float(np.sum(tp))
        fp_sum = float(np.sum(fp))
        fn_sum = float(np.sum(fn))
        denom = tp_sum + self.tversky_alpha * fp_sum + self.tversky_beta * fn_sum
        self._last_val_tversky = tp_sum / denom if denom > 0 else 0.0
        self._last_val_fn_rate = fn_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
        self.logger.log("val_tversky", self._last_val_tversky, self.current_epoch)
        self.logger.log("val_fn_rate", self._last_val_fn_rate, self.current_epoch)

    def on_epoch_end(self):
        self.logger.log("epoch_end_timestamps", time(), self.current_epoch)
        self.print_to_log_file("train_loss", np.round(self.logger.my_fantastic_logging["train_losses"][-1], decimals=4))
        self.print_to_log_file("val_loss", np.round(self.logger.my_fantastic_logging["val_losses"][-1], decimals=4))
        self.print_to_log_file(
            "Pseudo dice",
            [np.round(i, decimals=4) for i in self.logger.my_fantastic_logging["dice_per_class_or_region"][-1]],
        )
        self.print_to_log_file(f"Val Tversky {np.round(self._last_val_tversky, decimals=4)}")
        self.print_to_log_file(f"Val FN rate {np.round(self._last_val_fn_rate, decimals=4)}")
        elapsed = (
            self.logger.my_fantastic_logging["epoch_end_timestamps"][-1]
            - self.logger.my_fantastic_logging["epoch_start_timestamps"][-1]
        )
        self.print_to_log_file(f"Epoch time: {np.round(elapsed, decimals=2)} s")

        current_epoch = self.current_epoch
        if (current_epoch + 1) % self.save_every == 0 and current_epoch != (self.num_epochs - 1):
            self.save_checkpoint(join(self.output_folder, "checkpoint_latest.pth"))

        score = float(self._last_val_tversky)
        improved = self._best_score is None or score > (self._best_score + self.early_stop_min_delta)
        if improved:
            self._best_score = score
            self._best_epoch = current_epoch
            self._epochs_without_improve = 0
            self.print_to_log_file(f"New best val Tversky: {np.round(score, decimals=4)}")
            self.save_checkpoint(join(self.output_folder, "checkpoint_best.pth"))
        else:
            self._epochs_without_improve += 1
            self.print_to_log_file(
                f"No val Tversky improvement for {self._epochs_without_improve} epoch(s); "
                f"best {np.round(self._best_score, decimals=4)} at epoch {self._best_epoch}"
            )
            if self._epochs_without_improve >= self.early_stop_patience:
                self._stop_training = True
                self.print_to_log_file(
                    f"Early stop at epoch {current_epoch}. "
                    f"Best val Tversky {np.round(self._best_score, decimals=4)} at epoch {self._best_epoch}."
                )

        if self.local_rank == 0:
            self.logger.plot_progress_png(self.output_folder)
        self.current_epoch += 1

    def run_training(self):
        self.on_train_start()
        for _epoch in range(self.current_epoch, self.num_epochs):
            self.on_epoch_start()
            self.on_train_epoch_start()
            train_outputs = []
            for _batch_id in range(self.num_iterations_per_epoch):
                train_outputs.append(self.train_step(next(self.dataloader_train)))
            self.on_train_epoch_end(train_outputs)

            with torch.no_grad():
                self.on_validation_epoch_start()
                val_outputs = []
                for _batch_id in range(self.num_val_iterations_per_epoch):
                    val_outputs.append(self.validation_step(next(self.dataloader_val)))
                self.on_validation_epoch_end(val_outputs)

            self.on_epoch_end()
            if self._stop_training:
                break
        self.on_train_end()

    def save_checkpoint(self, filename: str) -> None:
        nnUNetTrainer.save_checkpoint(self, filename)
        if self.local_rank != 0 or self.disable_checkpointing:
            return
        checkpoint = torch.load(filename, map_location="cpu", weights_only=False)
        checkpoint["_best_score"] = self._best_score
        checkpoint["_best_epoch"] = self._best_epoch
        checkpoint["_epochs_without_improve"] = self._epochs_without_improve
        torch.save(checkpoint, filename)

    def load_checkpoint(self, filename_or_checkpoint):
        nnUNetTrainer.load_checkpoint(self, filename_or_checkpoint)
        if not isinstance(filename_or_checkpoint, str):
            checkpoint = filename_or_checkpoint
        else:
            checkpoint = torch.load(filename_or_checkpoint, map_location="cpu", weights_only=False)
        self._best_score = checkpoint.get("_best_score")
        self._best_epoch = checkpoint.get("_best_epoch")
        self._epochs_without_improve = int(checkpoint.get("_epochs_without_improve") or 0)
        self._stop_training = False

