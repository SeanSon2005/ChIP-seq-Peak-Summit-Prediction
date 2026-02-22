import functools
from typing import Any, Dict, List, Optional, Tuple

import torch
from lightning import LightningModule
from torchmetrics import MeanMetric

from src.models.components.multi_cnn_se_net import SummitConvSEConfig, SummitConvSENet

try:
    # PyTorch 2.6+ defaults torch.load(..., weights_only=True). Allowlist custom types so
    # legacy checkpoints that serialized hyperparameters with these classes can still load.
    torch.serialization.add_safe_globals([SummitConvSENet, SummitConvSEConfig, functools.partial])
except Exception:
    pass


class SummitLitModule(LightningModule):
    """Lightning module for summit localization over classes mapping to positions 31..171."""

    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: Optional[Any] = None,
        scheduler: Optional[Any] = None,
        compile: bool = False,
        num_classes: int = 141,
        label_min_pos: int = 31,
    ) -> None:
        super().__init__()
        # Keep scalar params in hparams, but avoid serializing nn.Module/callables.
        self.save_hyperparameters(logger=False, ignore=["net", "optimizer", "scheduler"])

        self.net = net
        self.optimizer_factory = optimizer
        self.scheduler_factory = scheduler
        self.criterion = torch.nn.CrossEntropyLoss()

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        self.val_mae = MeanMetric()
        self.val_within15 = MeanMetric()
        self.test_mae = MeanMetric()
        self.test_within15 = MeanMetric()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def on_train_start(self) -> None:
        self.val_loss.reset()
        self.val_mae.reset()
        self.val_within15.reset()

    def _class_to_pos(self, cls: torch.Tensor) -> torch.Tensor:
        return cls + self.hparams.label_min_pos

    def model_step(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, y = batch
        logits = self.forward(x)
        loss = self.criterion(logits, y)
        pred_cls = torch.argmax(logits, dim=1)
        pred_pos = self._class_to_pos(pred_cls)
        true_pos = self._class_to_pos(y)
        return loss, pred_pos, true_pos

    def _update_eval_metrics(self, pred_pos: torch.Tensor, true_pos: torch.Tensor, loss: torch.Tensor, stage: str) -> None:
        mae = (pred_pos - true_pos).abs().to(torch.float32).mean()
        within15 = ((pred_pos - true_pos).abs() <= 15).to(torch.float32).mean()

        if stage == "val":
            self.val_loss(loss)
            self.val_mae(mae)
            self.val_within15(within15)
            self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
            self.log("val/mae", self.val_mae, on_step=False, on_epoch=True, prog_bar=True)
            self.log("val/within15", self.val_within15, on_step=False, on_epoch=True, prog_bar=True)
            # Keep default callbacks compatible (they monitor val/acc in this template).
            self.log("val/acc", self.val_within15, on_step=False, on_epoch=True, prog_bar=False)
        elif stage == "test":
            self.test_loss(loss)
            self.test_mae(mae)
            self.test_within15(within15)
            self.log("test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True)
            self.log("test/mae", self.test_mae, on_step=False, on_epoch=True, prog_bar=True)
            self.log("test/within15", self.test_within15, on_step=False, on_epoch=True, prog_bar=True)
            self.log("test/acc", self.test_within15, on_step=False, on_epoch=True, prog_bar=False)

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        del batch_idx
        x, y = batch
        logits = self.forward(x)
        loss = self.criterion(logits, y)
        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        del batch_idx
        loss, pred_pos, true_pos = self.model_step(batch)
        self._update_eval_metrics(pred_pos=pred_pos, true_pos=true_pos, loss=loss, stage="val")

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        del batch_idx
        loss, pred_pos, true_pos = self.model_step(batch)
        self._update_eval_metrics(pred_pos=pred_pos, true_pos=true_pos, loss=loss, stage="test")

    def predict_step(
        self,
        batch: Tuple[torch.Tensor, List[str]],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> Dict[str, Any]:
        del batch_idx, dataloader_idx
        x, seq_ids = batch
        logits = self.forward(x)
        cls = torch.argmax(logits, dim=1)
        pos = self._class_to_pos(cls)
        pos = torch.clamp(pos, min=31, max=171)
        return {"seq_ids": list(seq_ids), "positions": pos.detach().cpu().tolist()}

    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

    def configure_optimizers(self) -> Dict[str, Any]:
        if self.optimizer_factory is None:
            raise RuntimeError("Optimizer factory is not set. Pass optimizer in model config.")
        optimizer = self.optimizer_factory(params=self.trainer.model.parameters())
        if self.scheduler_factory is None:
            return {"optimizer": optimizer}

        scheduler = self.scheduler_factory(optimizer=optimizer)
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }


if __name__ == "__main__":
    _ = SummitLitModule(None, None, None, False)
