"""Block 7: Knowledge Distillation (YOLO11s teacher -> YOLO11n student) on VisDrone2019-DET.

Combines standard YOLO11 detection loss (CIoU + BCE + DFL) with two explicit,
UAV-tailored distillation losses:
  1. Channel-Wise Knowledge Distillation (CWD, Shu et al. ICCV 2021) on FPN neck
     features [P3, P4, P5], weighted [0.50, 0.30, 0.20] to emphasize P3 (stride 8)
     where <32px small UAV targets live. Lightweight 1x1 Conv adapters project
     student channels (64, 128, 256) -> teacher channels (128, 256, 512) during
     training only and are discarded on save (zero inference overhead).
  2. Foreground-Focused Response Logit KD on Detect head class scores with
     temperature T=2.0, restricted to anchors where teacher max confidence > 0.10
     so dense background anchors do not drown small-object gradients.

Usage:
  # 1. Train YOLO11s teacher on identical v2_synth dataset:
  python src/07_distill_train.py teacher --data configs/visdrone_synth.yaml --epochs 40 --imgsz 1024 --batch 16 --device 0

  # 2. Distill YOLO11s -> YOLO11n student (exact 5.28 MB architecture):
  python src/07_distill_train.py distill \
    --teacher runs/detect/teacher_11s/weights/best.pt \
    --student yolo11n.pt \
    --data configs/visdrone_synth.yaml \
    --epochs 40 --imgsz 1024 --batch 24 --device 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.loss import v8DetectionLoss

ROOT = Path(__file__).resolve().parents[1]


class CWDAndLogitDistillLoss:
    """Wraps Ultralytics v8DetectionLoss with CWD feature KD + foreground logit KD.

    Plain Python class (like v8DetectionLoss) so teacher & adapters are NOT
    registered as submodules of student (preventing teacher leakage into ModelEMA
    or exported best.pt, and preventing duplicate optimizer param groups).
    """

    def __init__(
        self,
        student_model: nn.Module,
        teacher_model: nn.Module,
        cwd_weight: float = 10.0,
        logit_weight: float = 1.0,
        cwd_temp: float = 2.0,
        logit_temp: float = 2.0,
        fg_thresh: float = 0.10,
        level_weights: tuple[float, float, float] = (0.50, 0.30, 0.20),
    ):
        self.base_loss = v8DetectionLoss(student_model)
        self.teacher = teacher_model
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

        self.cwd_weight = cwd_weight
        self.logit_weight = logit_weight
        self.cwd_temp = cwd_temp
        self.logit_temp = logit_temp
        self.fg_thresh = fg_thresh
        self.level_weights = level_weights
        self._step = 0

        # Infer exact student/teacher neck channel dims from Detect heads (model.23)
        s_ch = list(student_model.model[-1].cv2[0][0].conv.in_channels for _ in [0])
        s_channels = [m[0].conv.in_channels for m in student_model.model[-1].cv2]
        t_channels = [m[0].conv.in_channels for m in teacher_model.model[-1].cv2]
        _ = s_ch
        self.adapters = nn.ModuleList(
            [nn.Conv2d(sc, tc, kernel_size=1, bias=False) for sc, tc in zip(s_channels, t_channels)]
        )
        for conv in self.adapters:
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")

        # Keep device synchronized with student
        dev = next(student_model.parameters()).device
        self.teacher.to(dev)
        self.adapters.to(dev)

    def _cwd_loss(self, s_feat: torch.Tensor, t_feat: torch.Tensor, adapter: nn.Module) -> torch.Tensor:
        """Channel-wise KL divergence over spatial (H*W) distributions."""
        s_proj = adapter(s_feat.float())
        t_ref = t_feat.float()
        b, c, h, w = s_proj.shape
        tau = self.cwd_temp
        log_p_s = F.log_softmax(s_proj.view(b, c, h * w) / tau, dim=-1)
        p_t = F.softmax(t_ref.view(b, c, h * w) / tau, dim=-1)
        # KL(p_t || p_s) averaged over batch and channels, scaled by tau^2
        kl = F.kl_div(log_p_s, p_t, reduction="batchmean") / c
        return kl * (tau * tau)

    def _fg_logit_loss(self, s_scores: torch.Tensor, t_scores: torch.Tensor) -> torch.Tensor:
        """Foreground-masked soft-label BCE distillation on Detect class logits."""
        # s_scores, t_scores: [B, nc, N]
        with torch.no_grad():
            t_prob = torch.sigmoid(t_scores.float())
            fg_mask = t_prob.max(dim=1).values > self.fg_thresh  # [B, N]
        if not fg_mask.any():
            return s_scores.sum() * 0.0

        T = self.logit_temp
        # Select foreground anchors: [K, nc]
        s_fg = s_scores.float().permute(0, 2, 1)[fg_mask]
        t_fg = t_scores.float().permute(0, 2, 1)[fg_mask]
        soft_targets = torch.sigmoid(t_fg / T)
        loss = F.binary_cross_entropy_with_logits(s_fg / T, soft_targets, reduction="mean")
        return loss * (T * T)

    def __call__(self, preds, batch):
        total_loss, loss_items = self.base_loss(preds, batch)
        s_dict = self.base_loss.parse_output(preds)

        imgs = batch["img"]
        dev = imgs.device
        if next(self.teacher.parameters()).device != dev:
            self.teacher.to(dev)
            self.adapters.to(dev)

        self.teacher.eval()
        with torch.no_grad():
            t_out = self.teacher(imgs.to(next(self.teacher.parameters()).dtype))
            t_dict = t_out[1] if isinstance(t_out, tuple) else t_out

        # 1. Channel-Wise Feature Distillation on P3/P4/P5
        cwd_total = imgs.new_tensor(0.0, dtype=torch.float32)
        for lw, sf, tf, adp in zip(self.level_weights, s_dict["feats"], t_dict["feats"], self.adapters):
            cwd_total = cwd_total + lw * self._cwd_loss(sf, tf, adp)

        # 2. Foreground-focused Response Logit Distillation
        logit_kd = self._fg_logit_loss(s_dict["scores"], t_dict["scores"])

        batch_size = imgs.shape[0]
        kd_loss = (self.cwd_weight * cwd_total + self.logit_weight * logit_kd) * batch_size
        self._step += 1
        if self._step == 1 or self._step % 200 == 0:
            print(
                f"[distill] step={self._step} base={total_loss.sum().item():.3f} "
                f"cwd={(self.cwd_weight * cwd_total * batch_size).item():.3f} "
                f"logit={(self.logit_weight * logit_kd * batch_size).item():.3f}",
                flush=True,
            )
        # Append KD as a 4th scalar slot so Ultralytics `loss.sum()` adds it exactly once (no 3x broadcast)
        total_loss = torch.cat([total_loss, kd_loss.to(total_loss.dtype).reshape(1)])
        return total_loss, loss_items


def make_distill_trainer(teacher_path: str, cwd_weight: float, logit_weight: float):
    """Factory returning a DetectionTrainer subclass bound to a frozen YOLO11s teacher."""

    class DistillDetectionTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            student = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            student.args = self.args
            student = student.to(self.device)
            teacher = YOLO(teacher_path).model.to(self.device)
            student.criterion = CWDAndLogitDistillLoss(
                student_model=student,
                teacher_model=teacher,
                cwd_weight=cwd_weight,
                logit_weight=logit_weight,
            )
            return student

        def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
            optimizer = super().build_optimizer(
                model, name=name, lr=lr, momentum=momentum, decay=decay, iterations=iterations
            )
            # Add 1x1 CWD adapter parameters so they optimize jointly with student weights
            crit = getattr(model, "criterion", None)
            if crit is not None and hasattr(crit, "adapters"):
                actual_lr = optimizer.param_groups[0]["lr"]
                optimizer.add_param_group({"params": list(crit.adapters.parameters()), "weight_decay": 0.0, "lr": actual_lr})
            return optimizer

    return DistillDetectionTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO11s teacher or distill YOLO11s -> YOLO11n.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_t = sub.add_parser("teacher", help="Train YOLO11s teacher model on VisDrone.")
    p_t.add_argument("--model", default="yolo11s.pt")
    p_t.add_argument("--data", default=str(ROOT / "configs" / "visdrone_synth.yaml"))
    p_t.add_argument("--name", default="teacher_11s")
    p_t.add_argument("--epochs", type=int, default=40)
    p_t.add_argument("--imgsz", type=int, default=1024)
    p_t.add_argument("--batch", type=int, default=16)
    p_t.add_argument("--seed", type=int, default=42)
    p_t.add_argument("--device", default="0")
    p_t.add_argument("--workers", type=int, default=8)

    p_d = sub.add_parser("distill", help="Distill trained YOLO11s teacher into YOLO11n student.")
    p_d.add_argument("--teacher", required=True, help="Path to trained teacher best.pt")
    p_d.add_argument("--student", default="yolo11n.pt")
    p_d.add_argument("--data", default=str(ROOT / "configs" / "visdrone_synth.yaml"))
    p_d.add_argument("--name", default="v3_distill_11n")
    p_d.add_argument("--epochs", type=int, default=40)
    p_d.add_argument("--imgsz", type=int, default=1024)
    p_d.add_argument("--batch", type=int, default=24)
    p_d.add_argument("--seed", type=int, default=42)
    p_d.add_argument("--device", default="0")
    p_d.add_argument("--workers", type=int, default=8)
    p_d.add_argument("--cwd-weight", type=float, default=10.0)
    p_d.add_argument("--logit-weight", type=float, default=1.0)

    p_s = sub.add_parser("smoke", help="Local CPU/MPS 1-batch smoke test of CWD + Logit KD loss & backward.")
    p_s.add_argument("--student", default="yolo11n.pt")
    p_s.add_argument("--teacher", default="yolo11s.pt")

    args = parser.parse_args()

    if args.cmd == "smoke":
        print("[smoke] Loading student & teacher...")
        student = YOLO(args.student).model.train()
        for p in student.parameters():
            p.requires_grad_(True)
        teacher = YOLO(args.teacher).model.eval()
        # Ensure args attribute exists on student for v8DetectionLoss
        from types import SimpleNamespace
        student.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        crit = CWDAndLogitDistillLoss(student, teacher)
        x = torch.randn(2, 3, 256, 256)
        batch = {
            "img": x,
            "batch_idx": torch.tensor([0.0, 1.0]),
            "cls": torch.tensor([[3.0], [5.0]]),
            "bboxes": torch.tensor([[0.5, 0.5, 0.1, 0.1], [0.3, 0.4, 0.08, 0.08]]),
        }
        preds = student(x)
        loss, items = crit(preds, batch)
        loss.sum().backward()
        grad_ok = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in student.parameters())
        adp_ok = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in crit.adapters.parameters())
        t_frozen = all(p.grad is None for p in teacher.parameters())
        print(
            f"[smoke] base={loss[:3].sum().item():.4f} | kd={loss[3].item():.4f} | "
            f"student_grad={grad_ok} | adapter_grad={adp_ok} | teacher_frozen={t_frozen}"
        )
        assert grad_ok and adp_ok and t_frozen, "Smoke test failed!"
        print("[smoke] PASSED!")
        return

    if args.cmd == "teacher":
        model = YOLO(args.model)
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            seed=args.seed,
            deterministic=True,
            project=str(ROOT / "runs" / "detect"),
            name=args.name,
            exist_ok=True,
            device=args.device,
            workers=args.workers,
            patience=15,
            cos_lr=True,
            save=True,
            plots=True,
        )
        return

    if args.cmd == "distill":
        trainer_cls = make_distill_trainer(
            teacher_path=str(Path(args.teacher).resolve()),
            cwd_weight=args.cwd_weight,
            logit_weight=args.logit_weight,
        )
        overrides = dict(
            model=args.student,
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            seed=args.seed,
            deterministic=True,
            project=str(ROOT / "runs" / "detect"),
            name=args.name,
            exist_ok=True,
            device=args.device,
            workers=args.workers,
            patience=15,
            cos_lr=True,
            save=True,
            plots=True,
        )
        trainer = trainer_cls(overrides=overrides)
        trainer.train()


if __name__ == "__main__":
    main()
