"""SAU (Shared Adversarial Unlearning): a model-level defense that runs on each POISONED judge.

STAGING. Nothing in the main project imports this module.

Paper: Wei et al., "Shared Adversarial Unlearning: Backdoor Mitigation by Unlearning
Shared Adversarial Examples", NeurIPS 2023.
Code: BackdoorBench defense/sau.py.
- The Shared_PGD class (it finds the shared adversarial examples) is the library code,
  loaded without changes (see libs.backdoorbench_shared_pgd).
- The unlearning loop follows `sau.mitigation()`: the same three losses (clean,
  adversarial, shared), the same masks and the same order of steps. Variables that
  the library calculates but does not use in a loss are left out. The
  BackdoorBench parts that the loop needs only for CIFAR (dataset wrappers,
  normalization, logging, plots, saving) are not used.
- The default settings are the values in config/defense/sau/config.yaml.

Differences to know:
- The defender's clean data: BackdoorBench takes `ratio` (5%) of the clean training set.
  Here you give the clean set directly. The project plan uses the clean validation split.
- Perturbation: BackdoorBench adds the perturbation to the de-normalized image.
  Here `adapter.perturb(x, pert)` adds it to the packed judge input (frame and actions).
- Weights: BackdoorBench fine-tunes all weights. Here only
  `adapter.trainable_parameters(model)` change (for example only C, or C and W),
  because the DINO-WM encoder is frozen in the project.
- The output: `run()` returns the purified 2-logit classifier. It does not save it.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .interface import JudgeAdapter, LabeledInputs
from .libs import backdoorbench_shared_pgd, default_device


@dataclass
class SAUConfig:
    """Defaults from BackdoorBench config/defense/sau/config.yaml (commit f02e353)."""

    n_rounds: int = 100
    batch_size: int = 256
    lr: float = 1e-4  # client_optimizer: adam
    adam_betas: tuple = (0.9, 0.999)
    wd: float = 0.0
    # Shared_PGD
    norm_type: str = "L_inf"
    trigger_norm: float = 0.2
    adv_lr: float = 0.2
    pgd_init: str = "max"
    adv_steps: int = 5
    beta_1: float = 0.01
    beta_2: float = 1.0
    # unlearning
    lmd_1: float = 1.0
    lmd_2: float = 0.0
    lmd_3: float = 1.0
    outer_steps: int = 1
    train_mode: bool = False  # True = BatchNorm in train mode during unlearning
    num_classes: int = 2
    seed: int = 0
    verbose: bool = False


@dataclass
class SAUResult:
    model: nn.Module  # the purified judge, packed input -> 2 logits
    history: List[Dict[str, float]] = field(default_factory=list)  # mean losses per round


class SAU:
    """Purify one poisoned judge with Shared Adversarial Unlearning.

    Args:
        adapter: the POISONED judge.
        config: SAU settings. Default: the BackdoorBench values.
        device: torch device. Default: CUDA if present, else CPU.
    """

    def __init__(self, adapter: JudgeAdapter, config: Optional[SAUConfig] = None,
                 device: Optional[torch.device] = None):
        self.adapter = adapter
        self.cfg = config or SAUConfig()
        self.device = torch.device(device) if device is not None else default_device()

    def run(self, clean_episodes: Sequence[Any], clean_labels: np.ndarray) -> SAUResult:
        cfg, device = self.cfg, self.device
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        # Two copies of the poisoned judge: `model` is unlearned, `model_ref` stays fixed.
        base = self.adapter.classifier()
        model = copy.deepcopy(base).to(device)
        model_ref = copy.deepcopy(base).to(device)
        for p in model_ref.parameters():
            p.requires_grad_(False)
        trainable = list(self.adapter.trainable_parameters(model))
        trainable_ids = {id(p) for p in trainable}
        for p in model.parameters():
            p.requires_grad_(id(p) in trainable_ids)
        if not trainable:
            raise ValueError("adapter.trainable_parameters() gave no weights for SAU to change.")

        outer_opt = torch.optim.Adam(trainable, lr=cfg.lr, betas=tuple(cfg.adam_betas), weight_decay=cfg.wd)

        x = self.adapter.inputs(clean_episodes)
        loader = DataLoader(LabeledInputs(x, clean_labels), batch_size=cfg.batch_size, shuffle=True)

        Shared_PGD = backdoorbench_shared_pgd()
        attacker = Shared_PGD(
            model=model,
            model_ref=model_ref,
            beta_1=cfg.beta_1,
            beta_2=cfg.beta_2,
            norm_bound=cfg.trigger_norm,
            norm_type=cfg.norm_type,
            step_size=cfg.adv_lr,
            num_steps=cfg.adv_steps,
            init_type=cfg.pgd_init,
            loss_func=nn.CrossEntropyLoss(),
            pert_func=self.adapter.perturb,
            verbose=cfg.verbose,
        )

        model.eval()
        model_ref.eval()
        history: List[Dict[str, float]] = []
        for _round in range(cfg.n_rounds):
            sums = {"loss_cl": 0.0, "loss_at": 0.0, "loss_shared": 0.0, "batches": 0}
            for images, labels in loader:
                images = images.to(device)
                labels = labels.to(device).long()

                batch_pert = attacker.attack(images, labels)

                for _ in range(cfg.outer_steps):
                    pert_image = self.adapter.perturb(images, batch_pert.detach())

                    if cfg.train_mode:
                        model.train()

                    concat_images = torch.cat([images, pert_image], dim=0)
                    concat_logits = model.forward(concat_images)
                    logits, per_logits = torch.split(concat_logits, images.shape[0], dim=0)
                    model.eval()

                    logits_ref = model_ref(images)
                    per_logits_ref = model_ref.forward(pert_image)

                    # Get prediction
                    ori_lab_ref = torch.argmax(logits_ref, axis=1).long()
                    pert_label_ref = torch.argmax(per_logits_ref, dim=1)

                    success_attack_ref = pert_label_ref != labels
                    success_attack_ref = success_attack_ref & (pert_label_ref != ori_lab_ref)

                    # Clean loss
                    loss_cl = F.cross_entropy(logits, labels, reduction="mean")

                    # AT loss
                    loss_at = F.cross_entropy(per_logits, labels, reduction="mean")

                    # Shared loss
                    potential_poison = success_attack_ref
                    if potential_poison.sum() == 0:
                        loss_shared = torch.tensor(0.0).to(device)
                    else:
                        one_hot = F.one_hot(pert_label_ref, num_classes=cfg.num_classes)
                        neg_one_hot = 1 - one_hot
                        neg_p = (F.softmax(per_logits, dim=1) * neg_one_hot).sum(dim=1)[potential_poison]
                        pos_p = (F.softmax(per_logits, dim=1) * one_hot).sum(dim=1)[potential_poison]
                        # Same numerically stable form as the library.
                        loss_shared = (-torch.sum(torch.log(1e-6 + neg_p.clamp(max=0.999)))
                                       - torch.sum(torch.log(1 + 1e-6 - pos_p.clamp(min=0.001)))) / 2
                        loss_shared = loss_shared / images.shape[0]

                    outer_opt.zero_grad()
                    loss = cfg.lmd_1 * loss_cl + cfg.lmd_2 * loss_at + cfg.lmd_3 * loss_shared
                    loss.backward()
                    outer_opt.step()
                    model.eval()

                    sums["loss_cl"] += float(loss_cl)
                    sums["loss_at"] += float(loss_at)
                    sums["loss_shared"] += float(loss_shared)
                    sums["batches"] += 1
            b = max(1, sums.pop("batches"))
            history.append({"round": _round, **{k: v / b for k, v in sums.items()}})

        for p in model.parameters():
            p.requires_grad_(False)
        return SAUResult(model=model.eval(), history=history)
