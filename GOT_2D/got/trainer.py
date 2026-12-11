import os
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .dataset import PTVFlow2DDataset
from .loss import dustbin_nll_loss
from .metrics import compute_batch_metrics
from .model import GOTMatcher, disable_tf32, load_checkpoint


LEARNING_RATE = 1e-2
WEIGHT_DECAY = 1e-4
SEED = 42
CHECKPOINT_INTERVAL = 1


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def save_checkpoint(model, optimizer, path, epoch, args, best_val_match_acc):
    """Atomically save model and optimizer state dictionaries alongside training metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
        model = model.module
    checkpoint = {
        "epoch": epoch,
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "best_val_match_acc": best_val_match_acc,
    }
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary_path = Path(handle.name)
    try:
        torch.save(checkpoint, str(temporary_path))
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


class Trainer:
    """Train and evaluate GOT with fixed-rate AdamW and validation-based model selection."""

    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.checkpoint_dir = Path(args.output_dir) / "checkpoints"
        disable_tf32()
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

        self.model = GOTMatcher(args.multi_scale_k, args.num_candidates, args.nb_iter).to(self.device)
        self.optimizer = AdamW(self.model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        self.begin_epoch = 1
        self.best_val_match_acc = float("-inf")
        self.best_path = None
        if args.resume is not None:
            self.resume(args.resume)

        self.train_loader = self._build_loader("train", args.batch_size, SEED)
        self.val_loader = self._build_loader("test", args.test_batch_size, SEED + 1)

    def _build_loader(self, partition, batch_size, seed):
        args = self.args
        dataset = PTVFlow2DDataset(
            root=args.dataset_dir, partition=partition, num_points=args.num_points,
            birth_death_min=args.birth_death_min, birth_death_max=args.birth_death_max,
            radius_k=self.model.radius_k,
        )
        training = partition == "train"
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=training, drop_last=training,
            num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
            collate_fn=dataset.collate_fn, worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(seed),
        )
        if not len(loader):
            raise ValueError(f"{partition} split contains {len(dataset)} files for batch size {batch_size}")
        return loader

    def resume(self, path):
        checkpoint = load_checkpoint(self.model, path, map_location=self.device)
        self.begin_epoch = int(checkpoint["epoch"]) + 1
        opt_state = checkpoint.get("optimizer_state_dict")
        if opt_state is not None:
            self.optimizer.load_state_dict(opt_state)
            for group in self.optimizer.param_groups:
                group.update(lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        self.best_val_match_acc = checkpoint.get("best_val_match_acc", float("-inf"))
        candidate = Path(path).with_name("best_checkpoint.params")
        self.best_path = candidate if candidate.is_file() else Path(path)
        print(f"Resumed {path}; starting at epoch {self.begin_epoch}", flush=True)

    def _run_epoch(self, loader, epoch, phase, writer=None):
        training = phase == "Train"
        self.model.train(training)
        batches = []
        progress = tqdm(loader, desc=f"{phase} {epoch}")
        with torch.set_grad_enabled(training):
            for i, batch in enumerate(progress):
                pc1, pc2, flow, gt_idx = (tensor.to(self.device) for tensor in batch)
                if training:
                    self.optimizer.zero_grad()
                output = self.model((pc1, pc2))
                loss = dustbin_nll_loss(output["transport_cross"], gt_idx)
                if training:
                    loss.backward()
                    self.optimizer.step()

                metrics = compute_batch_metrics(
                    pc1, pc2, flow, gt_idx, output["match_indices"], output["valid_mask"]
                )
                metrics["loss"] = np.float32(loss.item())
                batches.append(metrics)
                progress.set_postfix(loss=f"{metrics['loss']:.5f}", match_acc=f"{metrics['match_acc']:.5f}")
                if writer is not None:
                    step = (epoch - 1) * len(loader) + i
                    for name, value in metrics.items():
                        writer.add_scalar(f"{phase}/{name}", value, step)

        means = {key: float(np.mean([row[key] for row in batches])) for key in batches[0]}
        print(f"{phase} epoch {epoch}  " + "  ".join(f"{key}={value:.6f}" for key, value in means.items()))
        return means

    def _save(self, name, epoch):
        path = self.checkpoint_dir / name
        save_checkpoint(self.model, self.optimizer, path, epoch, self.args, self.best_val_match_acc)
        return path

    def fit(self):
        args = self.args
        with SummaryWriter(log_dir=str(Path(args.output_dir) / "logs")) as writer:
            for epoch in range(self.begin_epoch, args.num_epochs + 1):
                self._run_epoch(self.train_loader, epoch, "Train", writer)
                metrics = self._run_epoch(self.val_loader, epoch, "Val", writer)
                if metrics["match_acc"] > self.best_val_match_acc:
                    self.best_val_match_acc = metrics["match_acc"]
                    self.best_path = self._save("best_checkpoint.params", epoch)
                self._save("last_checkpoint.params", epoch)
                if epoch % CHECKPOINT_INTERVAL == 0:
                    self._save(f"{epoch:03d}.params", epoch)

        if self.best_path is not None:
            best = load_checkpoint(self.model, self.best_path, map_location=self.device)
            self._run_epoch(self.val_loader, best["epoch"], "Test")
