import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .dataset import FluidFlow3DDataset
from .loss import dustbin_nll_loss
from .metrics import flow_metrics, match_accuracy
from .model import GOTMatcher, disable_tf32, load_checkpoint


LEARNING_RATE = 1e-2
WEIGHT_DECAY = 1e-4
SEED = 42
CHECKPOINT_INTERVAL = 1


def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _loader(args, partition, radius_k, batch_size, shuffle, seed):
    dataset = FluidFlow3DDataset(
        num_points=args.num_points, root=args.dataset_dir, partition=partition,
        radius_k=radius_k, birth_death_min=args.birth_death_min,
        birth_death_max=args.birth_death_max,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, drop_last=shuffle,
        num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
        collate_fn=dataset.collate_fn, worker_init_fn=_seed_worker,
        generator=torch.Generator().manual_seed(seed),
    )
    if not len(loader):
        raise ValueError(f"{partition} has {len(dataset)} samples for batch size {batch_size}")
    return loader


def _save_checkpoint(path, model, optimizer, epoch, best_accuracy, args):
    base_model = model.module if isinstance(
        model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)
    ) else model
    state = {
        "epoch": epoch,
        "state_dict": base_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_match_acc": best_accuracy,
        "args": {key: str(value) if hasattr(value, "__fspath__") else value
                 for key, value in vars(args).items()},
    }
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
        temporary_path = type(path)(tmp.name)
    try:
        torch.save(state, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    names = ("loss", "epe", "rmse", "outlier", "match_acc", "matched_acc", "unmatched_acc")
    totals = dict.fromkeys(names, 0.0)
    with torch.set_grad_enabled(training):
        for pc1, pc2, flow, gt_idx in loader:
            pc1, pc2, flow, gt_idx = [value.to(device) for value in (pc1, pc2, flow, gt_idx)]
            if training:
                optimizer.zero_grad()
            output = model((pc1, pc2))
            loss = dustbin_nll_loss(output["transport_cross"], gt_idx)
            if training:
                loss.backward()
                optimizer.step()

            with torch.no_grad():
                indices, valid = output["match_indices"], output["valid_mask"]
                matched_ids = indices.masked_fill(~valid, -1)
                gather_idx = indices.unsqueeze(-1).expand_as(pc1)
                estimated_flow = pc2.gather(1, gather_idx) - pc1
                estimated_flow[~valid] = 0
                epe, rmse, outlier = flow_metrics(estimated_flow, flow, gt_idx >= 0)
                accuracy = match_accuracy(matched_ids, gt_idx)
                values = (loss.item(), epe, rmse, outlier, *(value.item() for value in accuracy))
                for name, value in zip(names, values):
                    totals[name] += float(value)
            del output, loss
    batches = len(loader)
    return {name: total / batches for name, total in totals.items()}


def _print_metrics(label, epoch, metrics, batches):
    values = " ".join(f"{name}={value:.6f}" for name, value in metrics.items())
    print(f"{label} epoch={epoch} batches={batches} {values}", flush=True)


def train(args):
    disable_tf32()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = GOTMatcher(args.multi_scale_k, args.num_candidates, args.nb_iter).to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    begin_epoch = 1
    best_accuracy = float("-inf")
    if args.resume:
        checkpoint = load_checkpoint(model, args.resume, device)
        begin_epoch = checkpoint["epoch"] + 1
        optimizer_state = checkpoint.get("optimizer_state_dict")
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
            for group in optimizer.param_groups:
                group.update(lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        best_accuracy = checkpoint.get("best_val_match_acc", best_accuracy)
        del checkpoint, optimizer_state
        print(f"Resumed {args.resume} at epoch {begin_epoch}")

    train_loader = _loader(args, "train", model.radius_k, args.batch_size, True, SEED)
    val_loader = _loader(args, "test", model.radius_k, args.test_batch_size, False, SEED + 1)
    checkpoints = args.output_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    best_path = checkpoints / "best_checkpoint.params"
    last_path = checkpoints / "last_checkpoint.params"
    print(f"Device: {device}; fixed learning rate: {LEARNING_RATE}")

    for epoch in range(begin_epoch, args.num_epochs + 1):
        _print_metrics("train", epoch, _run_epoch(model, train_loader, device, optimizer), len(train_loader))
        val_metrics = _run_epoch(model, val_loader, device)
        _print_metrics("val", epoch, val_metrics, len(val_loader))
        val_accuracy = val_metrics["match_acc"]
        if val_accuracy > best_accuracy or (epoch == begin_epoch and not best_path.is_file()):
            best_accuracy = val_accuracy
            _save_checkpoint(best_path, model, optimizer, epoch, best_accuracy, args)
        _save_checkpoint(last_path, model, optimizer, epoch, best_accuracy, args)
        print(f"Saved {last_path}", flush=True)
        if epoch % CHECKPOINT_INTERVAL == 0:
            epoch_path = checkpoints / f"{epoch:03d}.params"
            _save_checkpoint(epoch_path, model, optimizer, epoch, best_accuracy, args)
            print(f"Saved {epoch_path}", flush=True)

    evaluation_checkpoint = best_path if best_path.is_file() else args.resume
    checkpoint = load_checkpoint(model, evaluation_checkpoint, device)
    best_epoch = checkpoint["epoch"]
    del checkpoint
    print(f"Reloaded {evaluation_checkpoint} for testing")
    _print_metrics("test", best_epoch, _run_epoch(model, val_loader, device), len(val_loader))
