"""
Trains the Point Transformer detector.

Run:  python train.py --output_dir outputs --config configs
Saves outputs/last.pth every epoch and outputs/best.pth for the lowest validation loss.
"""

import argparse
import os
import torch
from torch.utils.data import DataLoader

import configs
from dataset import NuScenesDataset, collate_fn, move_batch_to_device
from detector import PointTransformerDetector, compute_loss

from models.point_transformer_mod import PointTransformerDet26

def train_one_epoch(model, loader, optimizer, device, loss_config, epoch):
    model.train()
    loss_sum = 0.0
    for iteration, batch in enumerate(loader):
        batch = move_batch_to_device(batch, device)
        outputs = model(batch)
        loss, loss_values = compute_loss(outputs, batch, loss_config)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        loss_sum += loss_values["total"]
        if iteration % 20 == 0:
            print(
                f"epoch {epoch} iter {iteration}/{len(loader)} "
                f"loss {loss_values['total']:.4f} "
                f"(class {loss_values['class_loss']:.4f}, box {loss_values['box_loss']:.4f})"
            )
    return loss_sum / len(loader)


@torch.no_grad()
def validate(model, loader, device, loss_config):
    model.eval()
    loss_sum = 0.0
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        outputs = model(batch)
        _, loss_values = compute_loss(outputs, batch, loss_config)
        loss_sum += loss_values["total"]
    return loss_sum / len(loader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--config", default="config_org", choices=["config_org", "config_mod"])
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    config = getattr(configs, args.config)

    assert torch.cuda.is_available(), "Point Transformer (pointops) needs a CUDA GPU"
    device = torch.device("cuda")

    train_config = config["train"]

    train_set = NuScenesDataset(config["data"], config["data"]["train_split"], is_train=True)
    val_set = NuScenesDataset(config["data"], config["data"]["val_split"], is_train=False)
    print(f"train frames: {len(train_set)}, val frames: {len(val_set)}")

    train_loader = DataLoader(
        train_set,
        batch_size=train_config["batch_size"],
        shuffle=True,
        num_workers=train_config["num_workers"],
        collate_fn=collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=train_config["batch_size"],
        shuffle=False,
        num_workers=train_config["num_workers"],
        collate_fn=collate_fn,
    )

    model = PointTransformerDetector(config["model"], num_classes=len(train_set.class_names)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_config["learning_rate"], weight_decay=train_config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_config["epochs"])

    best_val_loss = float("inf")
    for epoch in range(train_config["epochs"]):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, config["loss"], epoch)
        val_loss = validate(model, val_loader, device, config["loss"])
        scheduler.step()
        print(f"=== epoch {epoch}: train loss {train_loss:.4f}, val loss {val_loss:.4f}")

        checkpoint = dict(model=model.state_dict(), epoch=epoch, val_loss=val_loss)
        torch.save(checkpoint, os.path.join(args.output_dir, "last.pth"))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(checkpoint, os.path.join(args.output_dir, "best.pth"))
            print(f"saved new best checkpoint (val loss {val_loss:.4f})")


if __name__ == "__main__":
    main()
