# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportAttributeAccessIssue=false
# pyright: reportMissingTypeStubs=false, reportArgumentType=false
from pathlib import Path

import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from torch import nn

from claimlens.plots import plot_losses
from claimlens.visits import load_splits


def main() -> None:
    torch.manual_seed(0)
    train, validation, test = load_splits()
    print(train.x.shape, validation.x.shape, test.x.shape)

    baseline = LogisticRegression(max_iter=1000)
    baseline.fit(train.x.numpy(), train.y.numpy())
    for name, split in [("validation", validation), ("test", test)]:
        guesses = baseline.predict(split.x.numpy())
        score = f1_score(split.y.numpy(), guesses, average="macro")
        print(f"baseline {name} macro F1: {score:.3f}")

    model = nn.Sequential(nn.Linear(train.x.shape[1], 64), nn.ReLU(), nn.Linear(64, 8))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    train_losses: list[float] = []
    validation_losses: list[float] = []
    best_loss = float("inf")
    best_weights = model.state_dict()

    for epoch in range(30):
        batch_losses: list[float] = []
        for batch in torch.randperm(len(train.y)).split(32):
            optimizer.zero_grad()
            predictions = model(train.x[batch])
            loss = loss_fn(predictions, train.y[batch])
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        train_losses.append(sum(batch_losses) / len(batch_losses))

        with torch.no_grad():
            validation_loss = loss_fn(model(validation.x), validation.y).item()
        validation_losses.append(validation_loss)

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_weights = {name: value.clone() for name, value in model.state_dict().items()}

        print(epoch + 1, round(train_losses[-1], 3), round(validation_loss, 3))

    model.load_state_dict(best_weights)
    for name, split in [("validation", validation), ("test", test)]:
        with torch.no_grad():
            guesses = model(split.x).argmax(1)
        score = f1_score(split.y.numpy(), guesses.numpy(), average="macro")
        print(f"network {name} macro F1: {score:.3f}")

    plot_losses(train_losses, validation_losses, Path("reports/day02_losses.png"))


if __name__ == "__main__":
    main()
