import torch


def calculate_accuracy(preds, labels):

    # Get predicted class indices
    _, predicted = torch.max(preds, 1)

    # Count correct predictions
    correct = (predicted == labels).sum().item()

    return correct / labels.size(0)


def save_checkpoint(
    model,
    optimizer,
    epoch,
    best_acc,
    path
):

    # Save model training state
    torch.save({

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "best_acc": best_acc

    }, path)

