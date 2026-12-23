from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


def set_seed(seed: int = 42) -> None:
    """Tekrarlanabilir sonuçlar için PyTorch ve NumPy rastgelelik tohumunu sabitler."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(
    model: nn.Module,
    train_loader,
    epochs: int = 5,
    lr: float = 0.001,
    model_save_path: str = "outputs/mnist_ysa_model.pth",
    seed: int = 42,
):
    """Modeli Adam + CrossEntropyLoss ile eğitir, geçmişi döndürür ve ağırlıkları kaydeder."""
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Eğitim cihazı: {device}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "train_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_loss = running_loss / total
        epoch_acc = 100.0 * correct / total
        history["train_loss"].append(round(epoch_loss, 6))
        history["train_acc"].append(round(epoch_acc, 4))

        print(
            f"Epoch [{epoch}/{epochs}] - "
            f"Train Loss: {epoch_loss:.4f} | Train Accuracy: %{epoch_acc:.2f}"
        )

    Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_save_path)
    print(f"Eğitilmiş model ağırlıkları kaydedildi: {model_save_path}")

    return model, history, device
