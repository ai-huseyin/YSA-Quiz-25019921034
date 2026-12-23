import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

from src.data_loader import MNIST_MEAN, MNIST_STD


def evaluate_model(model: nn.Module, test_loader, device: torch.device):
    """Modeli test setinde değerlendirir; kayıp, doğruluk ve tahmin detaylarını döndürür."""
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []
    all_probs = []
    all_images = []

    with torch.no_grad():
        for images, labels in test_loader:
            images_dev, labels_dev = images.to(device), labels.to(device)
            logits = model(images_dev)
            loss = criterion(logits, labels_dev)

            probs = torch.softmax(logits, dim=1)
            confs, preds = torch.max(probs, dim=1)

            total_loss += loss.item() * images.size(0)
            correct += (preds == labels_dev).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(confs.cpu().numpy())
            all_images.append(images.cpu())

    test_loss = total_loss / total
    test_acc = 100.0 * correct / total

    print(f"\nTest Loss    : {test_loss:.4f}")
    print(f"Test Accuracy: %{test_acc:.2f} ({correct}/{total})")

    return {
        "test_loss": round(test_loss, 6),
        "test_acc": round(test_acc, 4),
        "correct": correct,
        "total": total,
        "y_true": np.array(all_labels),
        "y_pred": np.array(all_preds),
        "confidences": np.array(all_probs),
        "images": torch.cat(all_images, dim=0),
    }


def save_training_curves(
    history: dict,
    output_path: str = "outputs/training_curves.png",
) -> None:
    """Eğitim kayıp ve doğruluk eğrilerini 300 DPI çözünürlükte kaydeder."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, history["train_loss"], marker="o", linewidth=2, color="#d62728")
    ax1.set_title("Eğitim Kaybı (Train Loss)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("CrossEntropy Loss")
    ax1.set_xticks(list(epochs))
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(epochs, history["train_acc"], marker="s", linewidth=2, color="#1f77b4")
    ax2.set_title("Eğitim Doğruluğu (Train Accuracy)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Doğruluk (%)")
    ax2.set_xticks(list(epochs))
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("MNIST YSA Eğitim Süreci", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Eğitim grafikleri kaydedildi: {output_path}")


def _denormalize(img_tensor: torch.Tensor) -> np.ndarray:
    img = img_tensor.squeeze(0).numpy() * MNIST_STD[0] + MNIST_MEAN[0]
    return np.clip(img, 0, 1)


def save_test_predictions(
    eval_results: dict,
    output_path: str = "outputs/test_predictions.png",
    num_samples: int = 5,
) -> None:
    """Test setinden 5 örnek görüntüyü gerçek, tahmin ve güven skoru ile kaydeder."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    total = len(eval_results["y_true"])
    indices = np.linspace(0, total - 1, num=num_samples, dtype=int)

    fig, axes = plt.subplots(1, num_samples, figsize=(13, 3.3))
    for ax, idx in zip(axes, indices):
        img = _denormalize(eval_results["images"][idx])
        true_lbl = int(eval_results["y_true"][idx])
        pred_lbl = int(eval_results["y_pred"][idx])
        conf = float(eval_results["confidences"][idx]) * 100.0
        is_correct = true_lbl == pred_lbl
        color = "green" if is_correct else "red"

        ax.imshow(img, cmap="gray")
        ax.set_title(
            f"Gerçek: {true_lbl} | Tahmin: {pred_lbl}\nGüven: %{conf:.2f}",
            fontsize=10,
            fontweight="bold",
            color=color,
        )
        ax.axis("off")

    plt.suptitle("Test Seti Örnek Tahminleri", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Test tahminleri görseli kaydedildi: {output_path}")


def save_misclassified_digits(
    eval_results: dict,
    output_path: str = "outputs/misclassified_digits.png",
    num_samples: int = 5,
) -> None:
    """Modelin test setinde yanlış tahmin ettiği rakamları güven skorlarıyla görselleştirir."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    wrong_indices = np.where(eval_results["y_true"] != eval_results["y_pred"])[0]
    if len(wrong_indices) == 0:
        print("Test setinde hiç yanlış tahmin bulunamadı!")
        return

    selected = wrong_indices[:num_samples]
    fig, axes = plt.subplots(1, len(selected), figsize=(13, 3.3))
    if len(selected) == 1:
        axes = [axes]

    for ax, idx in zip(axes, selected):
        img = _denormalize(eval_results["images"][idx])
        true_lbl = int(eval_results["y_true"][idx])
        pred_lbl = int(eval_results["y_pred"][idx])
        conf = float(eval_results["confidences"][idx]) * 100.0

        ax.imshow(img, cmap="gray")
        ax.set_title(
            f"Gerçek: {true_lbl} vs Tahmin: {pred_lbl}\nGüven: %{conf:.2f}",
            fontsize=10,
            fontweight="bold",
            color="red",
        )
        ax.axis("off")

    plt.suptitle("Yanlış Sınıflandırılan Test Örnekleri", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Hatalı tahmin analizi görseli kaydedildi: {output_path}")


def save_confusion_matrix(
    eval_results: dict,
    output_path: str = "outputs/confusion_matrix.png",
) -> np.ndarray:
    """Test seti için Confusion Matrix grafiğini 300 DPI olarak kaydeder."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(eval_results["y_true"], eval_results["y_pred"])

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(10),
        yticks=np.arange(10),
        xticklabels=range(10),
        yticklabels=range(10),
        title="MNIST Test Seti Hata Matrisi (Confusion Matrix)",
        xlabel="Tahmin Edilen Etiket",
        ylabel="Gerçek Etiket",
    )
    ax.title.set_fontsize(13)
    ax.title.set_fontweight("bold")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Hata matrisi kaydedildi: {output_path}")
    return cm


def save_classification_report(
    eval_results: dict,
    output_path: str = "outputs/classification_report.txt",
) -> str:
    """0-9 arası her rakam için Precision/Recall/F1 raporunu yazdırır ve kaydeder."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    report = classification_report(
        eval_results["y_true"],
        eval_results["y_pred"],
        digits=4,
    )

    print("\n" + "=" * 62)
    print("SINIF BAZLI PERFORMANS RAPORU (CLASSIFICATION REPORT)")
    print("=" * 62)
    print(report)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Sınıf bazlı rapor kaydedildi: {output_path}")
    return report


def save_results_json(
    model_summary: dict,
    history: dict,
    eval_results: dict,
    cm: np.ndarray,
    output_path: str = "outputs/results.json",
) -> dict:
    """Eğitim, test sonuçları, parametre özeti ve en çok karıştırılan çiftleri JSON olarak kaydeder."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    cm_off_diag = cm.copy()
    np.fill_diagonal(cm_off_diag, 0)
    flat_indices = np.argsort(cm_off_diag.ravel())[::-1][:5]
    top_confusions = []
    for flat_idx in flat_indices:
        r, c = divmod(int(flat_idx), cm.shape[1])
        count = int(cm_off_diag[r, c])
        if count > 0:
            top_confusions.append({"true": r, "predicted": c, "count": count})

    results = {
        "model": model_summary,
        "hyperparameters": {
            "optimizer": "Adam",
            "learning_rate": 0.001,
            "epochs": len(history["train_loss"]),
            "batch_size": 64,
            "loss_function": "CrossEntropyLoss",
            "seed": 42,
        },
        "training_history": history,
        "test_metrics": {
            "test_loss": eval_results["test_loss"],
            "test_accuracy": eval_results["test_acc"],
            "correct_predictions": eval_results["correct"],
            "total_samples": eval_results["total"],
        },
        "top_confusions": top_confusions,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Sonuçlar JSON olarak kaydedildi: {output_path}")
    return results
