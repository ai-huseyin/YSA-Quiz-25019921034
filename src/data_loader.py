from pathlib import Path
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)


def get_data_loaders(
    data_dir: str = "data",
    batch_size: int = 64,
    num_workers: int = 0,
):
    """MNIST veri setini indirir, normalize eder ve DataLoader nesnelerini döndürür."""
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(MNIST_MEAN, MNIST_STD),
        ]
    )

    train_dataset = datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root=data_dir, train=False, download=True, transform=transform
    )

    print(f"Eğitim veri seti boyutu: {len(train_dataset)} örnek")
    print(f"Test veri seti boyutu  : {len(test_dataset)} örnek")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, test_loader, train_dataset, test_dataset


def save_sample_digits(
    dataset,
    output_path: str = "outputs/sample_digits.png",
    num_samples: int = 5,
) -> None:
    """Veri setinden örnek görüntüleri etiketleriyle birlikte 300 DPI olarak kaydeder."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, num_samples, figsize=(12, 3))
    indices = torch.linspace(0, len(dataset) - 1, steps=num_samples).long()

    for ax, idx in zip(axes, indices):
        image, label = dataset[int(idx)]
        img_np = image.squeeze(0).numpy() * MNIST_STD[0] + MNIST_MEAN[0]
        ax.imshow(img_np.clip(0, 1), cmap="gray")
        ax.set_title(f"Etiket: {label}", fontsize=11, fontweight="bold")
        ax.axis("off")

    plt.suptitle("MNIST Veri Setinden Örnek Rakamlar", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Örnek görüntüler kaydedildi: {output_path}")
