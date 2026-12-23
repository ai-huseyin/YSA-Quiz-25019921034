import torch
import torch.nn as nn


class MNISTMLP(nn.Module):
    """MNIST el yazısı rakam tanıma için Çok Katmanlı Algılayıcı (MLP) modeli."""

    def __init__(self, dropout_rate: float = 0.2) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.network = nn.Sequential(
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Eğitim için ham skorları (logits) döndürür."""
        x = self.flatten(x)
        return self.network(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Softmax aktivasyonu uygulayarak sınıf olasılıklarını döndürür."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    def predict(self, x: torch.Tensor):
        """Tahmin edilen sınıf indeksini ve güven olasılıklarını döndürür."""
        probs = self.predict_proba(x)
        confidences, preds = torch.max(probs, dim=1)
        return preds, confidences


def get_model_summary(model: nn.Module) -> dict:
    """Model parametre sayılarını hesaplar ve terminale düzenli tablo olarak yazdırır."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\n" + "=" * 62)
    print("MODEL MİMARİSİ VE PARAMETRE ÖZETİ")
    print("=" * 62)
    print(f"{'Katman':<32} {'Parametre Sayısı':>18}")
    print("-" * 62)
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:
            params = sum(p.numel() for p in module.parameters())
            layer_desc = f"{name} ({module.__class__.__name__})"
            print(f"{layer_desc:<32} {params:>18,}")
    print("-" * 62)
    print(f"{'Toplam Parametre':<32} {total_params:>18,}")
    print(f"{'Eğitilebilir Parametre':<32} {trainable_params:>18,}")
    print("=" * 62 + "\n")

    return {
        "architecture": "Flatten(784) -> [256 -> 128 -> 64] (ReLU + BatchNorm1d + Dropout(0.2)) -> Linear(10)",
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
    }
