import numpy as np
import torch

from src.data_loader import get_data_loaders, save_sample_digits
from src.evaluate import (
    evaluate_model,
    save_classification_report,
    save_confusion_matrix,
    save_misclassified_digits,
    save_results_json,
    save_test_predictions,
    save_training_curves,
)
from src.model import MNISTMLP, get_model_summary
from src.train import train_model

SEED = 42


def main() -> None:
    """MNIST YSA eğitim, test ve görselleştirme pipeline'ını uçtan uca çalıştırır."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    train_loader, test_loader, train_dataset, _ = get_data_loaders(
        data_dir="data",
        batch_size=64,
    )
    save_sample_digits(train_dataset, output_path="outputs/sample_digits.png", num_samples=5)

    model = MNISTMLP(dropout_rate=0.2)
    model_summary = get_model_summary(model)

    model, history, device = train_model(
        model=model,
        train_loader=train_loader,
        epochs=5,
        lr=0.001,
        model_save_path="outputs/mnist_ysa_model.pth",
        seed=SEED,
    )

    eval_results = evaluate_model(model, test_loader, device)
    save_training_curves(history, output_path="outputs/training_curves.png")
    save_test_predictions(eval_results, output_path="outputs/test_predictions.png", num_samples=5)
    save_misclassified_digits(
        eval_results,
        output_path="outputs/misclassified_digits.png",
        num_samples=5,
    )
    cm = save_confusion_matrix(eval_results, output_path="outputs/confusion_matrix.png")
    save_classification_report(
        eval_results,
        output_path="outputs/classification_report.txt",
    )
    save_results_json(
        model_summary=model_summary,
        history=history,
        eval_results=eval_results,
        cm=cm,
        output_path="outputs/results.json",
    )

    print("\nTüm adımlar başarıyla tamamlandı!")


if __name__ == "__main__":
    main()
