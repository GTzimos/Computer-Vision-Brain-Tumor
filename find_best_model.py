"""CLI wrapper — delegates to src.brain_tumor.utils.find_best_model."""

from src.brain_tumor.utils import find_best_model

if __name__ == "__main__":
    best = find_best_model()
    if best is None:
        print("No trained models found.")
    else:
        print(f"Best model : {best['name']}")
        print(f"Weights    : {best['path']}")
        print(f"Epoch      : {best['epoch']}")
        print(f"Precision  : {best['precision']:.4f}")
        print(f"Recall     : {best['recall']:.4f}")
        print(f"mAP50      : {best['mAP50']:.4f}")
        print(f"mAP50-95   : {best['mAP50-95']:.4f}")
