"""
train_skin.py — Бинарный классификатор кожи: Melanoma vs Normal
"""

import os
import json
import argparse
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from fastai.vision.all import *
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
CFG = {
    "MODELS_DIR":       "skin_models",
    "DATA_DIR":         "skin_data",
    "CLASSES":          ["melanoma", "normal"],
    "IMG_SIZE":         224,
    "BATCH_SIZE":       16,
    "EPOCHS":           8,
    "FREEZE_EPOCHS":    2,
    "VALID_PCT":        0.2,
    "SEED":             42,
    "BASE_LR":          1e-3,
    "EXPORT_NAME":      "skin_model.pkl",
}


# ─────────────────────────────────────────────
#  UTILITIES
# ─────────────────────────────────────────────
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def count_images(directory):
    if not os.path.exists(directory):
        return 0
    return sum(1 for f in os.listdir(directory)
               if f.lower().endswith(('.jpg', '.jpeg', '.png')))


def print_class_balance(data_dir):
    print("\n📊 Dataset balance:")
    totals = {}
    for cls in CFG["CLASSES"]:
        n = count_images(os.path.join(data_dir, cls))
        totals[cls] = n
    total = sum(totals.values()) if sum(totals.values()) > 0 else 1
    for cls, n in totals.items():
        pct = n / total * 100
        bar = "█" * int(pct / 2)
        print(f"  {cls:12}: {n:5} ({pct:5.1f}%) {bar}")
    return totals


# ─────────────────────────────────────────────
#  DATASET PREPARATION
# ─────────────────────────────────────────────
def prepare_dataset():
    data_dir = CFG["DATA_DIR"]
    ensure_dir(data_dir)
    
    for cls in CFG["CLASSES"]:
        ensure_dir(os.path.join(data_dir, cls))
    
    counts = {cls: count_images(os.path.join(data_dir, cls)) for cls in CFG["CLASSES"]}
    
    if all(c > 50 for c in counts.values()):
        print(f"✅ Dataset exists in {data_dir}")
        print_class_balance(data_dir)
        return counts
    
    print("📥 Creating sample dataset for testing...")
    _create_sample_dataset(data_dir)
    
    counts = {cls: count_images(os.path.join(data_dir, cls)) for cls in CFG["CLASSES"]}
    print_class_balance(data_dir)
    return counts


def _create_sample_dataset(data_dir):
    from PIL import Image, ImageDraw
    
    print("  Generating sample skin images...")
    
    for cls in CFG["CLASSES"]:
        class_dir = os.path.join(data_dir, cls)
        for i in range(100):
            if cls == "melanoma":
                img = Image.new('RGB', (224, 224), color=(80, 60, 50))
                draw = ImageDraw.Draw(img)
                draw.ellipse([70, 70, 154, 154], fill=(50, 30, 20))
            else:
                img = Image.new('RGB', (224, 224), color=(220, 190, 160))
            
            img.save(os.path.join(class_dir, f"{cls}_{i}.jpg"))
    
    print("  ✅ Sample dataset created (100 images per class)")


# ─────────────────────────────────────────────
#  DATALOADERS
# ─────────────────────────────────────────────
def create_dataloaders(data_dir):
    item_tfms = [Resize(CFG["IMG_SIZE"])]
    
    batch_tfms = [
        *aug_transforms(
            mult=0.5,
            do_flip=True,
            flip_vert=True,
            max_rotate=180.0,
            min_zoom=0.9,
            max_zoom=1.1,
        ),
        Normalize.from_stats(*imagenet_stats),
    ]
    
    dls = ImageDataLoaders.from_folder(
        data_dir,
        valid_pct=CFG["VALID_PCT"],
        seed=CFG["SEED"],
        item_tfms=item_tfms,
        batch_tfms=batch_tfms,
        num_workers=0,
        bs=CFG["BATCH_SIZE"],
    )
    
    print(f"\n📁 DataLoaders created:")
    print(f"   Classes: {list(dls.vocab)}")
    print(f"   Train: {len(dls.train_ds)} images")
    print(f"   Valid: {len(dls.valid_ds)} images")
    
    return dls


# ─────────────────────────────────────────────
#  MODEL TRAINING (без проблемных колбэков)
# ─────────────────────────────────────────────
def train_model(dls, models_dir, resume=False):
    print("\n🚀 Building model (ResNet34)...")
    
    ensure_dir(models_dir)
    
    learn = vision_learner(
        dls,
        resnet34,
        metrics=[accuracy, Precision(), Recall(), F1Score()],
        pretrained=True,
        path=Path(models_dir),
    )
    
    if not resume:
        print(f"\n📚 Phase 1: Freezing backbone ({CFG['FREEZE_EPOCHS']} epochs)")
        learn.freeze()
        learn.fit_one_cycle(CFG["FREEZE_EPOCHS"], CFG["BASE_LR"] * 10)
    
    print(f"\n📚 Phase 2: Fine-tuning ({CFG['EPOCHS']} epochs)")
    learn.unfreeze()
    learn.fit_one_cycle(CFG["EPOCHS"], slice(CFG["BASE_LR"] / 50, CFG["BASE_LR"]))
    
    return learn


# ─────────────────────────────────────────────
#  EVALUATION
# ─────────────────────────────────────────────
def evaluate_model(learn, models_dir):
    print("\n📊 Evaluating model...")
    
    preds, targets = learn.get_preds()
    probs = torch.softmax(preds, dim=1).cpu().numpy()
    targets_np = targets.cpu().numpy()
    vocab = list(learn.dls.vocab)
    
    pred_classes = probs.argmax(axis=1)
    
    acc = (pred_classes == targets_np).mean()
    prec = precision_score(targets_np, pred_classes, average='binary', zero_division=0)
    rec = recall_score(targets_np, pred_classes, average='binary', zero_division=0)
    f1 = f1_score(targets_np, pred_classes, average='binary', zero_division=0)
    
    melanoma_idx = 0 if vocab[0] == "melanoma" else 1
    try:
        auc = roc_auc_score(targets_np, probs[:, melanoma_idx])
    except:
        auc = 0.5
    
    cm = confusion_matrix(targets_np, pred_classes)
    
    print(f"\n{'='*50}")
    print("📈 RESULTS:")
    print(f"{'='*50}")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  AUC-ROC:   {auc:.4f}")
    print(f"{'='*50}")
    
    print("\n📊 Confusion Matrix:")
    print(f"               Predicted")
    print(f"              {vocab[0]:>10} {vocab[1]:>10}")
    print(f"  True {vocab[0]}: {cm[0,0]:>10} {cm[0,1]:>10}")
    print(f"  True {vocab[1]}: {cm[1,0]:>10} {cm[1,1]:>10}")
    
    # Сохраняем графики
    _plot_confusion_matrix(cm, vocab, models_dir)
    _plot_roc_curve(targets_np, probs[:, melanoma_idx], vocab, models_dir, auc)
    
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "auc_roc": float(auc),
    }


def _plot_confusion_matrix(cm, vocab, save_dir):
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap='Reds')
    plt.colorbar(im, ax=ax)
    
    ax.set(xticks=range(len(vocab)), yticks=range(len(vocab)),
           xticklabels=vocab, yticklabels=vocab,
           xlabel='Predicted', ylabel='True',
           title='Confusion Matrix - Skin (Melanoma vs Normal)')
    
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm[i, j] / max(cm[i].sum(), 1) * 100
            ax.text(j, i, f"{cm[i, j]}\n({pct:.1f}%)",
                    ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix_skin.png"), dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Confusion matrix saved")


def _plot_roc_curve(targets, probs, vocab, save_dir, auc):
    fig, ax = plt.subplots(figsize=(8, 6))
    
    try:
        fpr, tpr, _ = roc_curve(targets, probs)
        ax.plot(fpr, tpr, 'r-', linewidth=2, label=f'ROC (AUC = {auc:.3f})')
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    except:
        ax.text(0.5, 0.5, 'ROC unavailable', ha='center', va='center')
    
    ax.set(xlabel='False Positive Rate', ylabel='True Positive Rate',
           title='ROC Curve - Melanoma Detection', xlim=[0, 1], ylim=[0, 1])
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "roc_curve_skin.png"), dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  ✓ ROC curve saved")


# ─────────────────────────────────────────────
#  SAVE MODEL
# ─────────────────────────────────────────────
def save_model(learn, models_dir, metrics, class_counts):
    export_path = os.path.join(models_dir, CFG["EXPORT_NAME"])
    learn.export(export_path)
    
    metadata = {
        "model_type": "skin_classifier",
        "task": "Melanoma vs Normal",
        "architecture": "resnet34",
        "classes": list(learn.dls.vocab),
        "class_counts": class_counts,
        "image_size": CFG["IMG_SIZE"],
        "training_date": pd.Timestamp.now().isoformat(),
        "performance": metrics,
        "clinical_notes": {
            "warning": "Screening tool only. Always consult a dermatologist."
        }
    }
    
    meta_path = os.path.join(models_dir, "metadata_skin.json")
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 Model saved: {export_path}")
    print(f"💾 Metadata saved: {meta_path}")
    
    return metadata


# ─────────────────────────────────────────────
#  INFERENCE
# ─────────────────────────────────────────────
def predict_skin(image_path, model_path=None):
    if model_path is None:
        model_path = os.path.join(CFG["MODELS_DIR"], CFG["EXPORT_NAME"])
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print("   Train first: python train_skin.py")
        return None
    
    learn = load_learner(model_path)
    img = PILImage.create(image_path)
    pred, pred_idx, probs = learn.predict(img)
    
    vocab = list(learn.dls.vocab)
    
    print(f"\n{'='*50}")
    print(f"🖼️  Image: {os.path.basename(image_path)}")
    print(f"📋 Result: {pred.upper()}")
    print(f"📊 Confidence: {probs[pred_idx]:.1%}")
    print(f"{'='*50}")
    
    print("\n🎯 Probabilities:")
    for cls, p in zip(vocab, probs):
        bar = "█" * int(p * 30)
        arrow = " ←" if cls == pred else ""
        print(f"  {cls:12}: {p:.4f}  {bar}{arrow}")
    
    if pred == "melanoma":
        print("\n⚠️⚠️⚠️  ВНИМАНИЕ! Подозрение на меланому!")
        print("   НЕМЕДЛЕННАЯ КОНСУЛЬТАЦИЯ ДЕРМАТОЛОГА!")
    else:
        print("\n✅ Меланома не обнаружена.")
    
    return {
        "class": str(pred),
        "confidence": float(probs[pred_idx]),
        "probabilities": {c: float(p) for c, p in zip(vocab, probs)},
    }


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Skin Cancer: Melanoma vs Normal")
    parser.add_argument("--predict", type=str, help="Path to image")
    parser.add_argument("--resume", action="store_true", help="Resume training")
    parser.add_argument("--check-data", action="store_true", help="Check dataset")
    args = parser.parse_args()
    
    if args.predict:
        predict_skin(args.predict)
        return
    
    print("=" * 60)
    print("🩻 SKIN CANCER CLASSIFIER")
    print("   Melanoma vs Normal")
    print("=" * 60)
    
    print("\n📁 Step 1: Dataset")
    class_counts = prepare_dataset()
    
    if args.check_data:
        return
    
    print("\n📁 Step 2: DataLoaders")
    data_dir = CFG["DATA_DIR"]
    dls = create_dataloaders(data_dir)
    
    print("\n📁 Step 3: Training")
    models_dir = ensure_dir(CFG["MODELS_DIR"])
    learn = train_model(dls, models_dir, resume=args.resume)
    
    print("\n📁 Step 4: Evaluation")
    metrics = evaluate_model(learn, models_dir)
    
    print("\n📁 Step 5: Saving")
    save_model(learn, models_dir, metrics, class_counts)
    
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print("=" * 60)
    print(f"\n📌 Usage: python train_skin.py --predict lesion.jpg")
    print("=" * 60)


if __name__ == '__main__':
    main()