"""
train_skin_fast.py — Быстрое обучение классификатора кожи Melanoma vs Normal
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
#  CONFIGURATION (оптимизированная)
# ─────────────────────────────────────────────
CFG = {
    "MODELS_DIR":       "skin_models",
    "DATA_DIR":         "skin_data",
    "CLASSES":          ["melanoma", "normal"],
    "IMG_SIZE":         128,  # Уменьшил с 224 до 128 для скорости
    "BATCH_SIZE":       64,   # Увеличил для скорости
    "EPOCHS":           5,    # Меньше эпох для быстрого результата
    "FREEZE_EPOCHS":    1,
    "VALID_PCT":        0.2,
    "SEED":             42,
    "BASE_LR":          1e-3,
    "EXPORT_NAME":      "skin_model_fast.pkl",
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


# ─────────────────────────────────────────────
#  ДАТАЛОАДЕРЫ (оптимизированные)
# ─────────────────────────────────────────────
def create_dataloaders(data_dir):
    """Создание оптимизированных загрузчиков"""
    
    # Упрощённые аугментации для скорости
    item_tfms = [
        Resize(CFG["IMG_SIZE"]),
        RandomResizedCrop(CFG["IMG_SIZE"], min_scale=0.8),
    ]
    
    batch_tfms = [
        Dihedral(),  # Быстрые повороты (8 вариантов)
        Normalize.from_stats(*imagenet_stats),
    ]
    
    dls = ImageDataLoaders.from_folder(
        data_dir,
        valid_pct=CFG["VALID_PCT"],
        seed=CFG["SEED"],
        item_tfms=item_tfms,
        batch_tfms=batch_tfms,
        num_workers=4,  # Увеличил количество воркеров
        bs=CFG["BATCH_SIZE"],
    )
    
    print(f"\n📁 DataLoaders:")
    print(f"   Classes: {list(dls.vocab)}")
    print(f"   Train: {len(dls.train_ds)} images")
    print(f"   Valid: {len(dls.valid_ds)} images")
    print(f"   Batch size: {CFG['BATCH_SIZE']}")
    
    return dls


# ─────────────────────────────────────────────
#  ОБУЧЕНИЕ С ПРОГРЕСС-БАРОМ
# ─────────────────────────────────────────────
def train_model(dls, models_dir):
    """Обучение модели с отображением прогресса"""
    
    print("\n🚀 Building ResNet34 model...")
    ensure_dir(models_dir)
    
    # Используем меньшую модель для скорости
    learn = vision_learner(
        dls,
        resnet18,  # ResNet18 быстрее чем 34
        metrics=[accuracy, Precision(), Recall(), F1Score()],
        pretrained=True,
        path=Path(models_dir),
    )
    
    # Добавляем прогресс-бар
    from fastai.callback.progress import ProgressCallback
    
    print(f"\n📚 Training started...")
    print(f"   Total batches: {len(dls.train)}")
    print(f"   This may take 10-30 minutes depending on your GPU\n")
    
    # Phase 1: Frozen backbone
    print("Phase 1: Training classifier head")
    learn.freeze()
    learn.fit_one_cycle(
        CFG["FREEZE_EPOCHS"], 
        CFG["BASE_LR"] * 10,
        cbs=[ProgressCallback()]
    )
    
    # Phase 2: Fine-tuning
    print("\nPhase 2: Fine-tuning entire network")
    learn.unfreeze()
    learn.fit_one_cycle(
        CFG["EPOCHS"], 
        slice(CFG["BASE_LR"] / 50, CFG["BASE_LR"]),
        cbs=[ProgressCallback()]
    )
    
    return learn


# ─────────────────────────────────────────────
#  ВЫЧИСЛЕНИЕ МЕТРИК
# ─────────────────────────────────────────────
def calculate_metrics(learn, models_dir):
    """Быстрое вычисление метрик"""
    
    print("\n📊 Calculating metrics...")
    
    # Получаем предсказания
    preds, targets = learn.get_preds()
    probs = torch.softmax(preds, dim=1).cpu().numpy()
    targets_np = targets.cpu().numpy()
    vocab = list(learn.dls.vocab)
    
    pred_classes = probs.argmax(axis=1)
    
    # Основные метрики
    acc = (pred_classes == targets_np).mean()
    prec = precision_score(targets_np, pred_classes, average='binary')
    rec = recall_score(targets_np, pred_classes, average='binary')
    f1 = f1_score(targets_np, pred_classes, average='binary')
    
    # AUC
    melanoma_idx = 0  # melanoma первый класс
    auc = roc_auc_score(targets_np, probs[:, melanoma_idx])
    
    # Confusion Matrix
    cm = confusion_matrix(targets_np, pred_classes)
    
    # Вывод результатов
    print(f"\n{'='*50}")
    print("📈 RESULTS:")
    print(f"{'='*50}")
    print(f"  ✅ Accuracy:  {acc:.4f} ({acc*100:.1f}%)")
    print(f"  📊 Precision: {prec:.4f}")
    print(f"  🎯 Recall:    {rec:.4f}")
    print(f"  🏆 F1-Score:  {f1:.4f}")
    print(f"  📈 AUC-ROC:   {auc:.4f}")
    print(f"{'='*50}")
    
    print("\n📊 Confusion Matrix:")
    print(f"               Predicted")
    print(f"              {vocab[0]:>10} {vocab[1]:>10}")
    print(f"  True {vocab[0]}: {cm[0,0]:>10} {cm[0,1]:>10}")
    print(f"  True {vocab[1]}: {cm[1,0]:>10} {cm[1,1]:>10}")
    
    # Интерпретация
    sensitivity = cm[0,0] / (cm[0,0] + cm[0,1]) if (cm[0,0] + cm[0,1]) > 0 else 0
    specificity = cm[1,1] / (cm[1,0] + cm[1,1]) if (cm[1,0] + cm[1,1]) > 0 else 0
    
    print(f"\n📊 Clinical Metrics:")
    print(f"  Sensitivity (True Positive Rate): {sensitivity:.4f} ({sensitivity*100:.1f}%)")
    print(f"  Specificity (True Negative Rate): {specificity:.4f} ({specificity*100:.1f}%)")
    
    # Сохраняем confusion matrix
    _plot_confusion_matrix(cm, vocab, models_dir)
    
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "auc_roc": float(auc),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
    }


def _plot_confusion_matrix(cm, vocab, save_dir):
    """Быстрое сохранение confusion matrix"""
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap='RdYlGn')
    plt.colorbar(im, ax=ax)
    
    ax.set(xticks=range(len(vocab)), yticks=range(len(vocab)),
           xticklabels=vocab, yticklabels=vocab,
           xlabel='Predicted', ylabel='True',
           title=f'Confusion Matrix - Skin Cancer\nMelanoma vs Normal')
    
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm[i, j] / max(cm[i].sum(), 1) * 100
            ax.text(j, i, f"{cm[i, j]}\n({pct:.1f}%)",
                    ha='center', va='center', fontsize=12,
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix_skin.png"), dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Confusion matrix saved")


# ─────────────────────────────────────────────
#  СОХРАНЕНИЕ
# ─────────────────────────────────────────────
def save_model(learn, models_dir, metrics):
    """Сохранение модели"""
    export_path = os.path.join(models_dir, CFG["EXPORT_NAME"])
    learn.export(export_path)
    
    metadata = {
        "model_type": "skin_classifier_fast",
        "task": "Melanoma vs Normal (Binary)",
        "architecture": "resnet18",
        "image_size": CFG["IMG_SIZE"],
        "batch_size": CFG["BATCH_SIZE"],
        "epochs": CFG["EPOCHS"],
        "classes": list(learn.dls.vocab),
        "training_date": pd.Timestamp.now().isoformat(),
        "performance": metrics,
        "recommendation": {
            "melanoma_threshold": 0.5,
            "screening_note": "This is a screening tool only. Always confirm with a dermatologist."
        }
    }
    
    meta_path = os.path.join(models_dir, "metadata_skin_fast.json")
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 Model saved: {export_path}")
    print(f"💾 Metadata saved: {meta_path}")
    
    return metadata


# ─────────────────────────────────────────────
#  ПРЕДСКАЗАНИЕ
# ─────────────────────────────────────────────
def predict_skin(image_path, model_path=None):
    """Быстрое предсказание"""
    if model_path is None:
        model_path = os.path.join(CFG["MODELS_DIR"], CFG["EXPORT_NAME"])
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print("   Train first: python train_skin_fast.py")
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
        print("\n⚠️⚠️⚠️  HIGH RISK DETECTED!")
        print("   Immediate dermatologist consultation required!")
    else:
        print("\n✅ No melanoma detected.")
        print("   Regular skin checks recommended.")
    
    return {
        "class": str(pred),
        "confidence": float(probs[pred_idx]),
        "probabilities": {c: float(p) for c, p in zip(vocab, probs)},
    }


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict", type=str, help="Path to image")
    parser.add_argument("--check-data", action="store_true", help="Check dataset")
    args = parser.parse_args()
    
    if args.predict:
        predict_skin(args.predict)
        return
    
    print("=" * 60)
    print("🩻 SKIN CANCER CLASSIFIER (FAST)")
    print("   Melanoma vs Normal")
    print("=" * 60)
    
    # Проверяем наличие датасета
    data_dir = CFG["DATA_DIR"]
    if not os.path.exists(data_dir):
        print(f"\n❌ Dataset not found at {data_dir}")
        print("   Please make sure you have the HAM10000 dataset downloaded")
        return
    
    # Создаём даталоадеры
    print("\n📁 Step 1: Creating DataLoaders")
    dls = create_dataloaders(data_dir)
    
    # Обучаем модель
    print("\n📁 Step 2: Training model")
    models_dir = ensure_dir(CFG["MODELS_DIR"])
    learn = train_model(dls, models_dir)
    
    # Вычисляем метрики
    print("\n📁 Step 3: Calculating metrics")
    metrics = calculate_metrics(learn, models_dir)
    
    # Сохраняем
    print("\n📁 Step 4: Saving model")
    save_model(learn, models_dir, metrics)
    
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print("=" * 60)
    print(f"\n📌 Test with: python train_skin_fast.py --predict image.jpg")
    print("=" * 60)


if __name__ == '__main__':
    main()