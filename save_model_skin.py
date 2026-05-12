"""
Быстрое обучение и сохранение модели кожи Melanoma vs Normal
(всего 2 эпохи, 5-10 минут)
"""

import os
import json
import warnings
warnings.filterwarnings('ignore')

from fastai.vision.all import *
from sklearn.metrics import confusion_matrix, classification_report

# Конфигурация
DATA_DIR = "skin_data"
MODELS_DIR = "skin_models"
IMG_SIZE = 128
BATCH_SIZE = 64
EPOCHS = 2  # Всего 2 эпохи для скорости

print("=" * 60)
print("🩻 SKIN CANCER CLASSIFIER - QUICK TRAINING")
print("   Melanoma vs Normal")
print("=" * 60)

# 1. Создаём даталоадеры
print("\n📁 Step 1: Creating DataLoaders...")

dls = ImageDataLoaders.from_folder(
    DATA_DIR,
    valid_pct=0.2,
    seed=42,
    item_tfms=[Resize(IMG_SIZE)],
    batch_tfms=[
        *aug_transforms(mult=0.5, do_flip=True, max_rotate=180),
        Normalize.from_stats(*imagenet_stats),
    ],
    num_workers=0,
    bs=BATCH_SIZE,
)

print(f"   Classes: {list(dls.vocab)}")
print(f"   Train: {len(dls.train_ds)} images")
print(f"   Valid: {len(dls.valid_ds)} images")

# 2. Создаём модель
print("\n📁 Step 2: Building model (ResNet18)...")

learn = vision_learner(
    dls,
    resnet18,
    metrics=[accuracy, Precision(), Recall(), F1Score()],
    pretrained=True,
)

# 3. Обучаем
print("\n📁 Step 3: Training...")
print("   (This will take 5-10 minutes)")

learn.fine_tune(EPOCHS, base_lr=1e-3)

# 4. Оцениваем
print("\n📁 Step 4: Evaluation...")

preds, targets = learn.get_preds()
probs = torch.softmax(preds, dim=1).cpu().numpy()
targets_np = targets.cpu().numpy()
vocab = list(dls.vocab)

pred_classes = probs.argmax(axis=1)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

acc = accuracy_score(targets_np, pred_classes)
prec = precision_score(targets_np, pred_classes, average='binary')
rec = recall_score(targets_np, pred_classes, average='binary')
f1 = f1_score(targets_np, pred_classes, average='binary')

melanoma_idx = 0 if vocab[0] == "melanoma" else 1
auc = roc_auc_score(targets_np, probs[:, melanoma_idx])

cm = confusion_matrix(targets_np, pred_classes)

print(f"\n{'='*50}")
print("📈 RESULTS:")
print(f"{'='*50}")
print(f"  Accuracy:  {acc:.4f} ({acc*100:.1f}%)")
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

# 5. Сохраняем модель
print("\n📁 Step 5: Saving model...")

os.makedirs(MODELS_DIR, exist_ok=True)

# Сохраняем в разных форматах
model_path = os.path.join(MODELS_DIR, "skin_model_final.pkl")
learn.export(model_path)

# Сохраняем веса
weights_path = os.path.join(MODELS_DIR, "skin_weights.pth")
torch.save(learn.model.state_dict(), weights_path)

# Сохраняем метаданные
metadata = {
    "model": "skin_cancer_binary",
    "task": "Melanoma vs Normal",
    "architecture": "resnet18",
    "image_size": IMG_SIZE,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "classes": vocab,
    "performance": {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "auc_roc": float(auc),
    },
    "confusion_matrix": cm.tolist(),
}

metadata_path = os.path.join(MODELS_DIR, "metadata.json")
with open(metadata_path, 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"\n💾 Model saved: {model_path}")
print(f"💾 Weights saved: {weights_path}")
print(f"💾 Metadata saved: {metadata_path}")

# 6. Тестируем загрузку
print("\n📁 Step 6: Testing model loading...")

test_learn = load_learner(model_path)
print("   ✅ Model loaded successfully!")

print("\n" + "=" * 60)
print("✅ TRAINING COMPLETE!")
print("=" * 60)

# Показываем как использовать
print("\n📌 HOW TO USE:")
print("-" * 40)
print("from fastai.vision.all import *")
print("learn = load_learner('skin_models/skin_model_final.pkl')")
print("img = PILImage.create('your_image.jpg')")
print("pred, idx, probs = learn.predict(img)")
print(f"print(f'Result: {{pred}}')")
print("-" * 40)

print("\n🎯 Quick test command:")
print('python -c "from fastai.vision.all import *; learn = load_learner(\'skin_models/skin_model_final.pkl\'); print(\'✅ Model ready!\')"')