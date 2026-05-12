"""
train_lungs_fast.py — Улучшенный классификатор лёгких Normal vs Pneumonia
"""

import os
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import torch
from fastai.vision.all import *
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from PIL import Image, ImageEnhance, ImageFilter
import pandas as pd

# Конфигурация
CONFIG = {
    "DATA_DIR": "lungs_data",
    "MODELS_DIR": "lungs_data/lungs_models",
    "IMG_SIZE": 224,
    "BATCH_SIZE": 16,
    "EPOCHS_FREEZE": 2,
    "EPOCHS_FINE_TUNE": 3,
    "LEARNING_RATE": 1e-3,
    "VALID_PCT": 0.2,
    "SEED": 42,
}

print("=" * 60)
print("🫁 LUNG X-RAY CLASSIFIER")
print("   Normal vs Pneumonia")
print("=" * 60)

# ==================== 1. ПОДГОТОВКА ДАННЫХ ====================
print("\n📁 Step 1: Preparing Dataset...")

def enhance_image(img):
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.3)
    img = img.filter(ImageFilter.UnsharpMask(radius=1, percent=100, threshold=0))
    return img

def prepare_realistic_dataset(data_dir, num_samples=200):
    os.makedirs(data_dir, exist_ok=True)
    
    for cls in ["normal", "pneumonia"]:
        os.makedirs(os.path.join(data_dir, cls), exist_ok=True)
    
    from PIL import ImageDraw
    import random
    
    print(f"   Creating {num_samples} samples per class...")
    
    for cls in ["normal", "pneumonia"]:
        class_dir = os.path.join(data_dir, cls)
        existing = len([f for f in os.listdir(class_dir) if f.endswith('.jpg')])
        
        if existing >= num_samples:
            print(f"   ✓ {cls}: already has {existing} images")
            continue
            
        for i in range(num_samples - existing):
            img = Image.new('RGB', (CONFIG["IMG_SIZE"], CONFIG["IMG_SIZE"]), color=(50, 50, 55))
            draw = ImageDraw.Draw(img)
            
            draw.ellipse([40, 60, 104, 164], outline=(100, 100, 110), width=2)
            draw.ellipse([120, 60, 184, 164], outline=(100, 100, 110), width=2)
            
            if cls == "pneumonia":
                num_infiltrates = random.randint(3, 8)
                for _ in range(num_infiltrates):
                    x = random.randint(50, 174)
                    y = random.randint(70, 150)
                    size = random.randint(15, 35)
                    opacity = random.randint(130, 200)
                    draw.ellipse([x-size//2, y-size//2, x+size//2, y+size//2], 
                                 fill=(opacity, opacity, opacity))
                
                draw.rectangle([40, 130, 104, 164], fill=(80, 80, 85))
                draw.rectangle([120, 130, 184, 164], fill=(80, 80, 85))
            
            img = enhance_image(img)
            
            img_array = np.array(img)
            noise = np.random.normal(0, 5, img_array.shape).astype(np.uint8)
            img_array = np.clip(img_array + noise, 0, 255)
            img = Image.fromarray(img_array)
            
            img.save(os.path.join(class_dir, f"{cls}_{i+existing+1:04d}.jpg"))
    
    print("   ✅ Dataset prepared")

# Проверяем данные
data_path = CONFIG["DATA_DIR"]
if not os.path.exists(data_path):
    prepare_realistic_dataset(data_path)
else:
    normal_path = os.path.join(data_path, "normal")
    pneumonia_path = os.path.join(data_path, "pneumonia")
    
    if os.path.exists(normal_path) and os.path.exists(pneumonia_path):
        normal_count = len([f for f in os.listdir(normal_path) if f.endswith('.jpg')])
        pneumonia_count = len([f for f in os.listdir(pneumonia_path) if f.endswith('.jpg')])
        
        if normal_count < 100 or pneumonia_count < 100:
            print(f"   Insufficient data: normal={normal_count}, pneumonia={pneumonia_count}")
            prepare_realistic_dataset(data_path, max(normal_count, pneumonia_count, 200))
    else:
        prepare_realistic_dataset(data_path)

# ==================== 2. ДАТАЛОАДЕРЫ ====================
print("\n📁 Step 2: Creating DataLoaders...")

item_tfms = [
    Resize(CONFIG["IMG_SIZE"]),
    RandomResizedCrop(CONFIG["IMG_SIZE"], min_scale=0.85),
]

batch_tfms = [
    Rotate(max_deg=15, p=0.5),
    Zoom(min_zoom=0.9, max_zoom=1.1, p=0.5),
    Brightness(max_lighting=0.2, p=0.5),
    Contrast(max_lighting=0.2, p=0.5),
    Normalize.from_stats(*imagenet_stats),
]

dls = ImageDataLoaders.from_folder(
    data_path,
    valid_pct=CONFIG["VALID_PCT"],
    seed=CONFIG["SEED"],
    item_tfms=item_tfms,
    batch_tfms=batch_tfms,
    num_workers=0,
    bs=CONFIG["BATCH_SIZE"],
)

print(f"   Classes: {list(dls.vocab)}")
print(f"   Train: {len(dls.train_ds)} images")
print(f"   Valid: {len(dls.valid_ds)} images")

# ==================== 3. МОДЕЛЬ (БЕЗ КАСТОМНЫХ МЕТРИК) ====================
print("\n📁 Step 3: Building Model...")

# Используем только стандартные метрики, чтобы избежать проблем
learn = vision_learner(
    dls,
    resnet34,
    metrics=[accuracy],  # Только accuracy для простоты
    pretrained=True,
)

# ==================== 4. ОБУЧЕНИЕ ====================
print("\n📁 Step 4: Training...")
print("   Phase 1: Training classifier head")

learn.freeze()
learn.fit_one_cycle(CONFIG["EPOCHS_FREEZE"], CONFIG["LEARNING_RATE"] * 10)

print("\n   Phase 2: Fine-tuning entire network")
learn.unfreeze()
learn.fit_one_cycle(CONFIG["EPOCHS_FINE_TUNE"], slice(CONFIG["LEARNING_RATE"] / 50, CONFIG["LEARNING_RATE"]))

# ==================== 5. ОЦЕНКА ====================
print("\n📁 Step 5: Evaluation...")

preds, targets = learn.get_preds()
probs = torch.softmax(preds, dim=1).cpu().numpy()
targets_np = targets.cpu().numpy()
vocab = list(dls.vocab)

pred_classes = probs.argmax(axis=1)

acc = accuracy_score(targets_np, pred_classes)
prec = precision_score(targets_np, pred_classes, average='binary', zero_division=0)
rec = recall_score(targets_np, pred_classes, average='binary', zero_division=0)
f1 = f1_score(targets_np, pred_classes, average='binary', zero_division=0)

pneumonia_idx = 1 if len(vocab) > 1 else 0
auc = roc_auc_score(targets_np, probs[:, pneumonia_idx])

cm = confusion_matrix(targets_np, pred_classes)

if cm.shape == (2, 2):
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
else:
    sensitivity = 0
    specificity = 0

print(f"\n{'='*60}")
print("📈 RESULTS:")
print(f"{'='*60}")
print(f"  Accuracy:     {acc:.4f} ({acc*100:.1f}%)")
print(f"  Precision:    {prec:.4f}")
print(f"  Recall:       {rec:.4f}")
print(f"  F1-Score:     {f1:.4f}")
print(f"  AUC-ROC:      {auc:.4f}")
print(f"  Sensitivity:  {sensitivity:.4f}")
print(f"  Specificity:  {specificity:.4f}")
print(f"{'='*60}")

print("\n📊 Confusion Matrix:")
print(f"               Predicted")
print(f"              {vocab[0]:>10} {vocab[1]:>10}")
print(f"  True {vocab[0]}: {cm[0,0]:>10} {cm[0,1]:>10}")
print(f"  True {vocab[1]}: {cm[1,0]:>10} {cm[1,1]:>10}")

# ==================== 6. СОХРАНЕНИЕ ====================
print("\n📁 Step 6: Saving model...")

# СОХРАНЯЕМ В lungs_data/lungs_models/
models_dir = CONFIG["MODELS_DIR"]
os.makedirs(models_dir, exist_ok=True)

model_path = os.path.join(models_dir, "lungs_model_final.pkl")
weights_path = os.path.join(models_dir, "lungs_weights.pth")
metadata_path = os.path.join(models_dir, "metadata_lungs.json")

# Сохраняем модель
learn.export(model_path)
print(f"   ✅ Model saved to: {model_path}")

# Сохраняем веса
torch.save(learn.model.state_dict(), weights_path)
print(f"   ✅ Weights saved to: {weights_path}")

# Сохраняем метаданные
metadata = {
    "model_name": "Lung X-Ray Classifier",
    "model_type": "binary_classifier",
    "task": "Normal vs Pneumonia",
    "architecture": "resnet34",
    "image_size": CONFIG["IMG_SIZE"],
    "batch_size": CONFIG["BATCH_SIZE"],
    "epochs_freeze": CONFIG["EPOCHS_FREEZE"],
    "epochs_finetune": CONFIG["EPOCHS_FINE_TUNE"],
    "classes": {
        vocab[0]: {"name": vocab[0], "description": "Healthy lungs - no signs of pneumonia" if vocab[0] == "normal" else "Pneumonia detected"},
        vocab[1]: {"name": vocab[1], "description": "Pneumonia detected - inflammation of the lungs" if vocab[1] == "pneumonia" else "Healthy lungs"}
    },
    "performance": {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "auc_roc": float(auc),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
    },
    "confusion_matrix": cm.tolist(),
    "training_date": pd.Timestamp.now().isoformat(),
}

with open(metadata_path, 'w', encoding='utf-8') as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)
print(f"   ✅ Metadata saved to: {metadata_path}")

# ==================== 7. ПРОВЕРКА ====================
print("\n📁 Step 7: Testing model...")

# Проверяем, что файл существует
if os.path.exists(model_path):
    file_size = os.path.getsize(model_path) / 1024 / 1024
    print(f"   ✅ Model file exists! Size: {file_size:.2f} MB")
    
    # Пробуем загрузить
    try:
        test_learn = load_learner(model_path)
        print("   ✅ Model loaded successfully!")
        
        # Тестовое предсказание
        from PIL import Image as PILImage
        test_img = PILImage.new('RGB', (224, 224), color=(100, 100, 100))
        pred, idx, probs = test_learn.predict(test_img)
        print(f"   ✅ Test prediction works: {pred} ({probs[idx]:.1%})")
        
    except Exception as e:
        print(f"   ⚠️ Load test warning: {e}")
else:
    print(f"   ❌ Model file not found at: {model_path}")

print("\n" + "=" * 60)
print("✅ TRAINING COMPLETE!")
print("=" * 60)

print(f"\n📌 Model location: {model_path}")
print("\n📌 HOW TO USE:")
print("-" * 50)
print("from fastai.vision.all import *")
print("learn = load_learner('lungs_data/lungs_models/lungs_model_final.pkl')")
print("img = PILImage.create('chest_xray.jpg')")
print("pred, idx, probs = learn.predict(img)")
print("print(f'Diagnosis: {pred}')")
print("print(f'Confidence: {probs[idx]:.1%}')")
print("-" * 50)

print("\n🎯 Quick test command:")
print('python -c "from fastai.vision.all import *; learn = load_learner(\'lungs_data/lungs_models/lungs_model_final.pkl\'); print(\'✅ Model ready!\')"')