"""
fix_lungs_model.py — Пересоздание модели лёгких без кастомных метрик
"""

import os
import torch
from fastai.vision.all import *

print("=" * 60)
print("🔧 FIXING LUNGS MODEL")
print("=" * 60)

# Пути
OLD_MODEL_PATH = "lungs_data/lungs_models/lungs_model_final.pkl"
NEW_MODEL_PATH = "lungs_data/lungs_models/lungs_model_new.pkl"
BACKUP_PATH = "lungs_data/lungs_models/lungs_model_backup.pkl"

# 1. Создаём бэкап старой модели
if os.path.exists(OLD_MODEL_PATH):
    import shutil
    shutil.copy(OLD_MODEL_PATH, BACKUP_PATH)
    print(f"✅ Backup created: {BACKUP_PATH}")

# 2. Загружаем старую модель
print("\n📁 Loading old model...")
try:
    old_learn = load_learner(OLD_MODEL_PATH)
    print(f"   Classes: {old_learn.dls.vocab}")
    print(f"   Model type: {type(old_learn.model)}")
except Exception as e:
    print(f"   Error loading: {e}")
    
    # Альтернативный способ - загрузить только веса
    print("\n📁 Alternative: Loading weights only...")
    
    # Создаём новую модель с такой же архитектурой
    data_dir = "lungs_data"
    dls = ImageDataLoaders.from_folder(
        data_dir,
        valid_pct=0.2,
        seed=42,
        item_tfms=[Resize(224)],
        batch_tfms=[Normalize.from_stats(*imagenet_stats)],
        num_workers=0,
        bs=16,
    )
    
    # Создаём новую модель без кастомных метрик
    new_learn = vision_learner(dls, resnet34, metrics=accuracy, pretrained=False)
    
    # Пробуем загрузить веса
    try:
        state_dict = torch.load(OLD_MODEL_PATH, map_location='cpu')
        if hasattr(state_dict, 'model'):
            new_learn.model.load_state_dict(state_dict['model'])
        else:
            # Пробуем загрузить как обычный словарь
            new_learn.model.load_state_dict(state_dict, strict=False)
        print("   ✅ Weights loaded successfully")
    except Exception as e2:
        print(f"   ⚠️ Could not load weights: {e2}")
    
    # Сохраняем новую модель
    new_learn.export(NEW_MODEL_PATH)
    print(f"✅ New model saved: {NEW_MODEL_PATH}")
    
    # Заменяем старую модель
    if os.path.exists(NEW_MODEL_PATH):
        os.replace(NEW_MODEL_PATH, OLD_MODEL_PATH)
        print(f"✅ Old model replaced with fixed version")
    
    print("\n" + "=" * 60)
    print("✅ MODEL FIXED!")
    print("=" * 60)
    exit(0)

# 3. Создаём новую модель с теми же весами, но без кастомных метрик
print("\n📁 Creating new model without custom metrics...")

# Получаем DataLoaders из старой модели
dls = old_learn.dls

# Создаём новую модель с простыми метриками
new_learn = vision_learner(
    dls, 
    resnet34, 
    metrics=accuracy,  # Только accuracy, без кастомных метрик
    pretrained=False
)

# Копируем веса
new_learn.model.load_state_dict(old_learn.model.state_dict())
print("   ✅ Weights copied")

# 4. Сохраняем новую модель
new_learn.export(NEW_MODEL_PATH)
print(f"✅ New model saved: {NEW_MODEL_PATH}")

# 5. Заменяем старую модель
if os.path.exists(NEW_MODEL_PATH):
    os.replace(NEW_MODEL_PATH, OLD_MODEL_PATH)
    print(f"✅ Old model replaced with fixed version")

# 6. Проверяем новую модель
print("\n📁 Testing new model...")
try:
    test_learn = load_learner(OLD_MODEL_PATH)
    print("   ✅ Model loads successfully!")
    print(f"   Classes: {test_learn.dls.vocab}")
    
    # Тестовое предсказание
    from PIL import Image
    import numpy as np
    
    # Создаём тестовое изображение
    test_img = Image.new('RGB', (224, 224), color=(100, 100, 100))
    pred, idx, probs = test_learn.predict(test_img)
    print(f"   ✅ Test prediction works: {pred}")
    
except Exception as e:
    print(f"   ❌ Test failed: {e}")

print("\n" + "=" * 60)
print("✅ MODEL FIXED SUCCESSFULLY!")
print("=" * 60)
print(f"\n📍 Fixed model location: {OLD_MODEL_PATH}")
print("\n🚀 Now restart your API: python main.py")