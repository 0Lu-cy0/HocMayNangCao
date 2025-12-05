# ========================================
# 🍎 FRUIT CLASSIFICATION - KAGGLE
# ✨ Optimized for Kaggle GPU (P100/T4)
# ========================================

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import json
import os
from datetime import datetime

print("="*70)
print("🍎 FRUIT CLASSIFICATION - KAGGLE")
print("="*70)
print(f"TensorFlow: {tf.__version__}")

# ========================================
# BƯỚC 1: CẤU HÌNH GPU
# ========================================

print("\n" + "="*70)
print("🎮 GPU CONFIGURATION")
print("="*70)

# Kiểm tra GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Bật memory growth
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        
        # Hiển thị thông tin GPU
        gpu_details = tf.config.experimental.get_device_details(gpus[0])
        print(f"✅ GPU ENABLED: {len(gpus)} GPU(s) detected")
        print(f"   Device: {gpus[0].name}")
        if 'device_name' in gpu_details:
            print(f"   Name: {gpu_details['device_name']}")
        
        # Enable mixed precision training
        policy = tf.keras.mixed_precision.Policy('mixed_float16')
        tf.keras.mixed_precision.set_global_policy(policy)
        print(f"✅ Mixed Precision: {policy.name}")
        print(f"⏱️  Training time: P100 ~15-20 phút | T4 ~20-30 phút")
        
    except RuntimeError as e:
        print(f"⚠️  GPU setup error: {e}")
else:
    print("❌ NO GPU DETECTED")
    print("\n🔧 BẬT GPU TRÊN KAGGLE:")
    print("   1. Click 'Accelerator' ở panel bên phải")
    print("   2. Chọn 'GPU P100' hoặc 'GPU T4'")
    print("   3. Click 'Save' và restart notebook")
    print("⏱️  CPU training: 2-3 giờ")

# Test GPU
with tf.device('/GPU:0' if gpus else '/CPU:0'):
    test = tf.matmul(tf.ones((2, 2)), tf.ones((2, 2)))
    print(f"✅ Test successful on {test.device}")

print("="*70)

# ========================================
# BƯỚC 2: DATASET SETUP
# ========================================

print("\n" + "="*70)
print("📦 DATASET SETUP")
print("="*70)

# Tìm dataset trong Kaggle Input
DATASET_NAME = 'moltean/fruits'  # Thay bằng dataset ID của bạn
DATASET_DIR = f'/kaggle/input/{DATASET_NAME}'

# Nếu không tìm thấy, thử tìm tự động
if not os.path.exists(DATASET_DIR):
    # Tìm tất cả input folders
    input_folders = [f for f in os.listdir('/kaggle/input') if os.path.isdir(f'/kaggle/input/{f}')]
    
    if input_folders:
        print(f"🔍 Found {len(input_folders)} input folder(s):")
        for folder in input_folders:
            print(f"   - {folder}")
        
        # Sử dụng folder đầu tiên
        DATASET_DIR = f'/kaggle/input/{input_folders[0]}'
        print(f"\n✅ Using: {DATASET_DIR}")
    else:
        print("\n❌ Không tìm thấy dataset!")
        print("\n💡 HƯỚNG DẪN THÊM DATASET:")
        print("   1. Click 'Add data' ở panel bên phải")
        print("   2. Tìm 'fruits' hoặc 'fruits-360'")
        print("   3. Click 'Add' và đợi load xong")
        print("   4. Chạy lại code")
        raise FileNotFoundError("Dataset not found!")

print(f"✅ Dataset: {DATASET_DIR}")

# Tìm thư mục train/test
train_dir = None
test_dir = None

# Thử các cấu trúc khác nhau
possible_structures = [
    ('Training', 'Test'),
    ('train', 'test'),
    ('fruits-360/Training', 'fruits-360/Test')
]

for train_name, test_name in possible_structures:
    train_path = os.path.join(DATASET_DIR, train_name)
    test_path = os.path.join(DATASET_DIR, test_name)
    
    if os.path.exists(train_path) and os.path.exists(test_path):
        train_dir = train_path
        test_dir = test_path
        break

if train_dir is None:
    print("\n❌ Không tìm thấy thư mục Training/Test!")
    print("\n📂 Cấu trúc dataset hiện tại:")
    for root, dirs, files in os.walk(DATASET_DIR):
        level = root.replace(DATASET_DIR, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f'{indent}{os.path.basename(root)}/')
        if level < 2:  # Chỉ show 2 levels
            subindent = ' ' * 2 * (level + 1)
            for file in files[:3]:
                print(f'{subindent}{file}')
    raise FileNotFoundError("Training/Test folders not found!")

print(f"✅ Train: {train_dir}")
print(f"✅ Test: {test_dir}")

# ========================================
# BƯỚC 3: HYPERPARAMETERS
# ========================================

IMG_SIZE = 100
BATCH_SIZE = 128 if gpus else 64
EPOCHS = 20
NUM_CLASSES = len(os.listdir(train_dir))

print("\n" + "="*70)
print("⚙️  CONFIG")
print("="*70)
print(f"Image: {IMG_SIZE}x{IMG_SIZE}")
print(f"Batch: {BATCH_SIZE}")
print(f"Epochs: {EPOCHS}")
print(f"Classes: {NUM_CLASSES}")
print("="*70)

# ========================================
# BƯỚC 4: DATA LOADING
# ========================================

print("\n📥 Loading data...")

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# Class names (ĐÚNG THỨ TỰ)
class_indices = train_generator.class_indices
class_names_ordered = [''] * len(class_indices)
for name, idx in class_indices.items():
    class_names_ordered[idx] = name

print(f"\n✅ Train: {train_generator.samples}")
print(f"✅ Val: {val_generator.samples}")
print(f"✅ Test: {test_generator.samples}")

# Save class names
with open('/kaggle/working/class_names.json', 'w', encoding='utf-8') as f:
    json.dump(class_names_ordered, f, indent=2, ensure_ascii=False)

print("✅ Saved: class_names.json")

# ========================================
# BƯỚC 5: VISUALIZE
# ========================================

print("\n🖼️  Sample images...")

fig, axes = plt.subplots(2, 5, figsize=(15, 6))
axes = axes.ravel()

sample_imgs, sample_labels = next(train_generator)

for i in range(10):
    axes[i].imshow(sample_imgs[i])
    label_idx = np.argmax(sample_labels[i])
    axes[i].set_title(class_names_ordered[label_idx], fontsize=10)
    axes[i].axis('off')

plt.tight_layout()
plt.savefig('/kaggle/working/samples.png', dpi=100, bbox_inches='tight')
plt.show()

# ========================================
# BƯỚC 6: BUILD MODEL
# ========================================

print("\n" + "="*70)
print("🏗️  BUILDING MODEL")
print("="*70)

with tf.device('/GPU:0' if gpus else '/CPU:0'):
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # Fine-tune: unfreeze top 20 layers
    base_model.trainable = True
    for layer in base_model.layers[:-20]:
        layer.trainable = False
    
    # Build model
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    
    # Mixed precision: output float32
    if gpus:
        outputs = layers.Dense(NUM_CLASSES, activation='softmax', dtype='float32')(x)
    else:
        outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = models.Model(inputs, outputs)

model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print(f"✅ Parameters: {model.count_params():,}")
model.summary()

# ========================================
# BƯỚC 7: CALLBACKS
# ========================================

callbacks = [
    ModelCheckpoint(
        filepath='/kaggle/working/best_model.keras',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),
    EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        verbose=1
    )
]

# ========================================
# BƯỚC 8: TRAINING
# ========================================

print("\n" + "="*70)
print("🚀 TRAINING START")
print("="*70)
if gpus:
    print("⏱️  ETA: 15-30 phút (Kaggle GPU)")
else:
    print("⏱️  ETA: 2-3 giờ (CPU)")
print("="*70)

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    callbacks=callbacks,
    verbose=1
)

print("\n✅ TRAINING DONE!")

# ========================================
# BƯỚC 9: EVALUATION
# ========================================

print("\n📊 Evaluating...")

best_model = keras.models.load_model('/kaggle/working/best_model.keras')
test_loss, test_acc = best_model.evaluate(test_generator)

print("\n" + "="*70)
print("📊 RESULTS")
print("="*70)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc*100:.2f}%")
print("="*70)

# ========================================
# BƯỚC 10: PLOT
# ========================================

print("\n🎨 Plotting...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['accuracy'], label='Train', linewidth=2)
axes[0].plot(history.history['val_accuracy'], label='Val', linewidth=2)
axes[0].set_title('Accuracy', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['loss'], label='Train', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Val', linewidth=2)
axes[1].set_title('Loss', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/kaggle/working/history.png', dpi=150, bbox_inches='tight')
plt.show()

# ========================================
# BƯỚC 11: EXPORT MODEL
# ========================================

print("\n" + "="*70)
print("💾 EXPORTING MODEL")
print("="*70)

# 1. H5 format (KHUYẾN NGHỊ cho deployment)
try:
    best_model.save('/kaggle/working/best_model.h5', save_format='h5')
    h5_size = os.path.getsize('/kaggle/working/best_model.h5') / (1024**2)
    print(f"✅ best_model.h5 ({h5_size:.1f} MB) ← DÙNG CÁI NÀY!")
except Exception as e:
    print(f"⚠️  H5 export: {e}")

# 2. SavedModel format
try:
    best_model.export('/kaggle/working/best_model_savedmodel')
    print("✅ best_model_savedmodel/ (folder)")
except:
    try:
        tf.saved_model.save(best_model, '/kaggle/working/best_model_savedmodel')
        print("✅ best_model_savedmodel/ (legacy)")
    except Exception as e:
        print(f"⚠️  SavedModel: {e}")

# 3. Export weights only (backup)
try:
    best_model.save_weights('/kaggle/working/model_weights.h5')
    print("✅ model_weights.h5 (weights only)")
except Exception as e:
    print(f"⚠️  Weights export: {e}")

# ========================================
# BƯỚC 12: SAVE CONFIG
# ========================================

config = {
    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'test_accuracy': float(test_acc),
    'test_loss': float(test_loss),
    'epochs': len(history.history['accuracy']),
    'num_classes': NUM_CLASSES,
    'img_size': IMG_SIZE,
    'batch_size': BATCH_SIZE,
    'gpu_used': len(gpus) > 0,
    'platform': 'Kaggle',
    'tensorflow_version': tf.__version__
}

with open('/kaggle/working/config.json', 'w') as f:
    json.dump(config, f, indent=2)

print("✅ config.json")

# ========================================
# BƯỚC 13: FINAL SUMMARY
# ========================================

print("\n" + "="*70)
print("🎉 HOÀN THÀNH!")
print("="*70)
print(f"\n📊 KẾT QUẢ:")
print(f"   Test Accuracy: {test_acc*100:.2f}%")
print(f"   Test Loss: {test_loss:.4f}")
print(f"   Epochs: {len(history.history['accuracy'])}")
print(f"   Classes: {NUM_CLASSES}")
print(f"   GPU: {'YES ✅' if gpus else 'NO (CPU)'}")

print("\n📥 FILES READY TO DOWNLOAD:")
print("   1️⃣  best_model.h5           (~23 MB) ← QUAN TRỌNG!")
print("   2️⃣  class_names.json        (class mapping)")
print("   3️⃣  config.json             (training info)")
print("   4️⃣  history.png             (training curves)")
print("   5️⃣  samples.png             (sample images)")

print("\n📂 CÁCH DOWNLOAD:")
print("   1. Click 'Output' tab ở panel bên phải ▶️")
print("   2. Tìm file cần download")
print("   3. Click icon download (⬇️)")

print("\n💡 DOWNLOAD NHANH (chạy cell mới):")
print("```python")
print("from IPython.display import FileLink")
print("FileLink('/kaggle/working/best_model.h5')")
print("FileLink('/kaggle/working/class_names.json')")
print("FileLink('/kaggle/working/config.json')")
print("```")

print("\n🚀 NEXT STEPS:")
print("   1. Download: best_model.h5, class_names.json, config.json")
print("   2. Copy vào: C:\\Users\\AMC\\Desktop\\Nam4\\HocMayNangCao\\Code\\kaggle\\")
print("   3. Test local: python predict.py <đường_dẫn_ảnh>")

print("\n" + "="*70)
print("✨ Model đã sẵn sàng để deploy!")
print("="*70)

# Optional: Show training history details
print("\n📈 TRAINING HISTORY:")
print(f"   Best Epoch: {np.argmax(history.history['val_accuracy']) + 1}")
print(f"   Best Val Acc: {max(history.history['val_accuracy'])*100:.2f}%")
print(f"   Final Train Acc: {history.history['accuracy'][-1]*100:.2f}%")
print(f"   Final Val Acc: {history.history['val_accuracy'][-1]*100:.2f}%")
