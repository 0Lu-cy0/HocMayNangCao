# 🍎 HỆ THỐNG PHÂN LOẠI TRÁI CÂY

## ❌ VẤN ĐỀ HIỆN TẠI

**Tất cả các file model trong folder `kaggle/` KHÔNG THỂ LOAD được trên local environment!**

### Nguyên nhân:
- Model được save trên Kaggle với TensorFlow version cũ hơn
- Sử dụng các parameters deprecated: `batch_shape`, `axis=[3]` thay vì `axis=3`
- Serialization format không tương thích với TF 2.15/2.17 local

### Các file đã thử:
- ❌ `kaggle/best_model (1).h5` - Lỗi: `batch_shape` không được hỗ trợ
- ❌ `kaggle/best_model.keras` - Lỗi: `InputLayer` deserialize failed  
- ❌ `kaggle/best_model_savedmodel/` - Load được nhưng là `_UserObject`, không có method `predict()`

---

## ✅ GIẢI PHÁP

Bạn cần **VÀO LẠI KAGGLE NOTEBOOK** và **EXPORT LẠI MODEL** theo hướng dẫn dưới đây:

### Bước 1: Mở Kaggle Notebook

Truy cập notebook mà bạn đã train model

### Bước 2: Thêm cell mới và chạy code này

```python
# =====================================================
# EXPORT MODEL ĐÚNG FORMAT CHO TF 2.15
# =====================================================

import tensorflow as tf
import json
import os

print(f"TensorFlow version trên Kaggle: {tf.__version__}")

# 1. SAVE WEIGHTS ONLY (không save architecture)
print("\n💾 Saving weights only...")
model.save_weights('model_weights.h5')
print("✅ Saved: model_weights.h5")

# 2. SAVE MODEL CONFIG (architecture dạng JSON)
print("\n💾 Saving model config...")
model_config = model.to_json()
with open('model_config.json', 'w') as f:
    f.write(model_config)
print("✅ Saved: model_config.json")

# 3. EXPORT CLASS NAMES (ĐÚNG THỨ TỰ!)
print("\n💾 Exporting class names...")
class_indices = train_generator.class_indices  # Dict: {name: index}
class_names_ordered = [''] * len(class_indices)

for name, idx in class_indices.items():
    class_names_ordered[idx] = name

with open('class_names.json', 'w') as f:
    json.dump(class_names_ordered, f, indent=2)

print(f"✅ Saved: class_names.json ({len(class_names_ordered)} classes)")

# 4. EXPORT TRAINING INFO
print("\n💾 Saving training info...")
training_info = {
    'tensorflow_version': tf.__version__,
    'input_shape': list(model.input_shape),
    'output_shape': list(model.output_shape),
    'total_params': int(model.count_params()),
    'num_classes': len(class_names_ordered),
    'accuracy': float(history.history['accuracy'][-1]),
    'val_accuracy': float(history.history['val_accuracy'][-1]),
    'test_accuracy': 0.9832  # Điền accuracy bạn đạt được
}

with open('training_info.json', 'w') as f:
    json.dump(training_info, f, indent=2)

print("✅ Saved: training_info.json")

# 5. EXPORT MODEL SUMMARY
print("\n💾 Exporting model summary...")
with open('model_summary.txt', 'w') as f:
    model.summary(print_fn=lambda x: f.write(x + '\n'))
print("✅ Saved: model_summary.txt")

print("\n" + "="*60)
print("🎉 EXPORT HOÀN TẤT!")
print("="*60)
print("📦 Download các file sau về máy:")
print("   1. model_weights.h5")
print("   2. model_config.json")
print("   3. class_names.json")
print("   4. training_info.json")
print("   5. model_summary.txt")
print("\n💡 Copy các file này vào folder:")
print("   C:\\Users\\AMC\\Desktop\\Nam4\\HocMayNangCao\\Code\\kaggle\\")
print("="*60)
```

### Bước 3: Download files về máy

Sau khi chạy xong, download 5 files:
- `model_weights.h5` (~23MB)
- `model_config.json` (~200KB)
- `class_names.json` (vài KB)
- `training_info.json` (vài KB)
- `model_summary.txt` (vài KB)

### Bước 4: Copy vào folder kaggle/

```bash
# Windows
copy model_weights.h5 C:\Users\AMC\Desktop\Nam4\HocMayNangCao\Code\kaggle\
copy model_config.json C:\Users\AMC\Desktop\Nam4\HocMayNangCao\Code\kaggle\
copy class_names.json C:\Users\AMC\Desktop\Nam4\HocMayNangCao\Code\kaggle\
copy training_info.json C:\Users\AMC\Desktop\Nam4\HocMayNangCao\Code\kaggle\
```

### Bước 5: Chạy lại predict.py

```bash
cd C:\Users\AMC\Desktop\Nam4\HocMayNangCao\Code
python predict.py "đường_dẫn_ảnh.jpg"
```

---

## 📝 GHI CHÚ

### Tại sao không dùng file H5/Keras hiện tại?

Model được save trên Kaggle sử dụng:
- `InputLayer` với parameter `batch_shape` (deprecated trong Keras 2.15+)
- `BatchNormalization` với `axis=[3]` thay vì `axis=3` 
- Các layer configs không tương thích với TF 2.15 local

### Tại sao chỉ save weights?

- **Weights** (trọng số model) không đổi giữa các TF versions
- **Architecture** sẽ được rebuild lại trên local với TF 2.15
- Đảm bảo 100% tương thích

---

## 🚀 SAU KHI CÓ FILE MỚI

Script `predict.py` sẽ:
1. Rebuild model architecture từ `model_config.json`
2. Load weights từ `model_weights.h5`
3. Load class names từ `class_names.json`
4. Predict và hiển thị kết quả

**Hoặc bạn có thể train lại model trên local với TF 2.15!** 🔁

---

## ⚠️ LƯU Ý

Nếu không muốn export lại, bạn có thể:
1. **Train lại model hoàn toàn trên local** với TF 2.15
2. Hoặc **nâng cấp TF local lên version giống Kaggle** (nhưng đã thử nhiều versions rồi đều fail)

**Khuyến nghị: Export lại từ Kaggle là cách NHANH NHẤT và CHẮC CHẮN NHẤT!** ✅
