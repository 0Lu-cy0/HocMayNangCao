# ========================================
# 🍎 FRUIT CLASSIFICATION - README
# ========================================

## 📊 Model Information

**Trained on:** Google Colab
**Test Accuracy:** 95.37%
**Architecture:** MobileNetV2
**Input Size:** 100×100
**Classes:** 6
- freshapples 🍎
- freshbanana 🍌
- freshoranges 🍊
- rottenapples 🤢
- rottenbanana 🤢
- rottenoranges 🤢

---

## 📁 Project Structure

```
Code/
├── colab/                      # Model files từ Colab
│   ├── best_model.h5          # Model chính (~23 MB)
│   ├── class_names.json       # Class names
│   └── config.json            # Training config
│
├── templates/                  # Web templates
│   └── fruit_app.html         # Web UI
│
├── predict_fruit.py           # CLI - Dự đoán 1 ảnh
├── predict_batch.py           # CLI - Dự đoán nhiều ảnh
├── app_fruit.py               # Web app (Flask)
└── README_FRUIT.md            # File này
```

---

## 🚀 Cách Sử Dụng

### 1️⃣ **CLI - Dự đoán 1 ảnh**

```bash
python predict_fruit.py <đường_dẫn_ảnh>
```

**Ví dụ:**
```bash
python predict_fruit.py test_images/apple.jpg
python predict_fruit.py test_images/banana_rotten.jpg
```

**Output:**
```
======================================================================
🖼️  Image: test_images/apple.jpg
======================================================================
🔮 Predicting...

======================================================================
🎯 PREDICTION RESULT
======================================================================
   Class: freshapples
   Confidence: 98.45%
======================================================================

📊 All Probabilities:
   freshapples          98.45% ████████████████████████████████████████████████
   rottenapples          1.32% ██
   freshbanana           0.12% █
   ...
```

---

### 2️⃣ **CLI - Dự đoán nhiều ảnh**

```bash
python predict_batch.py <folder_chứa_ảnh> [output_file]
```

**Ví dụ:**
```bash
python predict_batch.py test_images
python predict_batch.py test_images results.txt
```

**Output:**
```
📂 Found 15 images
======================================================================
✅ [1/15] apple1.jpg                  → freshapples         (98.5%)
✅ [2/15] banana_old.jpg              → rottenbanana        (95.2%)
⚠️  [3/15] orange.jpg                 → freshoranges        (72.3%)
...

💾 Saving results...
✅ Saved to: predictions.txt

======================================================================
📊 SUMMARY
======================================================================
   Total images: 15
   Processing time: 3.45s
   Average: 0.230s per image

📈 Class Distribution:
   freshapples          6 ( 40.0%) ████████████████████
   rottenbanana         4 ( 26.7%) █████████████
   freshoranges         3 ( 20.0%) ██████████
   ...

📊 Confidence Stats:
   Average: 89.34%
   Min: 72.30%
   Max: 99.87%
   High confidence (>80%): 12 images
```

---

### 3️⃣ **Web App - Giao diện đồ họa**

```bash
python app_fruit.py
```

**Sau đó mở trình duyệt:**
```
http://127.0.0.1:5000
```

**Features:**
- ✅ Kéo thả ảnh vào
- ✅ Preview ảnh trước khi predict
- ✅ Hiển thị kết quả với bar chart
- ✅ Show xác suất của tất cả classes
- ✅ Responsive design

**Screenshot:**
```
┌─────────────────────────────────────┐
│     🍎 Fruit Classification         │
│  Accuracy: 95.37% | Classes: 6      │
├─────────────────────────────────────┤
│                                     │
│         📤                          │
│    Kéo thả ảnh vào đây              │
│  hoặc click để chọn file            │
│                                     │
│      [    Dự đoán    ]             │
│                                     │
├─────────────────────────────────────┤
│   [  Preview Image  ]               │
│                                     │
│   🍎 freshapples                    │
│   Độ tin cậy: 98.45%               │
│                                     │
│   📊 Xác suất chi tiết:             │
│   freshapples  98.45% ██████████   │
│   rottenapples  1.32% █            │
│   ...                               │
└─────────────────────────────────────┘
```

---

## 📦 Dependencies

```bash
pip install tensorflow pillow flask numpy
```

Hoặc:

```bash
pip install -r requirements.txt
```

**requirements.txt:**
```
tensorflow>=2.15.0
Pillow>=10.0.0
flask>=3.0.0
numpy>=1.26.0
```

---

## 🎯 Use Cases

### 1. **Quality Control trong nông nghiệp**
```bash
# Quét toàn bộ ảnh trái cây
python predict_batch.py warehouse_photos/ quality_report.txt
```

### 2. **API cho Mobile App**
```python
# app_fruit.py đã có API endpoint
POST /predict
Content-Type: multipart/form-data
file: <image_file>

Response:
{
  "success": true,
  "prediction": "freshapples",
  "confidence": "98.45",
  "all_predictions": [...]
}
```

### 3. **Automation Script**
```python
import requests

files = {'file': open('apple.jpg', 'rb')}
response = requests.post('http://127.0.0.1:5000/predict', files=files)
result = response.json()
print(f"Prediction: {result['prediction']}")
```

---

## 🔧 Troubleshooting

### ❌ Lỗi: "No module named 'tensorflow'"
```bash
pip install tensorflow
```

### ❌ Lỗi: "Model file not found"
```bash
# Đảm bảo có folder colab/ với 3 files:
ls colab/
# best_model.h5
# class_names.json
# config.json
```

### ❌ Lỗi: "Cannot load model"
```bash
# Thử load lại model với compile=False
model = tf.keras.models.load_model('colab/best_model.h5', compile=False)
```

### ❌ Web app không chạy
```bash
pip install flask
# Đảm bảo có folder templates/
mkdir templates
```

---

## 📈 Performance

| Method | Speed | Use Case |
|--------|-------|----------|
| **CLI Single** | ~0.2s/image | Quick test |
| **CLI Batch** | ~0.23s/image | Mass processing |
| **Web App** | ~0.3s/image | Interactive testing |

**GPU:** Nếu có GPU, speed tăng 5-10x!

---

## 🎓 Model Details

```json
{
  "timestamp": "2025-11-02 15:10:00",
  "test_accuracy": 0.9537,
  "test_loss": 0.4539,
  "epochs": 11,
  "num_classes": 6,
  "img_size": 100,
  "batch_size": 128,
  "gpu_used": true,
  "platform": "Google Colab"
}
```

---

## 🚀 Next Steps

1. **Thêm classes**: Train thêm loại trái cây khác
2. **Mobile App**: Convert sang TFLite
3. **Real-time**: Webcam classification
4. **Deploy cloud**: Heroku, AWS, GCP
5. **Improve accuracy**: Data augmentation, ensemble models

---

## 📝 License

MIT License - Tự do sử dụng!

---

## 👨‍💻 Author

Trained on Google Colab
Test Accuracy: **95.37%**
Date: November 2, 2025

---

**Happy Predicting! 🍎🍌🍊**
