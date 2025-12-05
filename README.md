# 🍎 Fruit Classification Web App

Ứng dụng web phân loại trái cây tươi/hỏng sử dụng Deep Learning (MobileNetV2)

## 📊 Model Information

- **Accuracy**: 95.37%
- **Architecture**: MobileNetV2
- **Input**: 100×100×3 RGB images
- **Classes**: 6
  - 🍎 freshapples
  - 🍌 freshbanana
  - 🍊 freshoranges
  - 🤢 rottenapples
  - 🤢 rottenbanana
  - 🤢 rottenoranges

## 📁 Project Structure

```
Code/
├── app_fruit.py           # Main web application
├── templates/
│   └── fruit_app.html    # Web UI template
├── colab/                 # Model files
│   ├── best_model.h5
│   ├── class_names.json
│   └── config.json
└── requirements.txt       # Dependencies
```

## 🚀 Installation

### 1. Install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run the app:
```bash
python3 app_fruit.py
```

### 3. Open browser:
```
http://127.0.0.1:5000
```

## 💡 How to Use

1. Open the web app in your browser
2. **Drag & drop** an image of a fruit, or **click to select**
3. Click **"Dự đoán"** button
4. See the prediction result with confidence percentage
5. View detailed probabilities for all classes

## 🎯 Features

- ✅ Beautiful modern UI with gradient design
- ✅ Drag & drop image upload
- ✅ Real-time prediction
- ✅ Image preview before prediction
- ✅ Confidence score with visual bar chart
- ✅ Detailed probability breakdown
- ✅ Mobile-friendly responsive design
- ✅ Emoji indicators for fruit types

## 📦 Dependencies

- TensorFlow >= 2.15.0
- Flask >= 3.0.0
- Pillow >= 10.0.0
- NumPy >= 1.26.0

## 🔧 Troubleshooting

### Port already in use
```bash
# Change port in app_fruit.py, line 145:
app.run(debug=True, host='0.0.0.0', port=5001)
```

### Model loading error
The app uses architecture rebuild + weights loading for TensorFlow version compatibility.

### Missing template error
Ensure `templates/fruit_app.html` exists in the project directory.

## 📸 Screenshot

```
┌────────────────────────────────────────┐
│    🍎 Fruit Classification             │
│    Accuracy: 95.37% | Classes: 6       │
├────────────────────────────────────────┤
│                                        │
│           📤                           │
│      Kéo thả ảnh vào đây               │
│    hoặc click để chọn file             │
│                                        │
│        [    Dự đoán    ]              │
│                                        │
├────────────────────────────────────────┤
│      [  Preview Image  ]               │
│                                        │
│    🍎 ✨ freshapples                   │
│    Độ tin cậy: 100.00%                │
│                                        │
│    📊 Xác suất chi tiết:               │
│    freshapples  100.00% ████████████   │
│    rottenapples   0.00%                │
│    ...                                 │
└────────────────────────────────────────┘
```

## 🎓 Technical Details

**Model Training:**
- Platform: Google Colab
- GPU: T4/P100
- Training Time: ~15-25 minutes
- Dataset: Custom fruits dataset
- Epochs: 11 (early stopping)
- Batch Size: 128

**Architecture:**
- Base: MobileNetV2 (ImageNet pretrained)
- Fine-tuning: Top 20 layers unfrozen
- Dropout: 0.3, 0.2
- Dense layers: 256 → NUM_CLASSES
- Activation: ReLU → Softmax

## 📝 License

MIT License - Free to use!

## 👨‍💻 Author

Trained on Google Colab - November 2, 2025

---

**Happy Predicting! 🍎🍌🍊**
