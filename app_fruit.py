#!/usr/bin/env python3
# ========================================
# 🍎 FRUIT WEB APP - Simple Flask App
# ========================================

from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import os
import io
import base64

# Tắt warning
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

app = Flask(__name__)

# ========================================
# LOAD MODEL
# ========================================

MODEL_DIR = 'colab'
MODEL_PATH = os.path.join(MODEL_DIR, 'best_model.h5')
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, 'class_names.json')
CONFIG_PATH = os.path.join(MODEL_DIR, 'config.json')

print("📥 Loading model...")

# Load config first
with open(CONFIG_PATH, 'r') as f:
    config = json.load(f)

with open(CLASS_NAMES_PATH, 'r', encoding='utf-8') as f:
    class_names = json.load(f)

IMG_SIZE = config['img_size']
NUM_CLASSES = config['num_classes']

# Rebuild architecture + load weights
print("🏗️  Rebuilding architecture...")
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models

def create_model():
    """
    Xây dựng mô hình CNN để phân loại 6 loại trái cây
    
    Kiến trúc:
    Input (100x100x3) → MobileNetV2 (Convolution + Pooling + ReLU) 
    → Global Pooling → Dense → Dropout → Softmax (6 classes)
    """
    
    # ===============================================
    # BƯỚC 1: BASE MODEL - MobileNetV2 (Transfer Learning)
    # ===============================================
    # MobileNetV2 đã được train trên ImageNet với hàng triệu ảnh
    # Đã học được các đặc trưng cơ bản: edges, colors, textures, shapes
    base_model = MobileNetV2(
        weights='imagenet',      # Sử dụng weights pretrained
        include_top=False,       # Bỏ classification head (thay bằng custom)
        input_shape=(IMG_SIZE, IMG_SIZE, 3)  # Input: 100x100x3 RGB
    )
    
    # ===============================================
    # BƯỚC 2: FINE-TUNING STRATEGY
    # ===============================================
    base_model.trainable = True  # Cho phép fine-tune
    
    # Freeze các layers đầu (đã học tốt features cơ bản)
    # Chỉ train top 20 layers (học features specific cho fruit quality)
    for layer in base_model.layers[:-20]:
        layer.trainable = False
    
    # ===============================================
    # BƯỚC 3: INPUT LAYER
    # ===============================================
    # Định nghĩa input shape: 100x100 pixels, 3 channels (RGB)
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    
    # ===============================================
    # BƯỚC 4: FEATURE EXTRACTION - MobileNetV2
    # ===============================================
    # Base model thực hiện:
    # 1. CONVOLUTION: Dùng filters nhỏ quét qua ảnh
    #    - Tầng đầu: Học edges, colors (đường viền, màu sắc)
    #    - Tầng giữa: Học patterns (đốm đen, texture, nhăn nheo)
    #    - Tầng sâu: Học high-level features (hình dạng, chất lượng)
    #
    # 2. RELU ACTIVATION: max(0, x)
    #    - Loại bỏ giá trị âm
    #    - Giúp mạng học nhanh, tránh vanishing gradient
    #    - Tạo non-linearity cho model
    #
    # 3. POOLING: Giảm kích thước feature maps
    #    - MaxPooling: Giữ giá trị cao nhất trong vùng
    #    - Giảm computational cost
    #    - Giữ lại features quan trọng
    #
    # 4. BATCH NORMALIZATION (trong MobileNetV2)
    #    - Chuẩn hóa activations
    #    - Training ổn định, converge nhanh hơn
    x = base_model(inputs, training=False)
    # Output: Feature maps shape (None, 4, 4, 1280)
    
    # ===============================================
    # BƯỚC 5: GLOBAL AVERAGE POOLING
    # ===============================================
    # Tương đương FLATTEN nhưng tốt hơn:
    # - Chuyển (4, 4, 1280) → (1280,)
    # - Average toàn bộ spatial dimensions
    # - Giảm overfitting (ít parameters hơn Dense)
    # - Output: Vector 1280 features đại diện cho toàn bộ ảnh
    x = layers.GlobalAveragePooling2D()(x)
    
    # ===============================================
    # BƯỚC 6: DROPOUT LAYER (Regularization #1)
    # ===============================================
    # Dropout 30%: Tắt ngẫu nhiên 30% neurons
    # Mục đích:
    # - Tránh OVERFITTING (model học thuộc lòng training data)
    # - Bắt buộc model học features robust hơn
    # - Model không phụ thuộc vào 1 neuron cụ thể
    x = layers.Dropout(0.3)(x)
    
    # ===============================================
    # BƯỚC 7: DENSE LAYER (Fully Connected)
    # ===============================================
    # 256 neurons với ReLU activation
    # Nhiệm vụ:
    # - Kết hợp 1280 features từ base model
    # - Học patterns phức tạp để phân biệt 6 classes
    # - Non-linear transformation
    x = layers.Dense(256, activation='relu')(x)
    # ReLU(x) = max(0, x): Loại âm, giữ dương
    
    # ===============================================
    # BƯỚC 8: DROPOUT LAYER (Regularization #2)
    # ===============================================
    # Dropout 20%: Thêm 1 lần nữa để chắc chắn tránh overfit
    x = layers.Dropout(0.2)(x)
    
    # ===============================================
    # BƯỚC 9: OUTPUT LAYER - SOFTMAX
    # ===============================================
    # Dense với NUM_CLASSES (6) neurons
    # Softmax activation: Chuyển scores → probabilities
    # 
    # Softmax(x_i) = exp(x_i) / Σ exp(x_j)
    # 
    # Input:  [3.2, 0.5, 0.1, 0.05, 0.02, 0.01]
    # Output: [0.95, 0.02, 0.01, 0.01, 0.005, 0.005]
    #          ↑
    #     freshapples (95% confidence)
    # 
    # Đặc điểm:
    # - Tổng probabilities = 1.0
    # - Mỗi giá trị trong [0, 1]
    # - Class có prob cao nhất = prediction
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    # ===============================================
    # BƯỚC 10: CREATE MODEL
    # ===============================================
    # Kết nối input → output thành complete model
    return models.Model(inputs, outputs)

# ===============================================
# KHỞI TẠO MODEL
# ===============================================
model = create_model()

# ===============================================
# LOAD PRETRAINED WEIGHTS
# ===============================================
# Load weights đã train từ Google Colab
# by_name=True: Match layers theo tên
# skip_mismatch=True: Bỏ qua layers không khớp
model.load_weights(MODEL_PATH, by_name=True, skip_mismatch=True)

# ===============================================
# COMPILE MODEL
# ===============================================
# Cấu hình training process:
# 
# 1. OPTIMIZER: Adam (Adaptive Moment Estimation)
#    - Adaptive learning rate
#    - Momentum + RMSprop
#    - Converge nhanh, stable
# 
# 2. LOSS: Categorical Cross-Entropy
#    - Dùng cho multi-class classification
#    - Loss = -Σ (y_true × log(y_pred))
#    - Loss càng thấp → Model càng tốt
# 
# 3. METRICS: Accuracy
#    - % dự đoán đúng
#    - Accuracy = Correct predictions / Total predictions
model.compile(
    optimizer='adam', 
    loss='categorical_crossentropy', 
    metrics=['accuracy']
)

print(f"✅ Model loaded! Accuracy: {config['test_accuracy']*100:.2f}%")

# ========================================
# ROUTES
# ========================================

@app.route('/')
def index():
    """Trang chủ"""
    return render_template('fruit_app.html', 
                         classes=class_names,
                         accuracy=f"{config['test_accuracy']*100:.2f}",
                         num_classes=config['num_classes'])

@app.route('/predict', methods=['POST'])
def predict():
    """API predict"""
    try:
        # Get image từ request
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Read và preprocess image
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        img_resized = img.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img_resized) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Predict
        predictions = model.predict(img_array, verbose=0)[0]
        
        # Prepare results
        results = []
        for i, prob in enumerate(predictions):
            results.append({
                'class': class_names[i],
                'probability': float(prob),
                'percentage': f"{prob*100:.2f}"
            })
        
        # Sort by probability
        results.sort(key=lambda x: x['probability'], reverse=True)
        
        # Get top prediction
        top_prediction = results[0]
        
        # Convert image to base64 for display
        img_buffer = io.BytesIO()
        img_resized.save(img_buffer, format='PNG')
        img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
        
        return jsonify({
            'success': True,
            'prediction': top_prediction['class'],
            'confidence': top_prediction['percentage'],
            'all_predictions': results,
            'image': f"data:image/png;base64,{img_base64}"
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ========================================
# MAIN
# ========================================

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🚀 Starting Fruit Classification Web App")
    print("="*70)
    print(f"📊 Model Accuracy: {config['test_accuracy']*100:.2f}%")
    print(f"📋 Classes: {', '.join(class_names)}")
    print("\n🌐 Open browser: http://127.0.0.1:5000")
    print("="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
