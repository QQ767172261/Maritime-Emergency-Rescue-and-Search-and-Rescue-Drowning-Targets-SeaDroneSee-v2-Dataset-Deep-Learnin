海上应急救援及搜救溺水目标SeaDroneSee v2数据集 深度学习框架YOLOV8模型训练无人机海上目标检测数据集 通过训练出的无人机海面目标检测数据集的权重推理检测游泳者救生设备和浮标船
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/eb1a4b6d38de45539494f0b85d23bc90.png)

@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e516d845b83f40c1a27dcdb3b13f7d7d.png)

*数据集描述：*
**无人机海上目标检测数据集，无人机航拍海面目标检测数据集
yolo模型可直接使用yolo训练
SeaDroneSee v2数据集 yolo格式
训练集：8930张
验证集：1547张
测试集：3750张
类别：['ignore', 'swimmer', 'boat', 'jetski', 'life_saving_appliances', 'buoy']**
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f08d1d790492423889e1c4fcf78fd457.png)


1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7463e86564784726be1b7092946e4e18.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/459e916cd8004a6eb13ea9db8971f03f.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8b8e67e9d85641a9a41d83924575c71c.png)
使用YOLOv8训练SeaDroneSee v2数据集，从环境配置开始，直到模型的训练、推理和评估。以下是详细的步骤指南。代码示例，仅供参考学习。

### 一、环境搭建

#### 1. 安装CUDA驱动
确保你的系统已经安装了支持CUDA的NVIDIA显卡驱动，并且可以通过运行`nvidia-smi`命令来检查是否正确安装。

#### 2. Anaconda安装与Python虚拟环境创建
如果你还没有Anaconda，请从[Anaconda官网](https://www.anaconda.com/products/distribution)下载并安装。然后，创建一个新的虚拟环境：

```bash
conda create -n sea_drone_detection python=3.9
conda activate sea_drone_detection
```

#### 3. 安装必要的依赖项
在激活的虚拟环境中安装YOLOv8和其他必要的库：

```bash
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python matplotlib numpy
```

### 二、数据集准备

确保数据集已按YOLO格式组织如下：

```
seadrone_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

**`data.yaml` 示例内容：**

```yaml
train: ./seadrone_dataset/images/train
val: ./seadrone_dataset/images/val
test: ./seadrone_dataset/images/test

nc: 6
names: ['ignore', 'swimmer', 'boat', 'jetski', 'life_saving_appliances', 'buoy']
```

### 三、模型训练

#### 1. 下载官方预训练模型

```bash
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt
```

#### 2. 开始训练（Python API）

```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8s.pt')

# 开始训练
results = model.train(
    data='seadrone_dataset/data.yaml',  # 数据集配置文件路径
    epochs=100,                          # 训练周期数
    imgsz=640,                           # 输入图像大小
    batch=16,                            # 每批次样本数量，根据GPU内存调整
    device=0,                            # 使用第0号GPU
    project='runs/sea_drone',            # 结果保存位置
    name='exp',                          # 实验名称
)
```

或使用命令行训练：

```bash
yolo task=detect mode=train model=yolov8s.pt data=seadrone_dataset/data.yaml epochs=100 imgsz=640 batch=16 device=0
```

### 四、推理代码

#### 单张图片推理示例：

```python
import cv2
from ultralytics import YOLO

def detect_image(model, img_path):
    results = model(img_path)  # 执行推理
    
    for r in results:
        im_array = r.plot()  # 绘制检测结果
        im = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR)
        cv2.imshow('Detection Result', im)
        cv2.waitKey(0)
    cv2.destroyAllWindows()

img_path = 'seadrone_dataset/images/test/sample.jpg'  # 示例图片路径
detect_image(model, img_path)
```

#### 视频流推理示例：

```python
cap = cv2.VideoCapture('video.mp4')  # 或者使用 cap = cv2.VideoCapture(0) 来打开摄像头

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    for r in results:
        im_array = r.plot()
        im = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR)
        cv2.imshow('Video Detection', im)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
```

### 五、评估代码

```python
from ultralytics import YOLO

model = YOLO('runs/sea_drone/exp/weights/best.pt')  # 根据实际情况加载最佳权重

metrics = model.val(data='seadrone_dataset/data.yaml')

print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
print("Precision:", metrics.box.precision)
print("Recall:", metrics.box.recall)
```

基于YOLOv8的无人机海面检测系统，使用Python结合Flask框架来创建Web应用。完整的示例代码，包括模型加载、图像和视频检测、摄像头实时检测等功能。仅供参考学习。

### 1. 安装必要的库

确保已经安装了所需的库：

```bash
pip install flask opencv-python ultralytics numpy
```

### 2. 创建项目结构

```
drone_detection/
├── app.py
├── static/
│   ├── css/
│   │   └── style.css
├── templates/
│   └── index.html
└── models/
    └── best.pt  # YOLOv8预训练模型权重文件
```

### 3. `app.py` - 主程序

```python
from flask import Flask, render_template, request, jsonify
import cv2
from ultralytics import YOLO
import numpy as np
import os

app = Flask(__name__)
model = None

def load_model():
    global model
    if model is None:
        model = YOLO('models/best.pt')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/load_weights', methods=['POST'])
def load_weights():
    load_model()
    return jsonify({'status': 'success'})

@app.route('/detect_image', methods=['POST'])
def detect_image():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    
    img_path = os.path.join('static', 'uploads', file.filename)
    file.save(img_path)
    
    load_model()
    results = model(img_path)
    
    for r in results:
        im_array = r.plot()  # 绘制检测结果
        im = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join('static', 'detections', file.filename), im)
    
    return jsonify({'status': 'success', 'original': file.filename, 'detected': file.filename})

@app.route('/detect_video', methods=['POST'])
def detect_video():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    
    video_path = os.path.join('static', 'uploads', file.filename)
    file.save(video_path)
    
    cap = cv2.VideoCapture(video_path)
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(os.path.join('static', 'detections', file.filename), fourcc, 20.0, (int(cap.get(3)), int(cap.get(4))))
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        results = model(frame)
        
        for r in results:
            im_array = r.plot()
            im = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR)
            out.write(im)
    
    cap.release()
    out.release()
    
    return jsonify({'status': 'success', 'original': file.filename, 'detected': file.filename})

@app.route('/open_camera', methods=['POST'])
def open_camera():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        results = model(frame)
        
        for r in results:
            im_array = r.plot()
            im = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR)
            cv2.imshow('Camera Detection', im)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    return jsonify({'status': 'success'})

if __name__ == '__main__':
    app.run(debug=True)
```

### 4. `templates/index.html` - 用户界面

```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>基于YOLOv8的无人机海面检测系统</title>
    <link rel="stylesheet" href="{{ url_for('static', filename='css/style.css') }}">
</head>
<body>
    <div class="container">
        <h1>基于YOLOv8的无人机海面检测系统</h1>
        <div class="control-panel">
            <h2>控制面板</h2>
            <button onclick="loadWeights()">加载权重</button>
            <button onclick="detectImage()">图像检测</button>
            <button onclick="detectVideo()">视频检测</button>
            <button onclick="openCamera()">打开摄像头</button>
            <button onclick="closeCamera()">关闭摄像头</button>
            <input type="number" id="iou" placeholder="IoU" value="0.45">
            <input type="number" id="confidence" placeholder="置信度" value="0.25">
            <input type="number" id="delay" placeholder="延时" value="1.00">
            <button onclick="takePhoto()">拍照</button>
            <button onclick="openLabelTool()">标注工具</button>
        </div>
        <div class="display-area">
            <h2>显示区域</h2>
            <div class="image-container">
                <img src="" alt="原始图像" id="original-image">
                <p>原始图像</p>
            </div>
            <div class="image-container">
                <img src="" alt="检测图像" id="detected-image">
                <p>检测图像</p>
            </div>
        </div>
        <div class="output-area">
            <h2>打印输出</h2>
            <pre id="print-output"></pre>
        </div>
        <div class="detection-output">
            <h2>检测输出</h2>
            <pre id="detection-output"></pre>
        </div>
    </div>

    <script>
        function loadWeights() {
            fetch('/load_weights', { method: 'POST' })
                .then(response => response.json())
                .then(data => console.log(data));
        }

        function detectImage() {
            const input = document.createElement('input');
            input.type = 'file';
            input.accept = 'image/*';
            input.onchange = async () => {
                const formData = new FormData();
                formData.append('file', input.files[0]);
                const response = await fetch('/detect_image', {
                    method: 'POST',
                    body: formData
                });
                const data = await response.json();
                document.getElementById('original-image').src = `/static/uploads/${data.original}`;
                document.getElementById('detected-image').src = `/static/detections/${data.detected}`;
            };
            input.click();
        }

        function detectVideo() {
            const input = document.createElement('input');
            input.type = 'file';
            input.accept = 'video/*';
            input.onchange = async () => {
                const formData = new FormData();
                formData.append('file', input.files[0]);
                const response = await fetch('/detect_video', {
                    method: 'POST',
                    body: formData
                });
                const data = await response.json();
                document.getElementById('original-image').src = `/static/uploads/${data.original}`;
                document.getElementById('detected-image').src = `/static/detections/${data.detected}`;
            };
            input.click();
        }

        function openCamera() {
            fetch('/open_camera', { method: 'POST' })
                .then(response => response.json())
                .then(data => console.log(data));
        }

        function closeCamera() {
            // 实现关闭摄像头逻辑
        }

        function takePhoto() {
            // 实现拍照逻辑
        }

        function openLabelTool() {
            // 实现打开标注工具逻辑
        }
    </script>
</body>
</html>
```

### 5. `static/css/style.css` - 样式表

```css
body {
    font-family: Arial, sans-serif;
}

.container {
    display: flex;
    flex-direction: column;
    align-items: center;
}

.control-panel, .display-area, .output-area, .detection-output {
    margin: 20px;
    padding: 20px;
    border: 1px solid #ccc;
    width: 80%;
}

.image-container {
    display: inline-block;
    margin: 10px;
}

.image-container img {
    max-width: 100%;
    height: auto;
}
```

### 运行项目

在终端中运行以下命令启动Flask应用：

```bash
python app.py
```

然后在浏览器中访问`http://127.0.0.1:5000/`即可看到基于YOLOv8的无人机海面检测系统的用户界面。
