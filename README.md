# 🧠 Custom Image Classifier

A modern desktop image classification app built with:

- PyTorch
- Torchvision
- Tkinter
- PIL (Pillow)

This project allows you to:

✅ Create your own image classes  
✅ Train a custom classifier on your own datasets  
✅ Classify single images  
✅ Classify entire folders  
✅ Preview predictions in real time  
✅ Use transfer learning with ResNet-18  
✅ Train without needing huge datasets

---

# 📸 Preview

The application includes:

- Modern dark UI
- Real-time image preview
- Activity log
- Progress tracking
- ETA estimation
- Folder classification
- Custom class management

---

# ⚡ Features

## Transfer Learning

Uses a pretrained ResNet-18 model as a frozen feature extractor.

Only the final classification head is trained, making training:

- Fast
- Lightweight
- Efficient on CPU

---

## Custom Classes

You can create unlimited custom classes.

Examples:

- Cats
- Dogs
- Cars
- Flowers
- Anime characters
- Products
- Logos
- Food
- etc.

---

## Single Image Classification

Classify one image at a time with:

- Prediction label
- Confidence score
- Image preview

---

## Folder Classification

Automatically classify every image inside a folder.

Useful for:

- Sorting datasets
- Bulk testing
- Quick evaluation

---

# 📦 Requirements

Install dependencies:

```bash
pip install torch torchvision pillow
```

---

# 🗂 Project Structure

```text
project/
│
├── main.py
├── custom_head.pth
├── custom_classes.json
│
├── images/
│
└── custom_classes/
    ├── cats/
    ├── dogs/
    ├── cars/
    └── ...
```

---

# 📁 Important Files

## `main.py`

Main application.

Contains:

- GUI
- Training logic
- Classification system
- Model management

---

## `custom_head.pth`

Saved trained classifier head weights.

Automatically generated after training.

---

## `custom_classes.json`

Stores class names and indexes.

Example:

```json
{
  "cats": 0,
  "dogs": 1,
  "cars": 2
}
```

---

## `custom_classes/`

Contains training datasets.

Each class gets its own folder.

Example:

```text
custom_classes/
    cats/
    dogs/
```

---

# 🧠 How It Works

---

## Step 1 — Feature Extraction

The app loads:

```python
models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
```

ResNet-18 is pretrained on ImageNet.

The final layer is removed:

```python
self.backbone.fc = nn.Identity()
```

This converts the network into a feature extractor.

---

## Step 2 — Custom Head

A new classifier head is created:

```python
nn.Linear(feature_dim, num_classes)
```

This layer learns YOUR custom classes.

---

## Step 3 — Training

Training uses:

- CrossEntropyLoss
- Adam optimizer
- Data augmentation

Augmentations include:

- Random crop
- Horizontal flip
- Color jitter

---

## Step 4 — Prediction

The image is:

1. Preprocessed
2. Passed through ResNet
3. Passed into custom head
4. Softmax probabilities are computed
5. Best class is returned

---

# 🚀 Getting Started

---

# 1. Create Dataset Folders

Inside `custom_classes/` create folders:

```text
custom_classes/
    cats/
    dogs/
```

Add training images to each folder.

Recommended:

- 20+ images minimum per class
- 100+ for better accuracy

---

# 2. Run the App

```bash
python main.py
```

---

# 3. Add Classes

Inside the GUI:

1. Click `+ Add Class`
2. Enter class name
3. Select training image folder

The app copies images automatically.

---

# 4. Train Model

Press:

```text
Train
```

Training progress appears in:

- Progress bar
- Activity log

---

# 5. Classify Images

## Single Image

1. Browse image
2. Click `Classify`

---

## Entire Folder

1. Choose folder
2. Click `Classify Folder`

---

# 🧪 Supported Image Formats

Supported extensions:

```python
.jpg
.jpeg
.png
.bmp
.gif
.avif
.webp
```

---

# 🏋️ Training Details

Default settings:

```python
EPOCHS = 30
LR = 0.01
```

---

## Changing Epochs

Modify:

```python
EPOCHS = 30
```

Higher values:

- More learning
- Better accuracy
- Slower training

---

## Changing Learning Rate

Modify:

```python
LR = 0.01
```

Lower values:

- More stable
- Slower learning

Higher values:

- Faster learning
- Less stable

---

# 🖼 Image Preprocessing

Images are resized to:

```python
224x224
```

Normalization values:

```python
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
```

These match ImageNet preprocessing.

---

# 🧹 Data Augmentation

Training uses augmentation:

```python
RandomCrop
RandomHorizontalFlip
ColorJitter
```

This improves generalization.

---

# 💾 Saving & Loading

The app automatically saves:

- Classes
- Trained weights

No retraining required after restart.

---

# 🔥 Example Workflow

---

## Example: Cats vs Dogs

### Create classes:

```text
cats
dogs
```

### Add images:

```text
custom_classes/cats/
custom_classes/dogs/
```

### Train

Click:

```text
Train
```

### Predict

Upload image:

```text
mycat.jpg
```

Output:

```text
Prediction: cats (98.3%)
```

---

# 📈 Improving Accuracy

## Use More Images

Best improvement method.

---

## Balance Classes

Avoid:

```text
cats = 1000 images
dogs = 20 images
```

Try balanced datasets.

---

## Use Clear Images

Avoid:

- Blurry images
- Tiny images
- Heavy compression

---

## Increase Epochs

Try:

```python
EPOCHS = 50
```

or:

```python
EPOCHS = 100
```

---

# ⚠️ Limitations

## Not Good For:

- Huge datasets
- Production AI systems
- Fine-grained classification
- Real-time video detection

---

## Best For:

- Personal projects
- Small datasets
- Learning AI
- Dataset sorting
- Quick prototypes

---

# 🧠 Why Transfer Learning?

Training CNNs from scratch requires:

- Massive datasets
- GPUs
- Long training times

Transfer learning solves this by using pretrained features.

Benefits:

✅ Fast training  
✅ CPU friendly  
✅ High accuracy with small datasets  
✅ Easy to use

---

# 🖥 UI Overview

---

## Left Panel

### Preview
Displays current image.

### Activity Log
Shows:

- Training progress
- Predictions
- Errors
- Status messages

---

## Right Panel

### Single Image Classification
Classify one image.

### Folder Classification
Bulk classification.

### Training Panel
Manage classes and training.

---

# 🛠 Possible Future Improvements

Ideas for upgrades:

- Drag & drop support
- GPU acceleration
- Confusion matrix
- Dataset statistics
- Auto-save predictions
- Export CSV
- Webcam support
- ONNX export
- Top-5 predictions
- MobileNet support
- EfficientNet support
- Training validation split
- Accuracy graphs

---

# 🐍 Python Version

Recommended:

```text
Python 3.10+
```

---

# 🧯 Troubleshooting

---

## Torch Not Installed

Error:

```text
ModuleNotFoundError: torch
```

Fix:

```bash
pip install torch torchvision
```

---

## PIL Missing

Error:

```text
ModuleNotFoundError: PIL
```

Fix:

```bash
pip install pillow
```

---

## Training Doesn't Start

Possible causes:

- Less than 2 classes
- Empty class folders
- Invalid images

---

## Poor Predictions

Try:

- More images
- Better image quality
- More epochs
- Balanced datasets

---

# 📚 Technical Overview

---

## Backbone

```python
ResNet-18
```

---

## Optimizer

```python
Adam
```

---

## Loss Function

```python
CrossEntropyLoss
```

---

## Frameworks

- PyTorch
- Torchvision
- Tkinter
- Pillow

---

# 📄 License

This project is open-source.

Modify and use freely.

---

# ❤️ Credits

Built using:

- PyTorch
- Torchvision
- PIL
- Tkinter

Special thanks to the open-source ML community.

---

# 🎯 Summary

This project is a lightweight but powerful custom image classifier with a polished GUI and transfer learning support.

It is ideal for:

- Beginners learning AI
- Small image datasets
- Personal ML tools
- Rapid experimentation

Enjoy building your own classifiers 🚀

<img width="1079" height="821" alt="image" src="https://github.com/user-attachments/assets/34296946-8a39-4968-98d8-44915f990f61" />

