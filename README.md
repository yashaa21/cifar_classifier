# CIFAR-10 Image Classification (Custom CNN, VGG16, ResNet18)

This project performs **multi-class image classification** on the CIFAR-10 dataset using:
- A **Custom CNN** (Conv2D, BatchNorm, MaxPooling, Dropout, Dense)
- **VGG16 (scratch implementation)**
- **ResNet18 (scratch implementation)**

It also provides:
- Evaluation metrics (accuracy, classification report, confusion matrix)
- Correlation matrix between model predictions
- A **Streamlit frontend** to upload an image and compare predictions from all 3 models.

---

## 📂 Project Structure
cifar10-classifier/
│── data/ # (optional, CIFAR-10 auto-downloads)
│── models/ # saved models after training
│ ├── custom_cnn.h5
│ ├── vgg16_scratch.h5
│ └── resnet18_scratch.h5
│
│── notebooks/ # for experiments
│ └── training_notebook.ipynb
│
│── src/
│ ├── data_loader.py # CIFAR-10 loading & preprocessing
│ ├── custom_cnn.py # Custom CNN architecture
│ ├── vgg16.py # Manual VGG16 (simplified)
│ ├── resnet18.py # Manual ResNet18 (basic)
│ ├── train.py # Train all 3 models + save them
│ ├── evaluate.py # Evaluation metrics + correlation matrix
│
│── app.py # Streamlit frontend
│── requirements.txt
│── README.md


---

## ⚙️ Installation
1. Clone this repository  
   ```bash
   git clone https://github.com/your-username/cifar10-classifier.git
   cd cifar10-classifier
