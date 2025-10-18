import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from data_loader import load_data

(x_train,y_train),(x_test,y_test) = load_data()
y_true = np.argmax(y_test, axis=1)

# Load models
cnn = load_model("../models/custom_cnn.h5")
vgg = load_model("../models/vgg16_scratch.h5")
resnet = load_model("../models/resnet18_scratch.h5")
cnn.summary()
models = {"Custom CNN": cnn, "VGG16": vgg, "ResNet18": resnet}

predictions = {}
for name, model in models.items():
    y_pred = np.argmax(model.predict(x_test), axis=1)
    acc = accuracy_score(y_true, y_pred)
    print(f"\n{name} Accuracy: {acc:.4f}")
    print(classification_report(y_true, y_pred))
    
    # Save predictions for correlation matrix
    predictions[name] = y_pred

# Confusion Matrix (for one model, e.g. CNN)
cm = confusion_matrix(y_true, predictions["Custom CNN"])
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=False, cmap="Blues")
plt.title("Confusion Matrix - Custom CNN")
plt.show()

# Correlation Matrix between models
pred_matrix = np.array(list(predictions.values()))
corr = np.corrcoef(pred_matrix)
sns.heatmap(corr, annot=True, xticklabels=models.keys(), yticklabels=models.keys(), cmap="coolwarm")
plt.title("Correlation between Models' Predictions")
plt.show()

