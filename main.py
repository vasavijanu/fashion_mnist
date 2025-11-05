import torch
import torch.nn as nn
import torch.optim as optim
import os

from utils.data_loader import get_data_loaders
from utils.train import train_model
from utils.evaluate import evaluate_model, plot_confusion_matrix
from models.ann_model import ANN
from models.cnn_model import CNN

# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 10
SAVE_DIR = "results/models"

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs("results/confusion_matrices", exist_ok=True)

print(f"  Using device: {DEVICE}")
print("="*60)

# 1 Load Data
print("\ Loading Fashion-MNIST dataset...")
train_loader, val_loader, test_loader = get_data_loaders(batch_size=BATCH_SIZE)
print(" Data loaded successfully.\n")

# 2 Initialize Models
print("🔧 Initializing models...")
ann_model = ANN().to(DEVICE)
cnn_model = CNN().to(DEVICE)

criterion = nn.CrossEntropyLoss()
ann_optimizer = optim.Adam(ann_model.parameters(), lr=LEARNING_RATE)
cnn_optimizer = optim.Adam(cnn_model.parameters(), lr=LEARNING_RATE)

print(f"ANN Parameters: {sum(p.numel() for p in ann_model.parameters()):,}")
print(f"CNN Parameters: {sum(p.numel() for p in cnn_model.parameters()):,}")
print("="*60)

# 3 Train ANN Model
print("\n Training ANN model...")
train_model(ann_model, train_loader, val_loader, criterion, ann_optimizer, EPOCHS, DEVICE)
torch.save(ann_model.state_dict(), os.path.join(SAVE_DIR, "ann_model.pth"))
print(" ANN training complete.\n")
print("="*60)

# 4Train CNN Model
print("\n Training CNN model...")
train_model(cnn_model, train_loader, val_loader, criterion, cnn_optimizer, EPOCHS, DEVICE)
torch.save(cnn_model.state_dict(), os.path.join(SAVE_DIR, "cnn_model.pth"))
print(" CNN training complete.\n")
print("="*60)

# 5 Evaluate Models
print("\n Evaluating models on test data...\n")
ann_acc, ann_cm = evaluate_model(ann_model, test_loader, DEVICE)
cnn_acc, cnn_cm = evaluate_model(cnn_model, test_loader, DEVICE)

print("\n" + "="*60)
print("FINAL RESULTS")
print("="*60)
print(f" ANN Test Accuracy: {ann_acc:.2f}%")
print(f"CNN Test Accuracy: {cnn_acc:.2f}%")
print(f"CNN Improvement: +{cnn_acc - ann_acc:.2f}%")
print("="*60)

# Save confusion matrices
plot_confusion_matrix(ann_cm, "ANN", "results/confusion_matrices/ann_confusion.png")
plot_confusion_matrix(cnn_cm, "CNN", "results/confusion_matrices/cnn_confusion.png")

print("\n All done! Results saved in 'results/' directory.")