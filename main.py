import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix

device = torch.device("mps" if torch.backends.mps.is_built() else "cpu")
print(f"Using device: {device}")

data_dir = "Medical MNIST"
batch_size = 16 #32
num_classes = 6
epochs = 10

#Аугментации и загрузка данных
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
]) #224x224

train_dataset =  datasets.ImageFolder(root=f"{data_dir}/training", transform=transform)
test_dataset = datasets.ImageFolder(root=f"{data_dir}/testing", transform=transform)
train_size = len (train_dataset)
test_size  = len (test_dataset)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


#Модель
model = models.resnet18(weights="IMAGENET1K_V1")
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)


#Обучение
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
    
    avg_loss = running_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
    torch.save(model.state_dict(), f"resnet18_epoch{epoch+1}.pth")

#Оценка модели
model.eval()
correct = 0
total = 0
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        
        total += labels.size(0)
        correct += (preds == labels).sum().item()
        
        all_preds.extend(preds.cpu())
        all_labels.extend(labels.cpu())

accuracy = correct / total
print(f"Test Accuracy: {accuracy:.4f}")

#Матрица ошибок
cm = confusion_matrix(all_labels, all_preds)
print("Confusion matrix:")
print(cm)