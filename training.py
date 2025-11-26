import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
from datetime import datetime
import os
from matplotlib import pyplot as plt
import seaborn as sns
import json

def main ():
    device = torch.device("mps" if torch.backends.mps.is_built() else "cpu")
    print(f"Using device: {device}")

    start_time = datetime.now().strftime("%Y%m%d_%H%M")
    save_dir = os.path.join("experiments", f"experiment_{start_time}")
    os.makedirs(save_dir, exist_ok=True)

    print(f"Models will be saved in: {save_dir}")   

    data_dir = "Medical MNIST"
    batch_size = 16 #32
    num_classes = 6
    epochs = 10

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
    ])

    train_dataset =  datasets.ImageFolder(root=f"{data_dir}/training", transform=transform)
    test_dataset = datasets.ImageFolder(root=f"{data_dir}/testing", transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=4, shuffle=True)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, num_workers=4, shuffle=False)

    model = models.resnet18(weights="IMAGENET1K_V1")
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    history = {"train_loss": [],
               "accuracy": [],
               "confusion_matrix": []}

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
        history["train_loss"].append(avg_loss)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        torch.save(model.state_dict(), f"{save_dir}/resnet18_epoch{epoch+1}.pth")

    plt.title("Training Loss over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.plot(range(1, epochs+1), history["train_loss"], marker='o', color='red')
    plt.xticks(range(1, epochs+1))
    plt.grid(True)                 
    plt.show()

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
    history["accuracy"].append(accuracy)
    print(f"Test Accuracy: {accuracy:.4f}")

    cm = confusion_matrix(all_labels, all_preds)
    
    history["confusion_matrix"].append(cm.tolist())

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.show()

    with open(os.path.join(save_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=4)


if __name__ == "__main__":
    main()

"""with open("history.json", "r") as f:
    history_loaded = json.load(f)

cm_loaded = np.array(history_loaded["confusion_matrix"])
print(cm_loaded)"""