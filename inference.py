import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt

def load_model(device: torch.device, model_path: str) -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 6)

    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)

    model.to(device)
    model.eval()
    return model

def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return tensor * std + mean

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
])

def preprocess_image(image_path, show=True):
    img = Image.open(image_path).convert("RGB")

    if show:
        plt.figure(figsize=(10,4))
        plt.subplot(1, 2, 1)
        plt.imshow(img)
        plt.title("Оригинальное изображение")
        plt.axis("off")

    img_tensor = transform(img)

    if show:
        img_denorm = denormalize(img_tensor).permute(1, 2, 0).clamp(0, 1).numpy()

        plt.subplot(1, 2, 2)
        plt.imshow(img_denorm)
        plt.title("Изображение после предобработки")
        plt.axis("off")
        plt.show()

    return img_tensor.unsqueeze(0)

#train_dataset = datasets.ImageFolder(root="Medical MNIST/training")
#print(train_dataset.class_to_idx)

device = torch.device("mps" if torch.backends.mps.is_built() else "cpu")
print(f"Using device: {device}")
model = load_model(device, "models/resnet18_medical_mnist2.pth")

image_path = "/Users/supremeintelligence/IT/CNN/inference_samples/004.jpg"
img_tensor = preprocess_image(image_path, show=True).to(device)

class_names_ru = {
    0: "КТ брюшной полости",
    1: "МРТ молочной железы",
    2: "Рентген грудной клетки",
    3: "КТ грудной клетки",
    4: "Рентген кисти",
    5: "КТ головы"
}

with torch.no_grad():
    output = model(img_tensor)
    print("Raw model output:", output)
    pred_class = output.argmax(dim=1).item()
    pred_class = class_names_ru[pred_class]
print("Predicted class:", pred_class)