import os
import shutil
import random

source_dir = "Medical MNIST"
train_dir  = os.path.join(source_dir, "training")
test_dir   = os.path.join(source_dir, "testing")

os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

for class_name in os.listdir(source_dir):
    class_path = os.path.join(source_dir, class_name)
    
    if not os.path.isdir(class_path) or class_name in ["training", "testing"]:
        continue
    
    images = [f for f in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, f))]
    random.shuffle(images)
    
    split_idx = int(0.8 * len(images))
    train_images = images[:split_idx]
    test_images  = images[split_idx:]
    
    os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
    os.makedirs(os.path.join(test_dir, class_name), exist_ok=True)
    
    for img in train_images:
        shutil.move(os.path.join(class_path, img), os.path.join(train_dir, class_name, img))
    for img in test_images:
        shutil.move(os.path.join(class_path, img), os.path.join(test_dir, class_name, img))
    
    # Если папка класса пустая, удаляем её
    if not os.listdir(class_path):
        os.rmdir(class_path)

print("Данные успешно разделены на training и testing!")