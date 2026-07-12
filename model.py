import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from PIL import Image
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Labels mapping (alphabetical sort of folder names)
EMOTIONS = ['anger', 'contempt', 'disgust', 'fear', 'happy', 'sadness', 'surprise']
EMOTION_LABELS = {
    'anger': 'Angry',
    'contempt': 'Contempt',
    'disgust': 'Disgust',
    'fear': 'Fear',
    'happy': 'Happy',
    'sadness': 'Sad',
    'surprise': 'Surprise'
}

class EmotionDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        image = Image.open(img_path).convert('RGB')  # EfficientNet expects RGB
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def get_data_loaders(dataset_dir='dataset', batch_size=32, val_split=0.2):
    # Collect all image paths and labels
    file_paths = []
    labels = []
    
    for label_idx, emotion in enumerate(EMOTIONS):
        emotion_dir = os.path.join(dataset_dir, emotion)
        if not os.path.isdir(emotion_dir):
            continue
        for fname in os.listdir(emotion_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                file_paths.append(os.path.join(emotion_dir, fname))
                labels.append(label_idx)
                
    if len(file_paths) == 0:
        raise ValueError(f"No images found in dataset directory '{dataset_dir}'.")
        
    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    # To split correctly, we will create a base list of indices and split
    num_samples = len(file_paths)
    indices = np.arange(num_samples)
    np.random.seed(42)
    np.random.shuffle(indices)
    
    val_size = int(num_samples * val_split)
    train_indices = indices[val_size:]
    val_indices = indices[:val_size]
    
    train_paths = [file_paths[i] for i in train_indices]
    train_labels = [labels[i] for i in train_indices]
    
    val_paths = [file_paths[i] for i in val_indices]
    val_labels = [labels[i] for i in val_indices]
    
    train_dataset = EmotionDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = EmotionDataset(val_paths, val_labels, transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader, len(train_dataset), len(val_dataset)

class EmotionEfficientNet(nn.Module):
    def __init__(self, num_classes=7):
        super(EmotionEfficientNet, self).__init__()
        # Load EfficientNet-B0 with pre-trained weights
        try:
            weights = models.EfficientNet_B0_Weights.DEFAULT
            self.base_model = models.efficientnet_b0(weights=weights)
        except AttributeError:
            self.base_model = models.efficientnet_b0(pretrained=True)
            
        # Unfreeze the base model for full fine-tuning
        for param in self.base_model.parameters():
            param.requires_grad = True
            
        # Replace classifier head
        # EfficientNet-B0 classifier is: Sequential(Dropout, Linear)
        in_features = self.base_model.classifier[1].in_features
        self.base_model.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        return self.base_model(x)

def train_model(epochs=10, lr=0.001, batch_size=32, model_save_path='emotion_model.pth', on_epoch_end=None):
    train_loader, val_loader, train_size, val_size = get_data_loaders(batch_size=batch_size)
    
    model = EmotionEfficientNet(num_classes=len(EMOTIONS)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_acc = 0.0
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        epoch_start = time.time()
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
        train_loss = running_loss / train_size
        train_acc = correct_train / total_train
        
        # Validation
        model.eval()
        running_val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                running_val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
                
        val_loss = running_val_loss / val_size
        val_acc = correct_val / total_val
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f} - Took {time.time()-epoch_start:.1f}s")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_save_path)
            
        # Trigger Streamlit callback if provided
        if on_epoch_end:
            on_epoch_end(epoch + 1, train_loss, train_acc, val_loss, val_acc)
            
    # Load best model for final return
    if os.path.exists(model_save_path):
        model.load_state_dict(torch.load(model_save_path, map_location=device))
        
    return model, history

def evaluate_model(model, val_loader=None):
    if val_loader is None:
        _, val_loader, _, _ = get_data_loaders(batch_size=32)
        
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    # Map back to display names
    target_names = [EMOTION_LABELS[e] for e in EMOTIONS]
    report = classification_report(all_labels, all_preds, target_names=target_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)
    
    return report, cm

class Predictor:
    def __init__(self, model_path='emotion_model.pth'):
        self.model = EmotionEfficientNet(num_classes=len(EMOTIONS))
        self.model_loaded = False
        if os.path.exists(model_path):
            try:
                self.model.load_state_dict(torch.load(model_path, map_location=device))
                self.model.to(device)
                self.model.eval()
                self.model_loaded = True
            except Exception as e:
                print(f"Failed to load model weights: {e}")
        else:
            print("Model weights not found. You will need to train the model first.")
            
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict(self, face_image):
        """
        Predict emotion of a cropped face PIL Image.
        """
        if not self.model_loaded:
            return None, None
            
        if face_image.mode != 'RGB':
            face_image = face_image.convert('RGB')
            
        img_tensor = self.transform(face_image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = torch.softmax(outputs, dim=1).squeeze().cpu().numpy()
            
        pred_idx = np.argmax(probabilities)
        pred_label = EMOTION_LABELS[EMOTIONS[pred_idx]]
        
        prob_dict = {EMOTION_LABELS[EMOTIONS[i]]: float(probabilities[i]) for i in range(len(EMOTIONS))}
        
        return pred_label, prob_dict
