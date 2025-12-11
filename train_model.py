import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as T
import matplotlib.pyplot as plt

from market1501_dataset import Market1501


# ============================================
# MODEL DEFINITION
# ============================================

class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Linear(128 * 32 * 16, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# ============================================
# TRAIN FUNCTION
# ============================================

def train(model, train_loader, optimizer, scheduler, criterion, epochs, device):
    model.train()

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        scheduler.step()

        acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {total_loss:.3f} | Accuracy: {acc:.2f}%")

    print("Training completed.")


# ============================================
# EVALUATION FUNCTION
# ============================================

def evaluate(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)

            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    print(f"\nTest Accuracy: {100 * correct / total:.2f}%")


# ============================================
# SHOW SAMPLE IMAGE (optional)
# ============================================

def show_sample(train_ds):
    img, label = train_ds[0]
    plt.imshow(img.permute(1, 2, 0))
    plt.title(f"Person ID: {label}")
    plt.show()


# ============================================
# MAIN FUNCTION (ALL CONFIG INSIDE)
# ============================================

def main():

    # ---- CONFIG (No globals!) ----
    DATA_ROOT = "data/Market-1501-v15.09.15"
    BATCH_SIZE = 32
    LR = 3e-4
    EPOCHS = 20
    WEIGHT_DECAY = 5e-4
    STEP_SIZE = 10
    GAMMA = 0.1

    # ---- Device ----
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # ---- Transforms ----
    train_transform = T.Compose([
        T.Resize((256, 128)),
        T.RandomHorizontalFlip(0.5),
        T.ColorJitter(0.3, 0.3, 0.3),
        T.ToTensor(),
        T.RandomErasing(p=0.5)
    ])

    test_transform = T.Compose([
        T.Resize((256, 128)),
        T.ToTensor()
    ])

    # ---- Dataset ----
    train_ds = Market1501(DATA_ROOT, train=True, transform=train_transform)
    test_ds = Market1501(DATA_ROOT, train=False, transform=test_transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    num_classes = len(train_ds.pids)

    print("Training samples:", len(train_ds))
    print("Testing samples:", len(test_ds))
    print("Person IDs:", num_classes)

    # ---- Model ----
    model = SimpleCNN(num_classes=num_classes).to(device)

    # ---- Loss, Optimizer, Scheduler ----
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=STEP_SIZE, gamma=GAMMA
    )

    # Optional: show a training sample
    # show_sample(train_ds)

    # ---- Training ----
    train(model, train_loader, optimizer, scheduler, criterion, EPOCHS, device)

    # ---- Evaluation ----
    evaluate(model, test_loader, device)


# ============================================
# RUN
# ============================================

if __name__ == "__main__":
    main()
