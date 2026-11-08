import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import pathlib
import cv2
from sklearn.model_selection import train_test_split



# ----- CHECK GPU -----
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using device:", device)
    
# ----- CREATE MODELS DIRECTORY -----
pathlib.Path("./Models").mkdir(exist_ok=True)

SRCNN_PATH = pathlib.Path('./Data/SRCNN')

# ----- LOAD DATASET -----
BASE_DIR = pathlib.Path(__file__).resolve().parents[1]  # change to 2 if Data is in Machine Learning Project
X_path = BASE_DIR / 'Data' / 'SRCNN' / 'lr' / 'x4'      # drop 'x4' if the LR images aren't in a subfolder
y_path = BASE_DIR / 'Data' / 'SRCNN' / 'hr'



print("HR folder:", y_path.exists())
print("LR folder:", X_path.exists())

def size(path):
    return cv2.imread(str(path)).shape[:2]

def load_images(folder, names):
    images = []
    for name in names:
        img = cv2.imread(str(folder / name))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, :1]  # keep Y channel only
        images.append(img.astype(np.float32) / 255.0)           # scale to [0, 1]
    return np.array(images)

# Load the dataset
names = sorted(p.name for p in y_path.glob('*.jpg'))
names = [n for n in names if size(y_path / n) == size(X_path / n) == (800, 1200)]
print("Pairs kept:", len(names))

X = load_images(X_path, names)
y = load_images(y_path, names)

 
# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Training set shape:", X_train.shape, y_train.shape)
print("Testing set shape:", X_test.shape, y_test.shape)


# ----- PREPARE DATA FOR PYTORCH -----
def to_tensor(images):
    return torch.from_numpy(images).permute(0, 3, 1, 2)
 
train_loader = DataLoader(TensorDataset(to_tensor(X_train), to_tensor(y_train)), batch_size=4, shuffle=True)
test_loader = DataLoader(TensorDataset(to_tensor(X_test), to_tensor(y_test)), batch_size=1)


# ----- SRCNN MODEL -----
# SRCNN Model Implementation (9-1-5)
model = nn.Sequential(
    nn.Conv2d(1, 64, kernel_size=9, padding=4), nn.ReLU(),
    nn.Conv2d(64, 32, kernel_size=1, padding=0), nn.ReLU(),
    nn.Conv2d(32, 1, kernel_size=5, padding=2),
).to(device)
 
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
 
# Train
epochs = 20
for epoch in range(epochs):
    model.train()
    total_loss = 0.0
    for lr_batch, hr_batch in train_loader:
        lr_batch, hr_batch = lr_batch.to(device), hr_batch.to(device)
 
        optimizer.zero_grad()
        loss = loss_fn(model(lr_batch), hr_batch)
        loss.backward()
        optimizer.step()
 
        total_loss += loss.item() * len(lr_batch)
    print(f"Epoch {epoch + 1}/{epochs}  loss: {total_loss / len(train_loader.dataset):.6f}")
 
# Evaluate on the test set
model.eval()
psnrs = []
with torch.no_grad():
    for lr_img, hr_img in test_loader:
        sr_img = model(lr_img.to(device)).clamp(0, 1)
        mse = torch.mean((sr_img - hr_img.to(device)) ** 2)
        psnrs.append(10 * torch.log10(1 / mse).item())
print(f"Test PSNR: {np.mean(psnrs):.2f} dB")
 
# Save the trained weights
torch.save(model.state_dict(), "./Models/srcnn.pth")

















