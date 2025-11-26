import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from classifier import Classifier

transform = transforms.ToTensor()
batch_size = 1

ds = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=transform
)

loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

model = Classifier()
model.load_state_dict(torch.load("classifier.pth", weights_only=True))
model.eval()

Xs = []
ys = []
preds = []
with torch.no_grad():
  for X, y in loader:
    Xs.append(X)
    ys.append(y)
    preds.append(model(X))

Xs = torch.cat(Xs)
ys = torch.cat(ys)
preds = torch.cat(preds)

percent_shown = 0.005
n = int(len(Xs) * percent_shown)
columns = 8
rows = (n + columns - 1) // columns

labels_map = [
  "T-shirt/top",
  "Trouser",
  "Pullover",
  "Dress",
  "Coat",
  "Sandal",
  "Shirt",
  "Sneaker",
  "Bag",
  "Ankle boot"
]

plt.figure(figsize=(4, 4))
for i in range(n):
  img = Xs[i].squeeze().numpy()

  label = ys[i].int().item()
  pred = preds[i].argmax().item()

  color = "green" if pred == label else "red"
  label = labels_map[label]
  pred = labels_map[pred]

  plt.subplot(rows, columns, i+1)
  plt.imshow(img, cmap='gray')
  plt.title(f"Label: {label}, Prediction: {pred}", fontsize=6, color=color)
  plt.axis("off")

plt.show()
