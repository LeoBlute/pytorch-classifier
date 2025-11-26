import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from classifier import Classifier

transform = transforms.ToTensor()
batch_size = 32

train_ds = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

valid_ds = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=True)

model = Classifier()

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

for epoch in range(1, 10+1):
  print(f"Epoch: {epoch}")
  model.train()
  for batch, (X, y) in enumerate(train_loader):
    pred = model(X)
    loss = loss_fn(pred, y)

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    if batch % 100 == 0:
      print(f"Loss: {loss.item():.7}, Batch: [{batch}/{len(train_loader)}]")

  model.eval()
  train_loss, train_correct, valid_loss, valid_correct = 0, 0, 0, 0

  with torch.no_grad():
    for X, y in valid_loader:
      pred = model(X)
      valid_loss += loss_fn(pred, y).item()
      valid_correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    for X, y in train_loader:
      pred = model(X)
      train_loss += loss_fn(pred, y).item()
      train_correct += (pred.argmax(1) == y).type(torch.float).sum().item()

  train_loss /= len(train_loader)
  train_correct /= len(train_loader.dataset)
  valid_loss /= len(valid_loader)
  valid_correct /= len(valid_loader.dataset)

  print(f"Train-accuracy: {train_correct}, Train-avg-loss: {train_loss}")
  print(f"Test-accuracy: {valid_correct}, Test-avg-loss: {valid_loss}")

torch.save(model.state_dict(), "classifier.pth")
print("Model saved as classifier.pth")
