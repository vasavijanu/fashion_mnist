import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

def get_data_loaders(batch_size=64, val_split=0.1):
    """
    Loads Fashion-MNIST dataset, normalizes it, and splits into
    train, validation, and test DataLoaders.
    """

    # 🔹 Normalize pixel values (mean=0.5, std=0.5)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # 🔹 Load training and test datasets
    train_dataset = datasets.FashionMNIST(root="data", train=True, download=True, transform=transform)
    test_dataset = datasets.FashionMNIST(root="data", train=False, download=True, transform=transform)

    # 🔹 Split training set into train & validation
    val_size = int(len(train_dataset) * val_split)
    train_size = len(train_dataset) - val_size
    train_set, val_set = random_split(train_dataset, [train_size, val_size])

    # 🔹 Create DataLoaders
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader
