# data_loader.py

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from config import BATCH_SIZE, NUM_CLIENTS

def load_datasets():
    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    trainset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    testset = datasets.MNIST("./data", train=False, download=True, transform=transform)

    # Simple client split (can simulate non-IID later)
    train_partitions = torch.utils.data.random_split(
        trainset,
        [len(trainset) // NUM_CLIENTS] * NUM_CLIENTS
    )

    val_partitions = torch.utils.data.random_split(
        testset,
        [len(testset) // NUM_CLIENTS] * NUM_CLIENTS
    )

    trainloaders = [DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True) for ds in train_partitions]
    valloaders = [DataLoader(ds, batch_size=BATCH_SIZE) for ds in val_partitions]

    return trainloaders, valloaders