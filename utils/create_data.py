from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader, random_split
import torch
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from typing import Tuple

class MNISTData:
    """
    A class to load and manage the MNIST dataset for binary classification.
    Filters MNIST for digits 6 and 9, relabels classes as -1 and 1, and
    provides data formatted for logistic regression and SVM.
    """

    def __init__(self, evaluation_split: float = 0.2, seed: int = 2) -> None:
        """
        Initializes the data loader by loading, filtering, and splitting the MNIST dataset.

        Parameters:
            evaluation_split (float): Fraction of total data to use for evaluation.
            seed (int): Random seed for reproducibility.
        """
        self.evaluation_split = evaluation_split
        self.seed = seed

        # Load and preprocess the MNIST dataset
        self._load_mnist()
        self._split_data()

    def _load_mnist(self) -> None:
        """Loads, filters, and relabels the MNIST dataset for digits 6 and 9."""
        transform = transforms.ToTensor()
        mnist_train = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
        mnist_test = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

        # Filter and relabel: 6 -> -1, 9 -> 1
        self.train_data = [
            (img.numpy().flatten(), -1 if label == 6 else 1)
            for img, label in mnist_train if label in [6, 9]
        ]
        self.test_data = [
            (img.numpy().flatten(), -1 if label == 6 else 1)
            for img, label in mnist_test if label in [6, 9]
        ]

    def _split_data(self) -> None:
        """Splits the training data into training and evaluation sets."""
        X, y = zip(*self.train_data)
        X, y = np.array(X), np.array(y)

        # Split into training and evaluation sets
        self.X_train, self.X_eval, self.y_train, self.y_eval = train_test_split(
            X, y, test_size=self.evaluation_split, random_state=self.seed
        )

    def get_dataset(self, split: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Retrieves a specific dataset split.

        Parameters:
            split (str): One of ['train', 'eval', 'test'].

        Returns:
            tuple: A tuple of (X, y), where X is a NumPy array of flattened images
            and y is a NumPy array of labels.
        """
        if split == "train":
            return self.X_train, self.y_train
        elif split == "eval":
            return self.X_eval, self.y_eval
        elif split == "test":
            X, y = zip(*self.test_data)
            return np.array(X), np.array(y)
        else:
            raise ValueError(f"Invalid split '{split}'. Valid options are ['train', 'eval', 'test'].")

    def show_sample_images(self) -> None:
        """Displays separate 2x2 grids of sample images for each class and prints the class label."""
        samples = {-1: [], 1: []}
        for img, label in self.train_data:
            if len(samples[label]) < 4:
                samples[label].append(img.reshape(28, 28))
            if all([len(sample) == 4 for sample in samples.values()]):
                break

        for label, imgs in samples.items():
            fig, axes = plt.subplots(2, 2, figsize=(4, 4))
            for i, img in enumerate(imgs):
                ax = axes[i // 2, i % 2]
                ax.imshow(img, cmap='gray')
                ax.set_title(f'Class: {label}')
                ax.axis('off')
            plt.show()

class CIFAR10DataLoader:
    """
    A class to manage DataLoaders for the CIFAR10BinaryDataset.
    Splits the training data into train and eval sets.
    """

    def __init__(self, batch_size: int = 32, validation_split: float = 0.2, seed: int = 2) -> None:
        """
        Initializes the DataLoader.

        Parameters:
            batch_size (int): Batch size for the DataLoader.
            validation_split (float): Fraction of training data to use for evaluation.
            seed (int): Random seed for reproducibility.
        """
        self.batch_size = batch_size
        self.validation_split = validation_split
        self.seed = seed

        # Load CIFAR10 datasets
        self.train_dataset = CIFAR10BinaryDataset(train=True)
        self.test_dataset = CIFAR10BinaryDataset(train=False)

        # Split train into train and eval
        train_size = int((1 - self.validation_split) * len(self.train_dataset))
        val_size = len(self.train_dataset) - train_size
        self.train_dataset, self.val_dataset = random_split(
            self.train_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(self.seed)
        )

        # Create DataLoaders
        self.train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)
        self.eval_loader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False)
        self.test_loader = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False)

    def get_dataloader(self, split: str) -> DataLoader:
        """
        Retrieves the DataLoader for the specified split.

        Parameters:
            split (str): One of ['train', 'eval', 'test'].

        Returns:
            DataLoader: The corresponding DataLoader instance.
        """
        if split == "train":
            return self.train_loader
        elif split == "eval":
            return self.eval_loader
        elif split == "test":
            return self.test_loader
        else:
            raise ValueError(f"Invalid split '{split}'. Valid options are ['train', 'eval', 'test'].")

    def show_sample_images(self) -> None:
        """Displays separate 2x2 grids of sample images for each class and prints the class label."""
        samples = {0: [], 1: []}
        for img, label in self.train_dataset:
            if len(samples[label]) < 4:
                samples[label].append(img.permute(1, 2, 0))  # Convert from (C, H, W) to (H, W, C)
            if all([len(sample) == 4 for sample in samples.values()]):
                break

        for label, imgs in samples.items():
            fig, axes = plt.subplots(2, 2, figsize=(4, 4))
            for i, img in enumerate(imgs):
                ax = axes[i // 2, i % 2]
                ax.imshow(img)
                ax.set_title(f'Class: {"-1" if label == 0 else "1"}')
                ax.axis('off')
            plt.show()

class CIFAR10BinaryDataset(Dataset):
    """
    A Dataset class for CIFAR10 filtered to include only 'bird' and 'airplane' classes.
    Relabels 'bird' as 0 and 'airplane' as 1.
    """

    def __init__(self, train: bool = True) -> None:
        """
        Initializes the CIFAR10BinaryDataset.

        Parameters:
            train (bool): Whether to load the training set or the test set.
        """
        transform = transforms.Compose([
            transforms.ToTensor(),
        ])
        cifar10 = datasets.CIFAR10(root="./data", train=train, download=True, transform=transform)

        # Filter and relabel classes
        bird_airplane_classes = {'bird': 0, 'airplane': 1}
        class_indices = {cifar10.classes.index(name): label for name, label in bird_airplane_classes.items()}

        self.data = [
            (img, class_indices[label])
            for img, label in cifar10 if label in class_indices
        ]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.data[idx]
