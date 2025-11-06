from torch import nn
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, classification_report
from sklearn.model_selection import KFold
from itertools import product
from torch.utils.data import DataLoader, Subset
import numpy as np
from typing import List

class ThreeLayerCNN(nn.Module):
    def __init__(self, num_filters: int, input_channels: int = 3) -> None:
        """
        A 3-layer CNN where each layer has 2x the filters of the previous layer.

        Parameters:
            input_channels (int): Number of input channels (e.g., 3 for RGB images).
            num_filters (int): Number of filters in the first convolutional layer.
        """
        super(ThreeLayerCNN, self).__init__()

        # First convolutional layer
        self.conv1 = nn.Conv2d(input_channels, num_filters, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(num_filters, 2 * num_filters, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(2 * num_filters, 4 * num_filters, kernel_size=3, stride=1, padding=1)

        # Max pooling layer
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Fully connected layer
        self.fc = nn.Linear(4 * num_filters * 4 * 4, 1)  # Adjust output size for CIFAR-10 (32x32 input)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the CNN.

        Parameters:
            x (torch.Tensor): Input tensor of shape (batch_size, input_channels, height, width).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, 1).
        """
        # Convolutional layers with ReLU and pooling
        x = torch.relu(self.conv1(x))
        x = self.pool(x)
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.relu(self.conv3(x))
        x = self.pool(x)

        # Flatten and pass through fully connected layer
        x = x.view(x.size(0), -1)  # Flatten the output for the FC layer
        x = self.fc(x)

        return x


class CNNClassifier:
    def __init__(self, cnn_class: nn.Module, learning_rates: List[float], filter_list: List[int], train_loader: DataLoader, eval_loader: DataLoader, test_loader: DataLoader = None, epochs: int = 10, device: torch.device = None, k_folds: int = 5) -> None:
        """
        Initializes the CNNHyperparameterTuner class.

        Parameters:
            cnn_class (nn.Module): The CNN class.
            learning_rates (List[float]): List of learning rates to try.
            filter_list (List[int]): List of filter sizes to try.
            train_loader (DataLoader): DataLoader for training data.
            eval_loader (DataLoader): DataLoader for evaluation data.
            test_loader (DataLoader): DataLoader for test data.
            epochs (int): Number of epochs for training.
            device (torch.device): Device to run the model on.
            k_folds (int): Number of folds for cross-validation.
        """
        self.cnn_class = cnn_class
        self.learning_rates = learning_rates
        self.filter_list = filter_list
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.test_loader = test_loader
        self.epochs = epochs
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.k_folds = k_folds
        self.best_params = None
        self.best_model = None

    def hyperparameter_tuning(self) -> None:
        """
        Perform hyperparameter tuning using k-fold cross-validation.
        """
        # Initialize best accuracy and parameter grid
        best_accuracy = 0.0
        param_grid = list(product(self.filter_list, self.learning_rates))

        for filters, learning_rate in param_grid:
            print(f"Testing filters={filters}, learning_rate={learning_rate}")
            fold_accuracies = []
            kfold = KFold(n_splits=self.k_folds, shuffle=True, random_state=42)

            for fold, (train_idx, val_idx) in enumerate(kfold.split(self.train_loader.dataset)):
                print(f"  Fold {fold + 1}/{self.k_folds}")
                train_fold = Subset(self.train_loader.dataset, train_idx)
                val_fold = Subset(self.train_loader.dataset, val_idx)

                train_loader_fold = DataLoader(train_fold, batch_size=32, shuffle=True)
                val_loader_fold = DataLoader(val_fold, batch_size=32, shuffle=False)

                model = self.cnn_class(num_filters=filters).to(self.device)
                optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
                criterion = nn.BCEWithLogitsLoss()

                # Train the model
                correct, total = 0, 0
                for epoch in range(self.epochs):
                    model.train()
                    for batch_X, batch_y in train_loader_fold:
                        batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device).unsqueeze(1).float()
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        preds = (torch.sigmoid(outputs) > 0.5).float()
                        correct += (preds == batch_y).sum().item()
                        total += batch_y.size(0)
                        loss = criterion(outputs, batch_y)
                        loss.backward()
                        optimizer.step()

                    epoch_accuracy = correct / total
                    print(f"    Epoch {epoch + 1} Accuracy: {epoch_accuracy:.4f}")

                # Validation accuracy
                model.eval()
                correct, total = 0, 0
                with torch.no_grad():
                    for batch_X, batch_y in val_loader_fold:
                        batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device).unsqueeze(1).float()
                        outputs = model(batch_X)
                        preds = (torch.sigmoid(outputs) > 0.5).float()
                        correct += (preds == batch_y).sum().item()
                        total += batch_y.size(0)

                fold_accuracies.append(correct / total)

            # Calculate average fold accuracy
            avg_fold_accuracy = sum(fold_accuracies) / len(fold_accuracies)
            print(f"  Average Fold Accuracy: {avg_fold_accuracy:.4f}")

            if avg_fold_accuracy > best_accuracy:
                # Update best parameters
                best_accuracy = avg_fold_accuracy
                self.best_params = {'filters': filters, 'learning_rate': learning_rate}
                self.best_model = model

        print(f"\nBest Parameters: {self.best_params}, Best Accuracy: {best_accuracy:.4f}")

    def training_optimal_cnn(self) -> None:
        """
        Train the model with the best hyperparameters and plot train/eval accuracy per epoch.
        """
        model = self.best_model.to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.best_params['learning_rate'])
        criterion = nn.BCEWithLogitsLoss()

        train_accuracies, eval_accuracies = [], []

        print('Training model with best hyperparameters...')
        for epoch in range(self.epochs):
            # Training loop
            model.train()
            correct_train, total_train = 0, 0
            for batch_X, batch_y in self.train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device).unsqueeze(1).float()
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                preds = (torch.sigmoid(outputs) > 0.5).float()
                correct_train += (preds == batch_y).sum().item()
                total_train += batch_y.size(0)
            train_accuracies.append(correct_train / total_train)

            # Evaluation loop
            model.eval()
            correct_eval, total_eval = 0, 0
            with torch.no_grad():
                for batch_X, batch_y in self.eval_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device).unsqueeze(1).float()
                    outputs = model(batch_X)
                    preds = (torch.sigmoid(outputs) > 0.5).float()
                    correct_eval += (preds == batch_y).sum().item()
                    total_eval += batch_y.size(0)
            eval_accuracies.append(correct_eval / total_eval)

            print(f"Epoch {epoch + 1}/{self.epochs}, Train Accuracy: {train_accuracies[-1]:.4f}, Eval Accuracy: {eval_accuracies[-1]:.4f}")

        # Plot accuracy
        plt.figure()
        plt.plot(range(1, self.epochs + 1), train_accuracies, label="Train Accuracy", marker='o')
        plt.plot(range(1, self.epochs + 1), eval_accuracies, label="Eval Accuracy", marker='o')
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Accuracy per Epoch")
        plt.legend()
        plt.grid()
        plt.show()

    def evaluate_trained_model(self) -> None:
        """
        Evaluate the trained model on the evaluation dataset, plot ROC curve,
        and calculate total accuracy and per-class accuracy.
        """
        model = self.best_model.to(self.device)
        model.eval()

        all_labels, all_probs = [], []
        correct = 0
        total = 0
        class_correct = {}
        class_total = {}

        with torch.no_grad():
            # Evaluation loop
            for batch_X, batch_y in self.eval_loader:
                batch_X, batch_y = batch_X.to(self.device).float(), batch_y.to(self.device)
                outputs = model(batch_X)
                probs = torch.sigmoid(outputs).cpu().numpy().flatten()
                preds = (probs > 0.5).astype(float)
                labels = batch_y.cpu().numpy().flatten()

                # Collect data for overall metrics
                all_labels.extend(labels)
                all_probs.extend(probs)
                correct += (preds == labels).sum()
                total += labels.size

                # Collect data for per-class metrics
                for label, pred in zip(labels, preds):
                    if label not in class_correct:
                        class_correct[label] = 0
                        class_total[label] = 0
                    class_correct[label] += (pred == label)
                    class_total[label] += 1

        # Calculate total accuracy
        total_accuracy = correct / total

        # Calculate per-class accuracy
        per_class_accuracy = {
            label: class_correct[label] / class_total[label]
            for label in class_correct
        }

        # ROC Curve
        fpr, tpr, _ = roc_curve(all_labels, all_probs)
        roc_auc = auc(fpr, tpr)
        plt.figure()
        plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.4f})")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.grid()
        plt.show()

        # Print accuracy metrics
        print(f"\nTotal Accuracy: {total_accuracy:.4f}")
        print("Per-Class Accuracy:")
        for label, accuracy in per_class_accuracy.items():
            print(f"  Class {int(label)}: {accuracy:.4f}")

        # Classification report
        print("\nClassification Report:")
        print(classification_report(all_labels, (np.array(all_probs) > 0.5).astype(float)))


    def plot_accuracy_vs_learning_rate(self) -> None:
        """
        Plot training and testing accuracy vs. learning rate for a fixed number of filters.
        """
        fixed_filters = self.filter_list[-1]
        print(f"Fixed number of filters: {fixed_filters}")

        training_accuracies, testing_accuracies = [], []

        for learning_rate in self.learning_rates:
            print(f"Evaluating learning_rate={learning_rate}")

            model = self.cnn_class(num_filters=fixed_filters).to(self.device)
            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
            criterion = nn.BCEWithLogitsLoss()

            # Training loop
            for epoch in range(self.epochs):
                model.train()
                for batch_X, batch_y in self.train_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device).unsqueeze(1).float()
                    optimizer.zero_grad()
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()

            # Calculate training accuracy
            model.eval()
            correct_train, total_train = 0, 0
            with torch.no_grad():
                for batch_X, batch_y in self.train_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device).unsqueeze(1).float()
                    outputs = model(batch_X)
                    preds = (torch.sigmoid(outputs) > 0.5).float()
                    correct_train += (preds == batch_y).sum().item()
                    total_train += batch_y.size(0)
            train_accuracy = correct_train / total_train
            training_accuracies.append(train_accuracy)

            # Calculate testing accuracy
            correct_test, total_test = 0, 0
            with torch.no_grad():
                for batch_X, batch_y in self.test_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device).unsqueeze(1).float()
                    outputs = model(batch_X)
                    preds = (torch.sigmoid(outputs) > 0.5).float()
                    correct_test += (preds == batch_y).sum().item()
                    total_test += batch_y.size(0)
            test_accuracy = correct_test / total_test
            testing_accuracies.append(test_accuracy)

        # Plot results
        plt.figure()
        plt.plot(self.learning_rates, training_accuracies, marker='o', label="Training Accuracy")
        plt.plot(self.learning_rates, testing_accuracies, marker='o', label="Testing Accuracy")
        plt.xscale('log')
        plt.xlabel("Learning Rate (Log Scale)")
        plt.ylabel("Accuracy")
        plt.title(f"Accuracy vs Learning Rate (Filters = {fixed_filters})")
        plt.legend()
        plt.grid()
        plt.show()
