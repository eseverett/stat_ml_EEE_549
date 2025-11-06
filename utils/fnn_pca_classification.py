from torch import nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_curve, auc, classification_report
from sklearn.model_selection import KFold
from itertools import product
from typing import List, Tuple

class FeedForwardNeuralNetwork(nn.Module):
    def __init__(self, input_dim: int) -> None:
        """
        Initializes the FeedForwardNeuralNetwork.

        Parameters:
            input_dim (int): The number of input features.
        """
        super(FeedForwardNeuralNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 32)
        self.fc5 = nn.Linear(32, 16)
        self.fc6 = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Defines the forward pass of the network.

        Parameters:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor.
        """
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = torch.relu(self.fc4(x))
        x = torch.relu(self.fc5(x))
        x = self.fc6(x)
        return x

class PCAWithFFNNClassifier:
    def __init__(self, ffnn_class: nn.Module, n_components_list: List[int], learning_rates: List[float], train_loader: DataLoader, eval_loader: DataLoader, test_loader: DataLoader, epochs: int = 10, device: torch.device = None, k_folds: int = 5) -> None:
        """
        Initializes the PCAWithFFNN class.

        Parameters:
            ffnn_class (nn.Module): The neural network class.
            n_components_list (List[int]): List of PCA components to try.
            learning_rates (List[float]): List of learning rates to try.
            train_loader (DataLoader): DataLoader for training data.
            eval_loader (DataLoader): DataLoader for evaluation data.
            test_loader (DataLoader): DataLoader for test data.
            epochs (int): Number of epochs for training.
            device (torch.device): Device to run the model on.
            k_folds (int): Number of folds for cross-validation.
        """
        self.ffnn_class = ffnn_class
        self.n_components_list = n_components_list
        self.learning_rates = learning_rates
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.test_loader = test_loader
        self.epochs = epochs
        self.device = device
        self.k_folds = k_folds
        self.best_params = None
        self.best_model = None
        self.best_pca = None

        # Preprocess data
        self.preprocessed_train_data = self._preprocess_data(self.train_loader)
        self.preprocessed_eval_data = self._preprocess_data(self.eval_loader)

    def _preprocess_data(self, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocesses the data from the DataLoader.

        Parameters:
            loader (DataLoader): DataLoader to preprocess.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Tuple of features and labels.
        """
        # Convert data to numpy arrays
        data = list(loader.dataset)
        features, labels = zip(*data)
        features = torch.stack(features).view(len(features), -1).clone().detach().numpy()
        labels = torch.tensor(labels).clone().detach().numpy()
        return features, labels

    def _create_dataloader(self, features: np.ndarray, labels: np.ndarray) -> DataLoader:
        """
        Creates a DataLoader from features and labels.

        Parameters:
            features (np.ndarray): Features array.
            labels (np.ndarray): Labels array.

        Returns:
            DataLoader: DataLoader for the given features and labels.
        """
        # Create TensorDataset and DataLoader
        dataset = TensorDataset(torch.tensor(features, dtype=torch.float32), torch.tensor(labels, dtype=torch.float32))
        return DataLoader(dataset, batch_size=128, shuffle=True)

    def plot_cumulative_variance(self) -> None:
        """
        Plot the cumulative explained variance ratio for PCA using the training data.
        """
        # Fit PCA and plot cumulative variance
        train_features, _ = self.preprocessed_train_data
        pca = PCA()
        pca.fit(train_features)
        cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
        plt.figure()
        plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance)
        plt.title("Cumulative Explained Variance Ratio")
        plt.xlabel("Number of Principal Components")
        plt.ylabel("Cumulative Variance Explained")
        plt.grid()
        plt.show()

    def hyperparameter_tuning(self) -> None:
        """
        Perform hyperparameter tuning using k-fold cross-validation.
        """
        # Initialize best accuracy and parameter grid
        best_accuracy = 0.0
        param_grid = list(product(self.n_components_list, self.learning_rates))
        train_features, train_labels = self.preprocessed_train_data

        for n_components, learning_rate in param_grid:
            print(f"Testing n_components={n_components}, learning_rate={learning_rate}")
            fold_accuracies = []
            pca = PCA(n_components=n_components)
            kfold = KFold(n_splits=self.k_folds, shuffle=True, random_state=2)

            for fold, (train_idx, val_idx) in enumerate(kfold.split(train_features)):
                print(f"  Fold {fold + 1}/{self.k_folds}")
                train_fold_features, val_fold_features = train_features[train_idx], train_features[val_idx]
                train_fold_labels, val_fold_labels = train_labels[train_idx], train_labels[val_idx]

                train_features_pca = pca.fit_transform(train_fold_features)
                val_features_pca = pca.transform(val_fold_features)

                train_loader_pca = self._create_dataloader(train_features_pca, train_fold_labels)
                val_loader_pca = self._create_dataloader(val_features_pca, val_fold_labels)

                model = self.ffnn_class(n_components).to(self.device)
                optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
                criterion = nn.BCEWithLogitsLoss()

                correct, total = 0, 0
                for epoch in range(self.epochs):
                    # Training loop
                    model.train()
                    for batch_X, batch_y in train_loader_pca:
                        batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device).unsqueeze(1)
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
                    for batch_X, batch_y in val_loader_pca:
                        batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device).unsqueeze(1)
                        outputs = model(batch_X)
                        preds = (torch.sigmoid(outputs) > 0.5).float()
                        correct += (preds == batch_y).sum().item()
                        total += batch_y.size(0)
                fold_accuracy = correct / total
                fold_accuracies.append(fold_accuracy)
                print(f"    Fold {fold + 1} Accuracy: {fold_accuracy:.4f}")

            # Calculate average fold accuracy
            avg_fold_accuracy = sum(fold_accuracies) / len(fold_accuracies)
            print(f"  Average Fold Accuracy: {avg_fold_accuracy:.4f}")

            if avg_fold_accuracy > best_accuracy:
                # Update best parameters
                best_accuracy = avg_fold_accuracy
                self.best_params = {'n_components': n_components, 'learning_rate': learning_rate}
                self.best_pca = pca
                self.best_model = model

        print(f"\nBest Parameters: {self.best_params}, Best Accuracy: {best_accuracy:.4f}")

    def training_optimal_FNN(self) -> None:
        """
        Train the model with the best hyperparameters and plot train/test accuracy per epoch.
        """
        # Preprocess data and create DataLoaders
        train_features, train_labels = self.preprocessed_train_data
        test_features, test_labels = self._preprocess_data(self.test_loader)

        train_features_pca = self.best_pca.transform(train_features)
        test_features_pca = self.best_pca.transform(test_features)

        train_loader_pca = self._create_dataloader(train_features_pca, train_labels)
        test_loader_pca = self._create_dataloader(test_features_pca, test_labels)

        model = self.best_model.to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.best_params['learning_rate'])
        criterion = nn.BCEWithLogitsLoss()

        train_accuracies, test_accuracies = [], []

        print('Training model with best hyperparameters...')
        for epoch in range(self.epochs):
            # Training loop
            model.train()
            correct, total = 0, 0
            for batch_X, batch_y in train_loader_pca:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device).unsqueeze(1)
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                preds = (torch.sigmoid(outputs) > 0.5).float()
                correct += (preds == batch_y).sum().item()
                total += batch_y.size(0)
            train_accuracy = correct / total
            train_accuracies.append(train_accuracy)

            # Testing loop
            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for batch_X, batch_y in test_loader_pca:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device).unsqueeze(1)
                    outputs = model(batch_X)
                    preds = (torch.sigmoid(outputs) > 0.5).float()
                    correct += (preds == batch_y).sum().item()
                    total += batch_y.size(0)
            test_accuracy = correct / total
            test_accuracies.append(test_accuracy)

            print(f"Epoch {epoch + 1}/{self.epochs}, Train Accuracy: {train_accuracies[-1]:.4f}, Test Accuracy: {test_accuracies[-1]:.4f}")

        # Plot accuracy
        plt.figure()
        plt.plot(range(1, self.epochs + 1), train_accuracies, label="Train Accuracy", marker='o')
        plt.plot(range(1, self.epochs + 1), test_accuracies, label="Test Accuracy", marker='o')
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Accuracy per Epoch")
        plt.legend()
        plt.grid()
        plt.show()

    def evaluate_trained_model(self) -> None:
        """
        Evaluate the trained model on the evaluation dataset and plot ROC curve.
        """
        # Preprocess data and create DataLoader
        eval_features, eval_labels = self.preprocessed_eval_data
        eval_features_pca = self.best_pca.transform(eval_features)
        eval_loader_pca = self._create_dataloader(eval_features_pca, eval_labels)

        model = self.best_model.to(self.device)
        model.eval()

        all_labels = []
        all_probs = []
        correct = 0
        total = 0
        class_correct = {}
        class_total = {}

        with torch.no_grad():
            # Evaluation loop
            for batch_X, batch_y in eval_loader_pca:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device).unsqueeze(1)
                outputs = model(batch_X)
                probs = torch.sigmoid(outputs).cpu().numpy().flatten()
                preds = (probs > 0.5).astype(float)
                labels = batch_y.cpu().numpy().flatten()

                # Collect data for metrics
                all_labels.extend(labels)
                all_probs.extend(probs)

                # Calculate overall accuracy
                correct += (preds == labels).sum()
                total += labels.size

                # Calculate per-class accuracy
                for label, pred in zip(labels, preds):
                    if label not in class_correct:
                        class_correct[label] = 0
                        class_total[label] = 0
                    class_correct[label] += (pred == label)
                    class_total[label] += 1

        # Overall accuracy
        total_accuracy = correct / total

        # Per-class accuracy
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

        # Accuracy metrics
        print(f"\nTotal Accuracy: {total_accuracy:.4f}")
        print("Per-Class Accuracy:")
        for label, accuracy in per_class_accuracy.items():
            print(f"  Class {int(label)}: {accuracy:.4f}")
            
        # Classification report
        print("\nClassification Report:")
        print(classification_report(all_labels, (np.array(all_probs) > 0.5).astype(float)))

    def plot_accuracy_vs_learning_rate(self) -> None:
        """
        Plot training and testing accuracy vs. learning rate for a fixed PCA n_components value.
        """
        # Fix PCA n_components to the first value in the list
        fixed_n_components = self.n_components_list[-1]
        print(f"Fixed PCA n_components: {fixed_n_components}")

        train_features, train_labels = self.preprocessed_train_data
        test_features, test_labels = self._preprocess_data(self.test_loader)

        # Apply PCA with the fixed n_components
        pca = PCA(n_components=fixed_n_components)
        train_features_pca = pca.fit_transform(train_features)
        test_features_pca = pca.transform(test_features)

        train_loader_pca = self._create_dataloader(train_features_pca, train_labels)
        test_loader_pca = self._create_dataloader(test_features_pca, test_labels)

        training_accuracies = []
        testing_accuracies = []

        for learning_rate in self.learning_rates:
            print(f"Evaluating learning_rate={learning_rate}")

            # Initialize and train the model
            model = self.ffnn_class(fixed_n_components).to(self.device)
            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
            criterion = nn.BCEWithLogitsLoss()

            # Training loop
            for epoch in range(self.epochs):
                model.train()
                for batch_X, batch_y in train_loader_pca:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device).unsqueeze(1)
                    optimizer.zero_grad()
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()

            # Calculate training accuracy
            model.eval()
            correct_train, total_train = 0, 0
            with torch.no_grad():
                for batch_X, batch_y in train_loader_pca:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device).unsqueeze(1)
                    outputs = model(batch_X)
                    preds = (torch.sigmoid(outputs) > 0.5).float()
                    correct_train += (preds == batch_y).sum().item()
                    total_train += batch_y.size(0)
            train_accuracy = correct_train / total_train
            training_accuracies.append(train_accuracy)

            # Calculate testing accuracy
            correct_test, total_test = 0, 0
            with torch.no_grad():
                for batch_X, batch_y in test_loader_pca:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device).unsqueeze(1)
                    outputs = model(batch_X)
                    preds = (torch.sigmoid(outputs) > 0.5).float()
                    correct_test += (preds == batch_y).sum().item()
                    total_test += batch_y.size(0)
            test_accuracy = correct_test / total_test
            testing_accuracies.append(test_accuracy)

            print(f"  Train Accuracy: {train_accuracy:.4f}, Test Accuracy: {test_accuracy:.4f}")

        # Plot the results
        plt.figure()
        plt.plot(self.learning_rates, training_accuracies, marker='o', label='Training Accuracy')
        plt.plot(self.learning_rates, testing_accuracies, marker='o', label='Testing Accuracy')
        plt.xscale('log')
        plt.xlabel("Learning Rate (Log Scale)")
        plt.ylabel("Accuracy")
        plt.title(f"Training and Testing Accuracy vs Learning Rate (PCA n_components = {fixed_n_components})")
        plt.legend()
        plt.grid()
        plt.show()
