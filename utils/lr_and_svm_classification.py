import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, classification_report, accuracy_score
from sklearn.model_selection import GridSearchCV, KFold
from typing import Dict, List, Any

class LogisticRegressionAndSVMClassifier:
    def __init__(self, base_model: Any, param_grid: Dict[str, List[Any]]) -> None:
        """
        Initialize the classifier.

        Parameters:
        - base_model (Any): The machine learning model (e.g., LogisticRegression(), SVC()).
        - param_grid (Dict[str, List[Any]]): Dictionary of hyperparameters for tuning (e.g., {'C': [0.1, 1, 10]}).
        """
        self.base_model = base_model
        self.param_grid = param_grid
        self.best_params = None
        self.model = None
        self.hyperparam_results = []  # To store hyperparameter results for plotting

    def find_best_params(self, train_X: np.ndarray, train_y: np.ndarray, eval_X: np.ndarray, eval_y: np.ndarray) -> None:
        """
        Use GridSearchCV to find the best hyperparameters using the train and eval sets.
        Collect training and evaluation accuracies for plotting.

        Parameters:
        - train_X (np.ndarray): Training features.
        - train_y (np.ndarray): Training labels.
        - eval_X (np.ndarray): Evaluation features.
        - eval_y (np.ndarray): Evaluation labels.
        """
        # Perform GridSearchCV to find the best parameters
        grid_search = GridSearchCV(
            estimator=self.base_model,
            param_grid=self.param_grid,
            cv=KFold(n_splits=5),
            scoring='accuracy',
            return_train_score=True
        )
        grid_search.fit(train_X, train_y)

        self.best_params = grid_search.best_params_
        print(f"Best Parameters: {self.best_params}")
        self.model = grid_search.best_estimator_

        # Collecting the results for plotting purposes
        results = grid_search.cv_results_
        self.hyperparam_results = {
            'params': results['params'],
            'mean_train_score': results['mean_train_score'],
            'mean_test_score': results['mean_test_score']
        }

        # Evaluate on validation data
        eval_accuracy = accuracy_score(eval_y, self.model.predict(eval_X))
        print(f"Validation Accuracy with Best Parameters: {eval_accuracy:.4f}")

    def plot_hyperparam_vs_accuracy(self, hyperparam_filter_key: str, hyperparam_filter_value: Any) -> None:
        """
        Plot training and evaluation accuracy as a function of C, assuming there are multiple hyperparameters.
        The plot will focus only on C, and filter out other hyperparameters based on the given key and value.

        Parameters:
        - hyperparam_filter_key (str): The name of the hyperparameter to filter by (e.g., 'penalty' or 'kernel').
        - hyperparam_filter_value (Any): The value of the hyperparameter to filter by (e.g., 'l2' or 'rbf').
        """
        if not self.hyperparam_results:
            raise ValueError("No hyperparameter results found. Call find_best_params first.")

        # Extracting the relevant hyperparameter results for plotting
        c_values = []
        train_accuracies = []
        eval_accuracies = []

        for param, train_acc, eval_acc in zip(self.hyperparam_results['params'], 
                                                self.hyperparam_results['mean_train_score'], 
                                                self.hyperparam_results['mean_test_score']):
            # Only keep those configurations with the specified hyperparameter filter
            if param.get(hyperparam_filter_key, None) == hyperparam_filter_value:
                c_values.append(param['C'])
                train_accuracies.append(train_acc)
                eval_accuracies.append(eval_acc)

        if not c_values:
            raise ValueError(f"No results found for {hyperparam_filter_key}='{hyperparam_filter_value}'.")

        # Plot the results
        plt.figure()
        plt.plot(c_values, train_accuracies, label='Training Accuracy', marker='o')
        plt.plot(c_values, eval_accuracies, label='Testing Accuracy', marker='o')
        plt.xscale('log')  # Assuming C is on a large scale
        plt.xlabel('Log C Value')
        plt.ylabel('Accuracy')
        plt.title(f'Accuracy vs. C ({hyperparam_filter_key} = {hyperparam_filter_value})')
        plt.legend()
        plt.grid()
        plt.show()

    def plot_roc_curve(self, train_X: np.ndarray, train_y: np.ndarray, test_X: np.ndarray, test_y: np.ndarray) -> None:
        """
        Plot the ROC curve for the trained model on the test set.

        Parameters:
        - train_X (np.ndarray): Training features.
        - train_y (np.ndarray): Training labels.
        - test_X (np.ndarray): Test features.
        - test_y (np.ndarray): Test labels.
        """
        if self.model is None:
            raise ValueError("Model not trained. Call find_best_params first.")

        # Assuming self.model is already trained and test_X, test_y are the test data
        y_probs = self.model.decision_function(test_X)  # For classifiers with decision_function
        fpr, tpr, _ = roc_curve(test_y, y_probs)

        # Calculating the Area Under the Curve (AUC)
        roc_auc = auc(fpr, tpr)

        # Plotting the ROC curve
        plt.figure()
        plt.plot(fpr, tpr, label=f'ROC curve (area = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='gray', linestyle='--')  # Plotting the random guess line
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid()
        plt.show()

    def plot_accuracy_vs_samples(self, train_X: np.ndarray, train_y: np.ndarray, test_X: np.ndarray, test_y: np.ndarray) -> None:
        """
        Plot accuracy vs. number of samples using the test set, including:
        - Total accuracy
        - Class-wise accuracy for each class (6 and 9).

        Parameters:
        - train_X (np.ndarray): Training features.
        - train_y (np.ndarray): Training labels.
        - test_X (np.ndarray): Test features.
        - test_y (np.ndarray): Test labels.
        """
        if self.model is None:
            raise ValueError("Model not trained. Call find_best_params first.")

        sample_sizes = np.linspace(10, len(train_X), 10, dtype=int)
        total_accuracies = []
        class_accuracies_6 = []
        class_accuracies_9 = []

        for size in sample_sizes:
            subset_X, subset_y = train_X[:size], train_y[:size]
            self.model.fit(subset_X, subset_y)
            y_pred = self.model.predict(test_X)

            # Calculate total accuracy
            total_accuracy = accuracy_score(test_y, y_pred)
            total_accuracies.append(total_accuracy)

            # Calculate class-wise accuracies
            mask_6 = test_y == -1  # Class 6 corresponds to -1
            mask_9 = test_y == 1   # Class 9 corresponds to 1

            class_accuracy_6 = accuracy_score(test_y[mask_6], y_pred[mask_6])
            class_accuracy_9 = accuracy_score(test_y[mask_9], y_pred[mask_9])

            class_accuracies_6.append(class_accuracy_6)
            class_accuracies_9.append(class_accuracy_9)

        # Plot the accuracies
        plt.figure()
        plt.plot(sample_sizes, total_accuracies, label='Total Accuracy', marker='o')
        plt.plot(sample_sizes, class_accuracies_6, label='Class 6 Accuracy', marker='o')
        plt.plot(sample_sizes, class_accuracies_9, label='Class 9 Accuracy', marker='o')

        plt.xlabel('Number of Samples')
        plt.ylabel('Accuracy')
        plt.title('Accuracy vs. Number of Samples')
        plt.legend()
        plt.grid()
        plt.show()
        
        # Print final accuracy results
        print("\nFinal Accuracy Results:")
        print(f"Total Accuracy: {total_accuracies[-1]:.4f}")
        print(f"Class 6 Accuracy: {class_accuracies_6[-1]:.4f}")
        print(f"Class 9 Accuracy: {class_accuracies_9[-1]:.4f}")
        print()

    def print_classification_report(self, test_X: np.ndarray, test_y: np.ndarray) -> None:
        """
        Print the classification report for the trained model on the test set.

        Parameters:
        - test_X (np.ndarray): Test features.
        - test_y (np.ndarray): Test labels.
        """
        if self.model is None:
            raise ValueError("Model not trained. Call find_best_params first.")
        
        y_pred = self.model.predict(test_X)
        report = classification_report(test_y, y_pred, digits=4)
        print("Classification Report:\n", report)
