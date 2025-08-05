import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# 1. Data Handling & Preprocessing 
# ==============================================================================

def load_and_prepare_data(filepath, target_column_name, feature_columns=None):
    """
    Loads data, separates features and target, and scales features using Min-Max normalization.
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: The file was not found at {filepath}")
        return None, None, None

    if feature_columns is None:
        feature_columns = [col for col in df.columns if col != target_column_name]

    X = df[feature_columns].values
    y = df[target_column_name].values

    # Min-Max Scaling for feature normalization
    min_vals = np.min(X, axis=0)
    max_vals = np.max(X, axis=0)
    range_vals = max_vals - min_vals
    # Avoid division by zero if a feature has no range
    range_vals[range_vals == 0] = 1
    X_scaled = (X - min_vals) / range_vals

    return X_scaled, y, feature_columns


def one_hot_encode(y, num_classes=None):
    """
    Performs one-hot encoding on a target vector.
    """
    if num_classes is None:
        num_classes = len(np.unique(y))

    y_int = y.astype(int)
    one_hot_matrix = np.zeros((y.shape[0], num_classes))
    one_hot_matrix[np.arange(y.shape[0]), y_int] = 1

    return one_hot_matrix

def stratified_split(X, y, test_size=0.3, random_state=None):
    """
    Manually performs a stratified train-test split, preserving class distribution.
    """
    if random_state is not None:
        np.random.seed(random_state)

    X = np.array(X)
    y = np.array(y)
    unique_classes = np.unique(y)

    X_train, X_test, y_train, y_test = [], [], [], []

    for cls in unique_classes:
        cls_indices = np.where(y == cls)[0]
        np.random.shuffle(cls_indices)

        n_test = int(len(cls_indices) * test_size)
        test_idx = cls_indices[:n_test]
        train_idx = cls_indices[n_test:]

        X_train.append(X[train_idx])
        y_train.append(y[train_idx])
        X_test.append(X[test_idx])
        y_test.append(y[test_idx])

    X_train = np.vstack(X_train)
    y_train = np.concatenate(y_train)
    X_test = np.vstack(X_test)
    y_test = np.concatenate(y_test)

    # Shuffle final train and test sets to ensure random order during training
    train_perm = np.random.permutation(len(X_train))
    test_perm = np.random.permutation(len(X_test))

    return X_train[train_perm], X_test[test_perm], y_train[train_perm], y_test[test_perm]

# ==============================================================================
# 2. MLP Core Components 
# ==============================================================================

def sigmoid(x):
    """The sigmoid activation function."""
    # Use np.clip to prevent overflow in np.exp
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def sigmoid_derivative(x):
    """Derivative of the sigmoid function."""
    s = sigmoid(x)
    return s * (1 - s)

def mean_squared_error_loss(y_true, y_pred):
    """
    Calculates the mean squared error loss.
    """
    return np.mean((y_true - y_pred) ** 2)

# ==============================================================================
# 3. MLP Network Architecture 
# ==============================================================================

class MLP:
    """
    A single-hidden-layer Multi-Layer Perceptron for classification,
    using sigmoid activation for both hidden and output layers.
    """
    def __init__(self, d, c, h):
        """
        Initializes the MLP.
        d: number of input features
        c: number of output classes
        h: number of neurons in the hidden layer
        """
        self.d = d
        self.c = c
        self.h = h
        self.W1, self.b1, self.W2, self.b2 = self._initialize_weights()

    def _initialize_weights(self):
        """
        Initializes weights and biases for the hidden and output layers.
        """
        # Weights from input to hidden layer
        W1 = np.random.randn(self.d, self.h) * 0.01
        b1 = np.zeros((1, self.h))
        # Weights from hidden to output layer
        W2 = np.random.randn(self.h, self.c) * 0.01
        b2 = np.zeros((1, self.c))
        return W1, b1, W2, b2

    def forward_pass(self, x_sample):
        """
        Performs a forward pass through the network.
        Returns activations from both layers, needed for backpropagation.
        """
        x_sample = x_sample.reshape(1, -1)

        # Hidden layer with sigmoid activation
        self.z1 = np.dot(x_sample, self.W1) + self.b1
        self.a1 = sigmoid(self.z1)

        # Output layer with sigmoid activation
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = sigmoid(self.z2)

        return self.a1, self.a2

    def predict(self, x_sample):
        """
        Makes a prediction for a given sample, returns the final sigmoid outputs.
        """
        _, a2 = self.forward_pass(x_sample)
        return a2

    def _update_weights(self, eta, y_sample, x_sample):
        """
        Performs backpropagation and updates the network's weights and biases
        using Mean Squared Error as the loss function.
        """
        x_sample = x_sample.reshape(1, -1)
        y_sample = y_sample.reshape(1, -1)

        # --- Calculate Gradients ---
        # Error at the output layer (for MSE loss with sigmoid activation)
        error = self.a2 - y_sample
        delta2 = error * sigmoid_derivative(self.z2)

        # Gradients for output layer weights and biases
        dW2 = np.dot(self.a1.T, delta2)
        db2 = np.sum(delta2, axis=0, keepdims=True)

        # Propagate error to the hidden layer
        delta1 = np.dot(delta2, self.W2.T) * sigmoid_derivative(self.z1)

        # Gradients for hidden layer weights and biases
        dW1 = np.dot(x_sample.T, delta1)
        db1 = np.sum(delta1, axis=0, keepdims=True)

        # --- Update Weights and Biases ---
        self.W1 -= eta * dW1
        self.b1 -= eta * db1
        self.W2 -= eta * dW2
        self.b2 -= eta * db2

    def train(self, X_train, y_train_ohe, eta, epochs, log_interval=10, target_loss=0.01):
        """
        Trains the MLP using stochastic gradient descent and Mean Squared Error loss.
        """
        num_samples = X_train.shape[0]
        history = []

        for epoch in range(epochs):
            total_loss = 0
            permutation = np.random.permutation(num_samples)
            X_train_shuffled = X_train[permutation]
            y_train_ohe_shuffled = y_train_ohe[permutation]

            for n in range(num_samples):
                x_sample = X_train_shuffled[n]
                y_sample = y_train_ohe_shuffled[n]

                # Forward pass
                _, a2 = self.forward_pass(x_sample)

                # Accumulate loss (using MSE)
                total_loss += mean_squared_error_loss(y_sample, a2)

                # Backward pass and weight update
                self._update_weights(eta, y_sample, x_sample)

            avg_loss = total_loss / num_samples
            history.append(avg_loss)

            if epoch % log_interval == 0:
                print(f"Epoch: {epoch:4d}, Average Loss: {avg_loss:.6f}")

            if avg_loss < target_loss:
                print(f"Target loss of {target_loss} reached. Stopping training.")
                break
        return history


    def evaluate(self, X_test, y_test_ohe):
        """
        Evaluates the model's performance on the test set.
        """
        num_samples = X_test.shape[0]
        correct_predictions = 0
        confusion_matrix = np.zeros((self.c, self.c), dtype=int)

        for n in range(num_samples):
            x_sample = X_test[n]
            y_actual_idx = np.argmax(y_test_ohe[n])

            # Get prediction from the network
            v2 = self.predict(x_sample)
            y_pred_idx = np.argmax(v2)

            if y_pred_idx == y_actual_idx:
                correct_predictions += 1
            confusion_matrix[y_actual_idx, y_pred_idx] += 1

        accuracy = (correct_predictions / num_samples) * 100
        print("\n--- Model Evaluation ---")
        print(f"Accuracy: {accuracy:.2f}% ({correct_predictions}/{num_samples})")
        print("Confusion Matrix:")
        print(confusion_matrix)

# ==============================================================================
# 4. Visualization 
# ==============================================================================

def plot_decision_boundary(model, X, y, feature_names):
    """
    Plots the decision boundary for a trained MLP model.
    This function only works for datasets with exactly 2 features.
    """
    if X.shape[1] != 2:
        print("\nDecision boundary visualization is only available for datasets with 2 features.")
        return

    print("\nGenerating decision boundary plot...")
    # Create a mesh to plot in
    x_min, x_max = -2, 3
    y_min, y_max = -2, 3
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))

    # Predict the class for each point in the grid
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    Z = []
    for point in grid_points:
        # Use the model's predict method
        v2 = model.predict(point)
        Z.append(np.argmax(v2))
    Z = np.array(Z).reshape(xx.shape)

    # Create the plot
    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, cmap=plt.cm.RdYlBu, alpha=0.6)
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, s=30, edgecolor='k', cmap=plt.cm.RdYlBu)

    plt.xlabel(feature_names[0])
    plt.ylabel(feature_names[1])
    plt.title('MLP Decision Boundary on Test Data')

    # Create a legend
    handles, _ = scatter.legend_elements()
    class_labels = [f'Class {int(l)}' for l in np.unique(y)]
    plt.legend(handles, class_labels, title="Classes")

    plt.show()


# ==============================================================================
# 5. Main Execution (Modified for Sigmoid/MSE)
# ==============================================================================

if __name__ == '__main__':
    # --- Hyperparameters ---
    FILE_PATH = "D:\\ISI Internship\\Classification Datasets\\uniform_non_overlap\\1500 points dataset\\unifrom_non_overlap_1500_points.csv"
    TARGET_COLUMN = "class"
    
    TEST_SPLIT_SIZE = 0.2
    LEARNING_RATE = 0.05 # Learning rate might need to be higher for MSE
    EPOCHS = 2000
    RANDOM_SEED = 42
    TARGET_LOSS = 0.01 # Target loss adjusted for MSE

    # --- 1. Load and Process Data ---
    print("1. Loading and preprocessing data...")
    X, y, feature_names = load_and_prepare_data(FILE_PATH, TARGET_COLUMN)

    if X is not None:
        d = X.shape[1]
        c = len(np.unique(y))

        # --- 2. Split and Encode Data ---
        print("2. Splitting data into training and testing sets...")
        X_train, X_test, y_train, y_test = stratified_split(
            X, y, test_size=TEST_SPLIT_SIZE, random_state=RANDOM_SEED
        )
        y_train_ohe = one_hot_encode(y_train, c)
        y_test_ohe = one_hot_encode(y_test, c)
        print(f"   - Features (d): {d}")
        print(f"   - Classes (c): {c}")
        print(f"   - Training samples: {X_train.shape[0]}")
        print(f"   - Testing samples: {X_test.shape[0]}")

        # --- 3. Initialize and Train MLP ---
        print("\n3. Initializing and training the MLP model...")
        h = int(np.ceil(np.sqrt(d * c)))
        print(f"   - Hidden layer size (h): {h}")

        mlp_model = MLP(d=d, c=c, h=h)
        mlp_model.train(
            X_train,
            y_train_ohe,
            eta=LEARNING_RATE,
            epochs=EPOCHS,
            log_interval=100,
            target_loss=TARGET_LOSS
        )

        # --- 4. Evaluate the Model ---
        mlp_model.evaluate(X_test, y_test_ohe)

        # --- 5. Visualize Decision Boundary ---
        if d == 2:
            plot_decision_boundary(mlp_model, X_test, y_test, feature_names)
        else:
            print("\nCannot plot decision boundary for data with more than 2 features.")
