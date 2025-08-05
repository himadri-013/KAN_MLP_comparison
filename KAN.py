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

    # Min-Max Scaling
    min_vals = np.min(X, axis=0)
    max_vals = np.max(X, axis=0)
    range_vals = max_vals - min_vals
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

    # Shuffle final train and test sets
    train_perm = np.random.permutation(len(X_train))
    test_perm = np.random.permutation(len(X_test))

    return X_train[train_perm], X_test[test_perm], y_train[train_perm], y_test[test_perm]

# ==============================================================================
# 2. KAN Core Components
# ==============================================================================

def B_spline(x, j, interval, k):
    """B-spline basis function."""
    if k == 0:
        return 1.0 if j * interval <= x < (j + 1) * interval else 0.0
    else:
        term1, term2 = 0.0, 0.0
        if k != 0:
            term1 = ((x / interval - j) / k) * B_spline(x, j, interval, k - 1)
            term2 = (((j + k + 1) - x / interval) / k) * B_spline(x, j + 1, interval, k - 1)
        return term1 + term2

def B_spline_derivative(x, j, interval, k):
    """Derivative of the B-spline basis function."""
    if k * interval == 0: return 0.0
    factor = k / (k * interval)
    term1 = B_spline(x, j, interval, k - 1)
    term2 = -B_spline(x, j + 1, interval, k - 1)
    return factor * (term1 + term2)

def S_spline(x, k, interval, n_splines, coeffs):
    """Spline function: a weighted sum of B-spline basis functions."""
    return sum(coeffs[j] * B_spline(x, j, interval, k) for j in range(n_splines))

def sigmoid(x):
    """The sigmoid activation function."""
    return 1 / (1 + np.exp(-x))

# ==============================================================================
# 3. KAN Network Architecture
# ==============================================================================

class KAN:
    def __init__(self, d, c, h, spline_order=3, n_spline_points=12, interval=0.1):
        self.d = d
        self.c = c
        self.h = h
        self.spline_order = spline_order
        self.n_spline_points = n_spline_points
        self.interval = interval
        self.imc, self.moc = self._initialize_weights()

    def _initialize_weights(self):
        imc = np.random.rand(self.h, self.d, self.n_spline_points)
        moc = np.random.rand(self.c, self.h, self.n_spline_points)
        return imc, moc

    def forward_pass(self, x_sample):
        u1 = np.zeros(self.h)
        for j in range(self.h):
            for i in range(self.d):
                u1[j] += S_spline(x_sample[i], self.spline_order, self.interval, self.n_spline_points, self.imc[j, i, :])
        activated_u1 = sigmoid(u1)
        u2 = np.zeros(self.c)
        for k in range(self.c):
            for j in range(self.h):
                u2[k] += S_spline(activated_u1[j], self.spline_order, self.interval, self.n_spline_points, self.moc[k, j, :])
        v2 = sigmoid(u2)
        return u1, u2, v2

    def _update_moc(self, eta, y_sample, u1, u2, v2):
        error = y_sample - v2
        sigmoid_deriv_u2 = v2 * (1 - v2)
        common_term = error * sigmoid_deriv_u2
        activated_u1 = sigmoid(u1)
        b_spline_values = np.array([[B_spline(activated_u1[j], k, self.interval, self.spline_order)
                                     for k in range(self.n_spline_points)]
                                     for j in range(self.h)])
        delta_moc = common_term[:, np.newaxis, np.newaxis] * b_spline_values[np.newaxis, :, :]
        self.moc += eta * delta_moc

    def _update_imc(self, eta, y_sample, u1, u2, v2, x_sample):
        func_u1 = sigmoid(u1)
        func_u1_deriv = func_u1 * (1 - func_u1)
        output_error = (y_sample - v2) * sigmoid(u2) * (1 - sigmoid(u2))
        B_values = np.array([[B_spline(x_sample[j], k, self.interval, self.spline_order)
                              for k in range(self.n_spline_points)]
                              for j in range(self.d)])
        deriv_B_values = np.array([[B_spline_derivative(func_u1[j2], m, self.interval, self.spline_order)
                                    for m in range(self.n_spline_points)]
                                    for j2 in range(self.h)])
        delta_imc = np.zeros_like(self.imc)
        for cl1 in range(self.c):
            b_terms = self.moc[cl1, :, :] * deriv_B_values * func_u1_deriv[:, np.newaxis]
            b_sum = np.sum(b_terms)
            contribution = (b_sum * B_values[np.newaxis, :, :] * output_error[cl1])
            delta_imc += contribution
        self.imc += eta * delta_imc

    def train(self, X_train, y_train_ohe, eta, log_interval=10, target = 0.05):
        num_samples = X_train.shape[0]
        epoch = 0
        while True :
            total_error = 0
            # Shuffle data within each epoch for better training
            permutation = np.random.permutation(num_samples)
            X_train_shuffled = X_train[permutation]
            y_train_ohe_shuffled = y_train_ohe[permutation]
            for n in range(num_samples):
                x_sample = X_train_shuffled[n]
                y_sample = y_train_ohe_shuffled[n]
                u1, u2, v2 = self.forward_pass(x_sample)
                total_error += np.sum((y_sample - v2) ** 2) / 2
                self._update_moc(eta, y_sample, u1, u2, v2)
                self._update_imc(eta, y_sample, u1, u2, v2, x_sample)
            avg_error = total_error / num_samples
            if epoch % log_interval == 0 :
                print(f"Epoch: {epoch:4d}, Average Error: {avg_error:.6f}")
            epoch = epoch + 1 
            if avg_error < target:
                print("Loss has converged!")
                break

    def evaluate(self, X_test, y_test_ohe):
        num_samples = X_test.shape[0]
        correct_predictions = 0
        confusion_matrix = np.zeros((self.c, self.c), dtype=int)
        for n in range(num_samples):
            x_sample = X_test[n]
            y_actual_idx = np.argmax(y_test_ohe[n])
            _, _, v2 = self.forward_pass(x_sample)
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
    Plots the decision boundary for a trained KAN model.
    This function only works for datasets with exactly 2 features.
    """
    if X.shape[1] != 2:
        print("\nDecision boundary visualization is only available for datasets with 2 features.")
        return

    print("\n4. Generating decision boundary plot...")
    # Create a mesh to plot in
    x_min, x_max = -2, 3
    y_min, y_max = -2, 3
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05),
                         np.arange(y_min, y_max, 0.05))

    # Predict the class for each point in the grid
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    Z = []
    for point in grid_points:
        _, _, v2 = model.forward_pass(point)
        Z.append(np.argmax(v2))
    Z = np.array(Z).reshape(xx.shape)

    # Create the plot
    plt.figure(figsize=(10, 8))
    plt.pcolormesh(xx, yy, Z, cmap=plt.cm.RdYlBu, shading='auto', alpha=0.4)
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, s=25, edgecolor='k', cmap=plt.cm.RdYlBu)

    plt.xlabel(feature_names[0])
    plt.ylabel(feature_names[1])
    plt.title('KAN Decision Boundary on Test Data')
    
    # Create a legend
    handles, _ = scatter.legend_elements()
    class_labels = [f'Class {int(l)}' for l in np.unique(y)]
    plt.legend(handles, class_labels, title="Classes")
    
    plt.show()


# ==============================================================================
# 5. Main Execution
# ==============================================================================

if __name__ == '__main__':
    # --- Hyperparameters ---
    FILE_PATH = "D:\\ISI Internship\\Classification Datasets\\uniform_non_overlap\\1500 points dataset\\unifrom_non_overlap_1500_points.csv"
    TARGET_COLUMN = 'class'
    TEST_SPLIT_SIZE = 0.2
    LEARNING_RATE = 0.05
    RANDOM_SEED = 42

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

        # --- 3. Initialize and Train KAN ---
        print("\n3. Initializing and training the KAN model...")
        h = 2 * d + 1
        kan_model = KAN(d=d, c=c, h=h)
        kan_model.train(
            X_train,
            y_train_ohe,
            eta=LEARNING_RATE,
            log_interval=1,
            target = 0.01
        )

        # --- 4. Evaluate the Model ---
        kan_model.evaluate(X_test, y_test_ohe)
        
        # --- 5. Visualize Decision Boundary ---
        # Note: This will only work if your dataset has 2 features.
        plot_decision_boundary(kan_model, X_test, y_test, feature_names)

