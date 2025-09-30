import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import numpy as np

# Load dataset
df = pd.read_csv('data/heart.csv')

X = df.drop('target', axis=1)
y = df['target']

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# Function to train and evaluate KNN
def evaluate_knn(k):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
    disp.plot()
    plt.title(f'Confusion Matrix (k={k})')
    plt.savefig(f'output/confusion_matrix_k{k}.png')
    plt.close()
    
    return acc, model

# Try different k values
results = {}
for k in [3, 5, 7]:
    acc, model = evaluate_knn(k)
    results[k] = acc

# Save results
with open('output/results.txt', 'w') as f:
    for k, acc in results.items():
        f.write(f'k={k}: Accuracy={acc:.4f}\n')

# Decision boundary visualization (first two features only)
def plot_decision_boundary(model, X, y, k):
    X_plot = X[:, :2]
    x_min, x_max = X_plot[:, 0].min() - 1, X_plot[:, 0].max() + 1
    y_min, y_max = X_plot[:, 1].min() - 1, X_plot[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                         np.arange(y_min, y_max, 0.1))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X_plot[:, 0], X_plot[:, 1], c=y, edgecolor='k')
    plt.title(f'Decision Boundary (k={k})')
    plt.savefig(f'output/decision_boundary_k{k}.png')
    plt.close()

# Re-train and plot boundaries for k=3,7 (on first two features)
for k in [3, 7]:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train[:, :2], y_train)
    plot_decision_boundary(model, X_train, y_train, k)
