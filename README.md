# KNN Classification (Heart Disease Dataset)

## Objective

The aim of this is to understand and implement the **K-Nearest Neighbors (KNN)** algorithm for a real-world classification problem using the **Heart Disease dataset**. It demonstrates data preprocessing, model training, evaluation, and visualization.

---

## What Was Done

1. **Dataset Selection and Preprocessing**

   * Used a **Heart Disease dataset** containing 14 features such as age, sex, chest pain type, cholesterol level, and resting blood pressure.
   * The target variable (`target`) indicates whether a patient is likely to have heart disease (1 = disease, 0 = no disease).
   * Features were **normalized using StandardScaler** to bring all variables to a similar scale, which is important for distance-based algorithms like KNN.

2. **Model Training with KNN**

   * Implemented the **KNeighborsClassifier** from `scikit-learn`.
   * Trained the model with **different values of K (3, 5, 7)** to compare performance.

3. **Model Evaluation**

   * Evaluated the trained models using **accuracy score**.
   * Generated and saved **confusion matrices** for each K value to visualize classification performance.

4. **Visualization of Decision Boundaries**

   * For better understanding, **decision boundaries** were plotted using only the first two features of the dataset.
   * Decision boundaries were visualized for **k=3 and k=7** to see how KNN separates classes at different neighborhood sizes.

---

## Structure

```
KNN_Classification_HeartDisease/
│
├── data/
│   └── heart.csv                # Heart disease dataset
│
├── src/
│   └── knn_task.py              # Source code for training and evaluation
│
├── output/
│   ├── confusion_matrix_k3.png  # Confusion matrix for K=3
│   ├── confusion_matrix_k5.png  # Confusion matrix for K=5
│   ├── confusion_matrix_k7.png  # Confusion matrix for K=7
│   ├── decision_boundary_k3.png # Decision boundary plot for K=3
│   ├── decision_boundary_k7.png # Decision boundary plot for K=7
│   └── results.txt              # Accuracy results for each K
│
├── README.md                    # Project explanation and instructions
└── requirements.txt             # Dependencies
```

---

## Results

* Accuracy for different K values is saved in `output/results.txt`.
* Confusion matrices provide a detailed breakdown of predictions.
* Decision boundary plots help visualize how the KNN classifier separates classes when using two features.

---

## Usage

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Run the project:

   ```bash
   cd src
   python knn_task.py
   ```

3. Check the `output/` folder for:

   * Accuracy results
   * Confusion matrix images
   * Decision boundary plots

---

## Dependencies

* `pandas`
* `scikit-learn`
* `matplotlib`

---
