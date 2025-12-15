# AuNP Synthesis ML Optimizer 🧬🤖

**Predictive Modeling of Gold Nanoparticle Size via Machine Learning**

### 📌 Project Overview
This project leverages Machine Learning to optimize the synthesis of Gold Nanoparticles (AuNPs). By analyzing synthesis parameters (concentration, temperature, pH), the model predicts the average particle size, facilitating precise control over nanomaterial properties without extensive trial-and-error experiments.

The core objective is to reduce laboratory costs and time by providing an *in-silico* simulation of the Citrate Reduction method.

### 🔬 Scientific Context & Data
The dataset consists of 600 synthetic samples simulating the chemical reduction process based on experimental kinetics.

**Input Features (X):**
* Citrate Concentration (mM)
* HAuCl4 Concentration (mM)
* Reaction Temperature (°C)
* Reaction Time (min)
* pH Value

**Target Variable (y):**
* Average Particle Size (nm)

---

### ⚙️ Methodology & Architecture
The solution is engineered as a modular Python application using **Object-Oriented Programming (OOP)** principles. It implements a rigorous comparative analysis of 5 regression algorithms using **Scikit-Learn Pipelines** to prevent data leakage.

**Models Evaluated:**
1.  Linear Regression
2.  K-Nearest Neighbors (KNN)
3.  Random Forest Regressor
4.  Support Vector Regressor (SVR)
5.  **Multi-Layer Perceptron (MLP) - *Selected Best Model***

**Optimization Technique:**
* Hyperparameter tuning via `GridSearchCV` with Cross-Validation.
* Data Standardization using `StandardScaler` (Critical for MLP convergence).

---

### 📊 Results & Performance
The **Multi-Layer Perceptron (MLP)** model, integrated with a preprocessing pipeline, achieved the highest accuracy, demonstrating the non-linear relationship between synthesis parameters and particle size.

| Metric | Score (Best Model: MLP) |
| :--- | :--- |
| **R² Score** | **0.9460** |
| **MAPE** | **5.53%** |
| **RMSE** | **5.74 nm** |

**Prediction Visualization:**
The scatter plot below demonstrates the tight correlation between Predicted vs. Actual values ($y=x$), confirming the model's reliability for experimental design.

![Prediction Plot](prediction_plot.png)
*(Scatter plot showing uniform density around the ideal prediction line)*

---

### 🚀 How to Run
This project is structured as a standalone Python script.

1.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the experiment:**
    ```bash
    python experiment.py
    ```
    *This will generate synthetic data, train the models, and output the `prediction_plot.png` evaluation chart.*


---
*Developed by Dr. Farzaneh Ghanizadeh | Specialized in Computational Chemistry & AI*
*[Verified Scientist via ORCID](https://orcid.org/0009-0000-5487-8781)*