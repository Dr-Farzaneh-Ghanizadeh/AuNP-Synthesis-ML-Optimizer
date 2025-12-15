import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, Any, Optional

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Configuration for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

class NanoparticleDataGenerator:
    """
    Handles the generation of synthetic data mimicking Gold Nanoparticle synthesis.
    Simulation based on Citrate Reduction method dynamics.
    """
    def __init__(self, num_samples: int = 600):
        self.num_samples = num_samples

    def _calculate_size(self, citrate: np.ndarray, haucl4: np.ndarray, 
                       temp: np.ndarray, time: np.ndarray, ph: np.ndarray) -> np.ndarray:
        """Mathematical model for particle size estimation."""
        # Baseline formula derived from experimental observations
        size = (
            80 - 200 * citrate +
            1500 * haucl4 -
            0.5 * (temp - 60) ** 2 / 10 +
            30 + 0.2 * time +
            5 * (ph - 8) ** 2 / 2 +
            np.random.normal(0, 5, self.num_samples)
        )
        
        # Apply physical constraints (Edge Cases)
        # Particles cannot be too small or excessively large in this synthesis method
        size[size < 10] = 10 + np.random.uniform(0, 5, np.sum(size < 10))
        size[size > 150] = 150 - np.random.uniform(0, 5, np.sum(size > 150))
        return size

    def generate(self) -> pd.DataFrame:
        """Generates the full dataset with features and target."""
        citrate = np.random.uniform(0.01, 0.1, self.num_samples)
        haucl4 = np.random.uniform(0.001, 0.01, self.num_samples)
        temp = np.random.uniform(25, 100, self.num_samples)
        time = np.random.uniform(5, 60, self.num_samples)
        ph = np.random.uniform(6, 10, self.num_samples)

        particle_size = self._calculate_size(citrate, haucl4, temp, time, ph)

        return pd.DataFrame({
            'Citrate_Concentration_mM': citrate,
            'HAuCl4_Concentration_mM': haucl4,
            'Reaction_Temperature_C': temp,
            'Reaction_Time_min': time,
            'pH_Value': ph,
            'Average_Particle_Size_nm': particle_size
        })

class ModelTrainer:
    """
    Manages the Machine Learning pipeline, training, and evaluation.
    """
    def __init__(self, data: pd.DataFrame, target_col: str):
        self.X = data.drop(target_col, axis=1)
        self.y = data[target_col]
        self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=RANDOM_SEED
        )
        self.best_models = {}

    def _get_pipelines(self) -> Dict[str, Dict]:
        """Defines the regression models and their hyperparameter grids."""
        return {
            'Linear Regression': {
                'pipeline': Pipeline([('scaler', StandardScaler()), ('regressor', LinearRegression())]),
                'params': {}
            },
            'KNN': {
                'pipeline': Pipeline([('scaler', StandardScaler()), ('regressor', KNeighborsRegressor())]),
                'params': {'regressor__n_neighbors': [3, 5, 7, 11], 'regressor__weights': ['distance']}
            },
            'Random Forest': {
                'pipeline': Pipeline([('scaler', StandardScaler()), ('regressor', RandomForestRegressor(random_state=RANDOM_SEED))]),
                'params': {'regressor__n_estimators': [100, 200], 'regressor__max_depth': [10, 20]}
            },
            'SVR': {
                'pipeline': Pipeline([('scaler', StandardScaler()), ('regressor', SVR())]),
                'params': {'regressor__kernel': ['rbf'], 'regressor__C': [10, 100], 'regressor__gamma': ['scale']}
            },
            'MLP (Neural Net)': {
                'pipeline': Pipeline([('scaler', StandardScaler()), ('regressor', MLPRegressor(max_iter=50000, random_state=RANDOM_SEED))]),
                'params': {
                    'regressor__hidden_layer_sizes': [(50,), (100,), (50, 50)], 
                    'regressor__activation': ['relu', 'tanh'],
                    'regressor__alpha': [0.001, 0.01]
                }
            }
        }
    
    def run_experiments(self) -> Dict[str, Any]:
        """Runs GridSearchCV for all defined models."""
        pipelines = self._get_pipelines()
        best_overall_rmse = float('inf')
        best_overall_model = None
        results_summary = {}

        print(f"Starting training on {len(pipelines)} algorithms...")
        
        for name, config in pipelines.items():
            print(f" --> Optimizing {name}...")
            grid = GridSearchCV(
                config['pipeline'], 
                config['params'], 
                cv=5, 
                scoring='neg_mean_squared_error', 
                n_jobs=-1
            )
            grid.fit(self.x_train, self.y_train)
            
            # Evaluation
            y_pred = grid.best_estimator_.predict(self.x_test)
            rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
            r2 = r2_score(self.y_test, y_pred)
            mape = mean_absolute_percentage_error(self.y_test, y_pred) * 100
            
            results_summary[name] = {'RMSE': rmse, 'R2': r2, 'MAPE': mape, 'Model': grid.best_estimator_}
            
            if rmse < best_overall_rmse:
                best_overall_rmse = rmse
                best_overall_model = name
                self.best_y_pred = y_pred

        print("\nOptimization Complete.")
        return results_summary, best_overall_model

    def plot_results(self, model_name: str, y_pred: np.ndarray):
        """Visualizes the prediction accuracy vs actual values."""
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x=self.y_test, y=y_pred, alpha=0.7, edgecolor='k')
        
        # Ideal line
        min_val, max_val = self.y_test.min(), self.y_test.max()
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal Fit (y=x)')
        
        plt.xlabel('Actual Particle Size (nm)', fontsize=12)
        plt.ylabel(f'Predicted by {model_name} (nm)', fontsize=12)
        plt.title(f'Model Evaluation: {model_name}\nTarget: Gold Nanoparticle Size', fontsize=14)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig("prediction_plot.png", dpi=300) # Save for README
        plt.show()

if __name__ == "__main__":
    # 1. Data Generation Phase
    print("--- 1. Synthesizing Nanoparticle Data ---")
    generator = NanoparticleDataGenerator(num_samples=600)
    df = generator.generate()
    print(f"Data generated: {df.shape}")
    
    # 2. Training Phase
    print("\n--- 2. Initializing AI Training Pipeline ---")
    trainer = ModelTrainer(df, target_col='Average_Particle_Size_nm')
    results, best_model_name = trainer.run_experiments()
    
    # 3. Report Phase
    best_metrics = results[best_model_name]
    print(f"\n🏆 Best Model Identified: {best_model_name}")
    print(f"   RMSE: {best_metrics['RMSE']:.4f} nm")
    print(f"   R² Score: {best_metrics['R2']:.4f}")
    print(f"   MAPE: {best_metrics['MAPE']:.2f}%")
    
    # 4. Visualization
    trainer.plot_results(best_model_name, trainer.best_y_pred)