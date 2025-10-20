"""
Main training pipeline with automatic hyperparameter optimization
"""

import torch
from pathlib import Path
import json
from datetime import datetime

from config import Config
from hyperopt import HyperparameterOptimizer


def main():
    """Main training pipeline"""
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load configuration
    config = Config()
    print("Configuration loaded")
    
    # Set random seeds
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    print("\n" + "="*50)
    print("Starting Hyperparameter Optimization")
    print("Number of trials: 50")
    print("="*50)
    
    # Run hyperparameter optimization with 50 trials
    optimizer = HyperparameterOptimizer(config, n_trials=50, device=device)
    best_params = optimizer.optimize()
    
    print("\n" + "="*50)
    print("Training Final Model with Best Parameters")
    print("="*50)
    
    # Train final model with best parameters
    model, trainer, test_results = optimizer.train_best_model(best_params)
    
    # Save final results
    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'test_loss': test_results['loss'],
        'test_rmse': test_results['rmse'],
        'best_hyperparams': best_params,
        'n_trials': 50
    }
    
    results_path = Path('final_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*50)
    print("Training Complete!")
    print(f"Final Test RMSE: {test_results['rmse']:.4f}°C")
    print(f"Results saved to {results_path}")
    print("="*50)
    
    return model, trainer, test_results


if __name__ == "__main__":
    model, trainer, results = main()