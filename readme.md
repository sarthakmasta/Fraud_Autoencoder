# Credit Card Fraud Detection using Autoencoder

An anomaly detection system to identify fraud credit card transactions using an unsupervised autoencoder neural network trained exclusively on normal transactions. The results are also compared with baseline supervised methods (Random Forest and Logistic Regression).

## Images

### Reconstruction Error Distribution
![Error Distribution](images/error_distribution.png)

### Recall Comparison Between the Models
![Model Comparison](images/model_comparison.png)

### ROC Curve Comparison
![ROC Curves](images/roc_curves.png)

### Training Loss
![Training Loss](images/training_loss.png)

### Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

## Dataset

**Source:** [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)  
**Size:** 284,807 transactions  
**Features:** 30 (28 PCA-transformed features + Amount + Time)  
**Classes:** 2 (Normal, Fraud)  
**Class Distribution:** 284,315 normal (99.83%) vs 492 fraud (0.17%).

## Model Architecture

Custom autoencoder with bottleneck architecture:

**Encoder (Compression):**
- Input (30) → 32 → 64 → 16
- ReLU activations
- Dropout (0.2) for regularization

**Decoder (Reconstruction):**
- Latent (16) → 64 → 32 → Output (30)
- ReLU activations
- No dropout (preserve reconstruction quality)

**Total Parameters:** 8,302

**Design Philosophy:**
- 16-dimensional bottleneck captures essential normal transaction patterns
- Model learns to reconstruct normal transactions with low error
- Fraudulent transactions produce high reconstruction errors (anomalies)

## Training

**Data splitting:**
1. Separate all normal and fraud transactions
2. Split **normal** transactions: 80% train / 10% val / 10% test
3. Split **fraud** transactions: 0% train / 50% val / 50% test
4. Combine normal + fraud for validation and test sets

**Training configuration:**
- **Loss function:** Mean Squared Error (reconstruction error)
- **Optimizer:** Adam (lr=0.001, weight_decay=1e-5)
- **Batch size:** 256
- **Epochs:** 50

## Anomaly Detection Mechanism

### Threshold-Based Classification
1. Calculate reconstruction error for each transaction:
2. Set threshold at 99th percentile of normal validation errors
3. Flag transactions with `error > threshold` as fraud
    - Normal transactions reconstruct well (low error)
    - Fraudulent transactions fail to reconstruct (high error, outside learned patterns)

### Performance on Test Set

**Autoencoder (Unsupervised):**
- Precision: 0.39
- Recall: 0.82
- F1 Score: 0.53
- ROC-AUC: 0.95

**Logistic Regression (Supervised):**
- Precision: 0.97
- Recall: 0.62
- F1 Score: 0.76
- ROC-AUC: 0.98

**Random Forest (Supervised):**
- Precision: 1.00
- Recall: 0.95
- F1 Score: 0.98
- ROC-AUC: 0.99

### Real-World Application Strategy

**Hybrid approach:**
1. **Random Forest:** Catches known fraud patterns
2. **Autoencoder:** Catches unseen/evolving fraud
3. **Combined:** Flag transaction as fraud if EITHER model triggers

## How to Run

### Prerequisites

```bash
pip install -r requirements.txt
```

You'll also need a Kaggle API key (`kaggle.json`) for dataset download.

### Running the Notebook

1. Open `credit_card_fraud_autoencoder.ipynb` in Google Colab or Jupyter
2. Upload your `kaggle.json` when prompted
3. Run all cells sequentially
4. Model trains in ~2.5 minutes on T4 GPU

## Technical Stack

- **Framework:** PyTorch
- **Dataset:** Kaggle via kagglehub
- **Visualization:** Matplotlib, Seaborn
- **ML Baselines:** scikit-learn (Logistic Regression, Random Forest)
- **Hardware:** CPU sufficient (GPU optional for faster training)

## License

This project is for educational purposes. The dataset is subject to Kaggle's licensing terms.