# Deep Learning Lab Experiments (CSA3007)

Five Artificial Neural Network (ANN) experiments implemented in Python using TensorFlow / Keras, completed as part of the **Deep Learning** course at **VIT Bhopal**.

| | |
|---|---|
| **Name** | Dev Patel |
| **Registration No.** | 24BAI10308 |
| **College** | VIT Bhopal |
| **Course** | Deep Learning (CSA3007) |
| **Slot** | A21 + A22 + A23 |
| **Professor** | Dr. Prakash NB |

## Experiments

| # | Experiment | Dataset | Task | Key Result |
|---|-----------|---------|------|-----------|
| 1 | Handwritten Digit Recognition | MNIST | Multiclass classification (10 classes) | Test accuracy **97.82%** |
| 2 | Email / SMS Spam Classification | SMS Spam Collection | Binary classification | Accuracy **97.76%**, Precision 94.29%, Recall 88.59% |
| 3 | House Price Prediction | California Housing | Regression | MAE **0.3692** (about $36,900), RMSE 0.5352 |
| 4 | Multiclass Flower Classification | Iris | Multiclass classification (3 classes) | Test accuracy **96.67%** |
| 5 | Effect of Hidden Layers and Hyperparameters | Breast Cancer Wisconsin | Hyperparameter study | Best test accuracy **96.49%** |

## Repository Structure

```
deep-learning-lab-experiments/
├── Deep_Learning_Experiments.ipynb   # all 5 experiments with outputs
├── results/                          # output graphs and plots
├── report/                           # full lab report (Word)
├── requirements.txt
├── LICENSE
└── README.md
```

## How to Run

### Option 1: Google Colab (recommended)
1. Open [Google Colab](https://colab.research.google.com).
2. Choose **File → Upload notebook** and select `Deep_Learning_Experiments.ipynb`
   (or **File → Open notebook → GitHub** and paste this repository's URL).
3. Run the cells from top to bottom. All datasets download automatically.

### Option 2: Run locally
```bash
git clone https://github.com/devpatelgeek/deep-learning-lab-experiments.git
cd deep-learning-lab-experiments
pip install -r requirements.txt
jupyter notebook Deep_Learning_Experiments.ipynb
```
Python 3.10 or 3.11 is recommended for TensorFlow.

## Details and Results

### Experiment 1: Handwritten Digit Recognition (MNIST)
- **Model:** 784 → Dense(128, ReLU) → Dense(64, ReLU) → Dense(10, Softmax)
- **Training:** Adam optimizer, sparse categorical cross-entropy, 10 epochs, batch size 128
- **Result:** Test accuracy 97.82%, test loss 0.0746

![MNIST training curves](results/exp1_mnist_training_curves.png)
![MNIST confusion matrix](results/exp1_mnist_confusion_matrix.png)

### Experiment 2: SMS Spam Classification
- **Features:** TF-IDF with 3,000 words
- **Model:** 3000 → Dense(64, ReLU) + Dropout(0.3) → Dense(32, ReLU) → Dense(1, Sigmoid)
- **Result:** Accuracy 97.76%, Precision 94.29%, Recall 88.59%, F1-score 91.35%

![Spam confusion matrix](results/exp2_spam_confusion_matrix.png)
![Spam training curves](results/exp2_spam_training_curves.png)

### Experiment 3: House Price Prediction (California Housing)
- **Model:** 8 → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, Linear)
- **Training:** Adam optimizer, MSE loss, 60 epochs, batch size 64
- **Result:** MAE 0.3692 (about $36,924), RMSE 0.5352 (about $53,520)

![House price results](results/exp3_house_price_plots.png)

### Experiment 4: Iris Flower Classification
- **Model:** 4 → Dense(16, ReLU) → Dense(8, ReLU) → Dense(3, Softmax), one-hot encoded labels
- **Training:** Adam optimizer, categorical cross-entropy, 100 epochs, batch size 8
- **Result:** Test accuracy 96.67%, test loss 0.0867

![Iris results](results/exp4_iris_curves_confusion.png)

### Experiment 5: Effect of Hidden Layers and Hyperparameters (Breast Cancer)
Seven configurations were compared by changing the number of layers, neurons, learning rate, batch size, epochs and dropout.

| Config | Layers x Neurons | LR | Batch | Epochs | Dropout | Test Acc |
|--------|------------------|----|-------|--------|---------|----------|
| A | 1 x 2 | 0.0005 | 32 | 50 | 0 | 0.9474 |
| B | 1 x 16 | 0.001 | 32 | 50 | 0 | 0.9649 |
| C | 3 x 64 | 0.001 | 32 | 50 | 0 | 0.9649 |
| D | 3 x 256 | 0.001 | 16 | 150 | 0 | 0.9561 |
| E | 3 x 256 | 0.001 | 16 | 150 | 0.5 | 0.9561 |
| F | 3 x 64 | 0.1 | 32 | 50 | 0 | 0.9561 |
| G | 3 x 64 | 0.001 | 256 | 50 | 0 | 0.9561 |

**Observations:** the smallest model (A) underfits, the large models (D, E) overfit without any gain in test accuracy, and the moderate models (B, C) generalise best. The test set has only 114 samples, so small differences should not be over-interpreted.

![Hyperparameter curves](results/exp5_hyperparameter_curves.png)
![Test accuracy comparison](results/exp5_test_accuracy_comparison.png)

## Technologies Used
Python, TensorFlow / Keras, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Google Colab

## Report
The complete lab report (aim, objective, results and conclusion for every experiment) is in the [`report/`](report/) folder.

## License
This project is licensed under the MIT License. See [LICENSE](LICENSE).

## Author
**Dev Patel** - 24BAI10308 - VIT Bhopal
