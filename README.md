# 🧪 Synthetic Data Generation (GMM + GAN for Tabular Data)

## 📌 Overview

This project generates synthetic tabular data using two different approaches:

1. Gaussian Mixture Model (GMM) – Probabilistic modeling  
2. Generative Adversarial Network (GAN) – Deep Learning-based generation  

The script produces two synthetic datasets:

- synthetic_gmm.csv  
- synthetic_gan.csv  

This project is useful for data augmentation, privacy-preserving ML, and generative modeling experiments.

---

## 🚀 Key Features

✔ Standard scaling for numerical stability  
✔ GMM-based probabilistic data generation  
✔ GAN-based deep learning synthetic data  
✔ Target column reattached to synthetic data  
✔ Saves two synthetic datasets  

---

## 🛠 Technologies Used

- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- PyTorch  

---

## 📂 Workflow

### 1️⃣ Load Dataset

User inputs:

- CSV file path  
- Target column  

The script separates:

- Features (X)  
- Target (y)  

Only numerical columns are used for synthetic feature generation.

---

## 📊 Part 1: Gaussian Mixture Model (GMM)

Uses:

```python
GaussianMixture(n_components=5)
```

### Steps:

1. Scale numeric features using StandardScaler  
2. Fit GMM to the scaled data  
3. Sample synthetic data points  
4. Inverse transform back to original scale  
5. Randomly assign target values  
6. Save as:

```
synthetic_gmm.csv
```

This method models the data as a mixture of Gaussian distributions.

---

## 🤖 Part 2: Generative Adversarial Network (GAN)

### Architecture

### Generator
Noise (16-dim) → 128 → 256 → Output (data_dim)

### Discriminator
Input → 256 → 128 → 1 (Sigmoid)

### Training Details

- Loss: Binary Cross Entropy (BCELoss)  
- Optimizer: Adam  
- Epochs: 2000  
- Adversarial training between Generator and Discriminator  

Training logs are printed every 500 epochs.

After training:

1. Generate synthetic samples from noise  
2. Convert back to original scale  
3. Randomly assign target values  
4. Save as:

```
synthetic_gan.csv
```

---

## 📦 Installation

Install dependencies:

```bash
pip install pandas numpy scikit-learn torch
```

---

## ▶️ How to Run

```bash
python your_script_name.py
```

Then enter:

- CSV file path  
- Target column name  

---

## 📁 Output Files

- synthetic_gmm.csv → Generated using Gaussian Mixture Model  
- synthetic_gan.csv → Generated using GAN  

---

## 🎯 Use Cases

- Data augmentation  
- Privacy-preserving ML  
- Imbalanced dataset expansion  
- Synthetic dataset research  
- Generative AI practice  

---

## 📈 What This Project Demonstrates

- Classical probabilistic generative modeling (GMM)  
- Deep learning generative modeling (GAN)  
- Scaling and inverse transformations  
- Adversarial training in PyTorch  
- Tabular data generation techniques  

---

## 👨‍💻 Author

Built as part of advanced Generative AI experimentation on tabular data.

If you found this helpful, consider starring the repository ⭐
