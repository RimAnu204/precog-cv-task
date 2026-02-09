# 🧠 Precog - CNN Interpretability & Bias Analysis

A comprehensive research project investigating **spurious correlations** and **shortcut learning** in Convolutional Neural Networks. This study uses a custom Colored MNIST dataset to demonstrate how models can learn unintended biases and explores various techniques for detecting, visualizing, and mitigating these biases.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#-project-structure)
- [The Problem: Shortcut Learning](#-the-problem-shortcut-learning)
- [Tasks Overview](#-tasks-overview)
- [Dataset: Colored MNIST](#-dataset-colored-mnist)
- [Model Architecture](#-model-architecture)
- [Key Findings](#-key-findings)
- [Requirements](#-requirements)
- [Citations](#-citations)

---

## Overview

Deep neural networks often achieve high accuracy by exploiting **spurious correlations** in training data rather than learning the true underlying patterns. This project systematically investigates this phenomenon using a controlled experimental setup where we introduce artificial color-digit correlations into the MNIST dataset.

**Research Questions Addressed:**
1. How do CNNs exploit spurious correlations when they exist?
2. Can we visualize and detect when a model has learned shortcuts?
3. What techniques can mitigate learned biases?
4. How robust are biased vs. unbiased models to adversarial attacks?

---

## 📁 Project Structure

```
Precog/
│
├── 📂 Task 0,1/                     # Dataset Creation & Model Training
│   ├── Task0,1.ipynb               # Implementation notebook
│   └── Task 0,1.pdf                # Detailed report with analysis
│
├── 📂 Task 2/                       # Feature Visualization
│   ├── Task2.ipynb                 # Implementation notebook
│   └── Task 2.pdf                  # Detailed report with analysis
│
├── 📂 Task 3/                       # GradCAM Analysis
│   ├── task3_gradcam.ipynb         # Implementation notebook
│   └── Task 3.pdf                  # Detailed report with analysis
│
├── 📂 Task 4/                       # Intervention & Debiasing
│   ├── task4_intervention.ipynb    # Implementation notebook
│   └── Task 4.pdf                  # Detailed report with analysis
│
├── 📂 Task 5/                       # Adversarial Robustness
│   ├── task5_adversarial.ipynb     # Implementation notebook
│   └── Task 5.pdf                  # Detailed report with analysis
│
├── 📄 model.py                      # SimpleCNN architecture definition
├── 📄 advanced_visualizations.py    # Feature visualization utilities
│   ├── FeatureOptimizer            # Optimization-based visualization
│   └── DatasetSearcher             # Dataset search for max activators
│
├── 📂 data/                         # MNIST dataset (auto-downloaded)
│   └── MNIST/raw/
│
├── 🔧 Model Weights
│   ├── trained_cnn_model.pth       # Standard trained model
│   ├── biased_cnn_model.pth        # Highly biased model (95% bias)
│   ├── model_method_A.pth          # Debiasing Method A
│   ├── model_method_B.pth          # Debiasing Method B
│   ├── model_method_B_improved.pth # Improved Method B
│   └── model_method_C.pth          # Debiasing Method C
│
└── 📄 README.md
```

---

## 🎯 The Problem: Shortcut Learning

When training data contains **spurious correlations** (patterns that correlate with labels but aren't causally related), neural networks often learn these "shortcuts" instead of the true features.

### Example: Colored MNIST

| Scenario | What Model Learns | Test Performance |
|----------|-------------------|------------------|
| **Biased Training** (color = digit) | "Red means 0, Green means 1..." | ❌ Fails on unbiased test data |
| **Unbiased Training** (random colors) | Actual digit shapes | ✅ Generalizes well |

This is problematic in real-world applications:
- Medical imaging: Model learns hospital equipment instead of disease markers
- Autonomous driving: Model learns weather conditions instead of road features
- Facial recognition: Model learns background instead of facial features

---

## 📚 Tasks Overview

### 📌 Task 0,1: Dataset Creation & Model Training

**Objective:** Create a controlled experimental setup with configurable bias.

**What We Did:**
- Implemented `generate_colored_mnist()` function with adjustable `bias_strength` parameter
- `bias_strength = 1.0`: Perfect correlation (digit 0 always red, digit 1 always green, etc.)
- `bias_strength = 0.0`: Random colors (no correlation)
- `bias_strength = 0.95`: 95% of samples follow color-digit mapping (realistic bias scenario)

**Key Outputs:**
- Trained models with various bias strengths
- Baseline accuracy metrics on biased vs. unbiased test sets

---

### 📌 Task 2: Feature Visualization & Model Interpretability

**Objective:** Understand what features the CNN has learned internally.

**Techniques Implemented:**

1. **Optimization-Based Visualization**
   - Generate synthetic images that maximally activate specific neurons
   - Uses gradient ascent starting from random noise
   - Includes diversity regularization to show multiple patterns per neuron
   
2. **Dataset Search**
   - Find real images from the dataset that maximally activate neurons
   - Provides ground-truth examples of what each neuron responds to

**What We Analyze:**
- Output layer neurons (digit classifiers)
- Intermediate conv1 and conv2 layer features
- Comparison between biased and unbiased models

**Key Insight:** Biased models show color-dominated visualizations, while unbiased models show edge/shape patterns.

---

### 📌 Task 3: GradCAM Analysis

**Objective:** Visualize where the model "looks" when making predictions.

**Technique:** Gradient-weighted Class Activation Mapping (GradCAM)
- Computes gradients of target class with respect to feature maps
- Weights feature maps by average gradient (importance)
- Produces heatmap overlay showing attention regions

**What We Discover:**
| Model Type | GradCAM Attention |
|------------|-------------------|
| Biased | Highlights colored regions regardless of digit shape |
| Unbiased | Highlights digit strokes and edges |

---

### 📌 Task 4: Intervention & Debiasing Methods

**Objective:** Develop techniques to mitigate learned color bias.

**Methods Explored:**

| Method | Approach | Effectiveness |
|--------|----------|---------------|
| **Method A** | Baseline fine-tuning | Moderate |
| **Method B** | Improved regularization | Good |
| **Method B+** | Enhanced Method B | Better |
| **Method C** | Alternative architecture | Variable |

**Evaluation Metrics:**
- Accuracy on biased test set (should remain high)
- Accuracy on unbiased test set (should improve)
- Accuracy gap between biased and unbiased tests

---

### 📌 Task 5: Adversarial Analysis

**Objective:** Analyze robustness of biased vs. unbiased models.

**What We Investigate:**
- Adversarial example generation (FGSM, PGD)
- Perturbation sensitivity analysis
- Color-space vs. shape-space perturbations

**Key Finding:** Models relying on shortcuts (color) are more vulnerable to targeted adversarial attacks that exploit the learned bias.

---

## 🎨 Dataset: Colored MNIST

### Color-Digit Mapping

| Digit | Assigned Color | RGB Value |
|-------|----------------|-----------|
| 0 | 🔴 Red | (1.0, 0.0, 0.0) |
| 1 | 🟢 Green | (0.0, 1.0, 0.0) |
| 2 | 🔵 Blue | (0.0, 0.0, 1.0) |
| 3 | 🟡 Yellow | (1.0, 1.0, 0.0) |
| 4 | 🟣 Magenta | (1.0, 0.0, 1.0) |
| 5 | 🔵 Cyan | (0.0, 1.0, 1.0) |
| 6 | 🟠 Orange | (1.0, 0.5, 0.0) |
| 7 | 🟣 Purple | (0.5, 0.0, 1.0) |
| 8 | 🟤 Brown | (0.6, 0.3, 0.0) |
| 9 | 🩷 Pink | (1.0, 0.5, 0.7) |

### Bias Strength Parameter

```
bias_strength = 0.0  → All colors random (unbiased)
bias_strength = 0.5  → 50% follow mapping, 50% random
bias_strength = 0.95 → 95% follow mapping (typical experiment setting)
bias_strength = 1.0  → Perfect color-digit correlation
```

---

## 🏗️ Model Architecture

### SimpleCNN

```
Input: 3 × 28 × 28 (RGB image)
        │
        ▼
┌─────────────────────────────────┐
│  Conv2d(3 → 16, kernel=3×3)    │
│  ReLU + MaxPool(2×2)            │
└─────────────────────────────────┘
        │ Output: 16 × 13 × 13
        ▼
┌─────────────────────────────────┐
│  Conv2d(16 → 32, kernel=3×3)   │
│  ReLU + MaxPool(2×2)            │
└─────────────────────────────────┘
        │ Output: 32 × 5 × 5
        ▼
┌─────────────────────────────────┐
│  Flatten: 32 × 5 × 5 = 800     │
│  Linear(800 → 128) + ReLU       │
│  Linear(128 → 10)               │
└─────────────────────────────────┘
        │
        ▼
Output: 10 class logits (digits 0-9)
```

**Total Parameters:** ~107,000

---

## 📊 Key Findings

### 1. Shortcut Learning is Easy to Induce
- With 95% color-digit correlation, models achieve >95% training accuracy in just 2-3 epochs
- The model learns color as the primary feature, ignoring digit shape

### 2. Feature Visualization Reveals Hidden Biases
- **Biased model:** Optimization produces solid color patches
- **Unbiased model:** Optimization produces edge/stroke patterns

### 3. GradCAM Exposes Attention Patterns
- Biased models attend to color regions uniformly
- Unbiased models attend to digit boundaries and strokes

### 4. Debiasing is Possible but Challenging
- Simple fine-tuning on unbiased data helps but doesn't fully remove bias
- More sophisticated techniques (Method B+) achieve better generalization

### 5. Robustness Implications
- Biased models are vulnerable to color-based adversarial attacks
- Unbiased models show better overall robustness

---

## 🛠️ Requirements

```bash
# Core dependencies
torch>=1.9.0
torchvision>=0.10.0
numpy>=1.19.0
matplotlib>=3.3.0
scipy>=1.5.0

# Optional (for advanced visualizations)
seaborn>=0.11.0
```

**Installation:**
```bash
pip install torch torchvision numpy matplotlib scipy
```

---

## 📚 Citations

For detailed references and academic citations, see [citations used.md](citations%20used.md).

Key references include:
- GradCAM: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks"
- Feature Visualization: Olah et al., "Feature Visualization"
- Shortcut Learning: Geirhos et al., "Shortcut Learning in Deep Neural Networks"

---

## 👤 Author

**Precog Research Project**

---

*This project demonstrates the importance of interpretability in machine learning. Understanding what models learn—not just how well they perform—is crucial for building trustworthy AI systems.*
