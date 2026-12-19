# Texas Hold'em Outcome Prediction

A machine learning investigation into whether poker outcomes can be predicted using information available before voluntary betting, without knowledge of players' cards or betting behavior.

## Overview

This project explores the intersection of probability, statistics, and machine learning through historical online Texas Hold'em games. We investigate whether pre-betting characteristics can predict whether a player receives winnings.

## Dataset

- 20,000 historical online poker hands sampled
- 72,586 eligible player-level observations
- Human no-limit Texas Hold'em games
- Data sourced from the Poker Hand History (PHH) dataset via Hugging Face

## Methodology

### Feature Engineering

- Starting stack size
- Relative stack size
- Number of players at the table
- Player seat index
- Average opponent stack size

### Machine Learning

- Binary classification using logistic regression
- Majority-class baseline for performance comparison
- Feature standardization
- Grouped 80/20 train-test split to prevent hand-level data leakage
- Evaluation using accuracy, precision, recall, F1-score, and confusion matrices

## Results

| Metric | Baseline | Logistic Regression |
|---|---:|---:|
| Accuracy | 75.85% | 76.07% |
| Positive-class precision | 0% | 61% |
| Positive-class recall | 0% | 3% |
| Positive-class F1-score | 0.00 | 0.05 |

Although logistic regression marginally outperformed the baseline, its low recall demonstrated the limitations of predicting poker outcomes using pre-betting information alone.

The analysis also supported our initial hypothesis that players at smaller tables receive winnings more frequently.

A key takeaway was that high classification accuracy does not necessarily indicate meaningful predictive performance, particularly with imbalanced datasets.

## Technologies

- Python
- NumPy
- pandas
- Matplotlib
- scikit-learn
- Hugging Face Datasets
- Jupyter Notebook

## Getting Started

Install the required dependencies:

```bash
pip install numpy pandas matplotlib scikit-learn datasets jupyter
```

Open the Jupyter notebook and run all cells. An internet connection is required to retrieve the dataset.

## Visualizations

### Winnings Rate by Table Size

![Winnings Rate](images/winnings_rate.png)

### Logistic Regression Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

### Class Distribution

![Class Distribution](images/class_distribution.png)

## Limitations and Future Work

- Incorporate verified dealer-relative positional information.
- Explore nonlinear classification models.
- Investigate Monte Carlo simulations and conditional probabilities.
- Evaluate predictions using chronological data splits.
- Examine generalizability across different poker platforms.

The model predicts whether a player receives winnings, not whether they earn a net profit. It is intended for educational and statistical exploration, not as a gambling strategy.

## Authors

Lara De and Cerisa Katchmart

## References

- [Original Poker Hand History Dataset](https://zenodo.org/records/13997158)
- [Hugging Face Dataset](https://huggingface.co/datasets/takara-ai/poker_hands)
- [PHH Documentation](https://phh.readthedocs.io/)
