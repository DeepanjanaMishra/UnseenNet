# UnseenNet

An autoencoder-based anomaly detection system for detecting previously unseen network attacks.

## About

UnseenNet trains an autoencoder only on normal network traffic. When a new network flow cannot be reconstructed well, it is flagged as a possible attack. Since no attack data is used during training, the model is tested on attacks it has never seen.

The project uses the [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) dataset and compares the autoencoder with an Isolation Forest baseline.

## Tech Stack

Python, PyTorch, scikit-learn, pandas, FastAPI, React

## Setup

```bash
pip install -r requirements.txt

python 01_merge_data.py
python 02_preprocess.py
python 03_train_autoencoder.py
python 04_test.py
```

Place the CICIDS2017 CSV files in `data/raw/MachineLearningCVE/` before running.

## Results

| Model | Recall | False Positive Rate | ROC-AUC |
|---|---|---|---|
| Autoencoder | 56.6% | 0.98% | 0.869 |
| Isolation Forest | 6.6% | 0.98% | 0.782 |

## Team
Department of CSE, Bennett University
