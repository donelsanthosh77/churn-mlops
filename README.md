# churn-mlops

Predicts which TelcoNova customers will churn. The notebook has been rebuilt as a reproducible Python package.

## Install
```
make install
```

## Generate data and train
```
make data
make train
```
Running `make train` twice prints the same ROC AUC, because training is deterministic.
