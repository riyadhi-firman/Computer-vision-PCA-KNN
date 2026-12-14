"""Evaluasi model klasifikasi."""
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import LeaveOneOut, cross_val_predict


def evaluate_holdout(model, x_train, x_test, y_train, y_test):
    model.fit(x_train, y_train)
    prediction = model.predict(x_test)
    return {
        "accuracy": accuracy_score(y_test, prediction),
        "report": classification_report(y_test, prediction, output_dict=True,
                                         zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, prediction),
        "prediction": prediction,
    }


def evaluate_loocv(model, x, y):
    """LOOCV untuk dataset kecil; butuh minimal dua sampel."""
    if len(y) < 2:
        raise ValueError("LOOCV membutuhkan minimal dua citra.")
    prediction = cross_val_predict(model, x, y, cv=LeaveOneOut())
    return {
        "accuracy": accuracy_score(y, prediction),
        "report": classification_report(y, prediction, output_dict=True,
                                         zero_division=0),
        "confusion_matrix": confusion_matrix(y, prediction),
        "prediction": prediction,
    }
