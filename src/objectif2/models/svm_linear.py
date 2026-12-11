"""SVM linéaire — modèle de référence (Levy et al. 2020)"""
from sklearn.svm import LinearSVC

def get_model(C=1.0, class_weight=None):
    return LinearSVC(C=C, class_weight=class_weight, max_iter=2000)