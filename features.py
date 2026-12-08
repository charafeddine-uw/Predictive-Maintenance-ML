import numpy as np


def create_features(X):

    X_new = X.copy()

    X_new["Temperature difference"] = (
        X_new["Process temperature [K]"]
        - X_new["Air temperature [K]"]
    )

    X_new["Angular speed"] = (
        X_new["Rotational speed [rpm]"]
        * 2 * np.pi / 60
    )

    X_new["Mechanical power"] = (
        X_new["Torque [Nm]"]
        * X_new["Angular speed"]
    )

    X_new["Wear torque interaction"] = (
        X_new["Tool wear [min]"]
        * X_new["Torque [Nm]"]
    )

    return X_new