import numpy as np
from sklearn.linear_model import LogisticRegression


def main() -> None:
    X = np.random.randn(100, 3)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)

    model = LogisticRegression()
    model.fit(X, y)
    acc = model.score(X, y)
    print(f"Quick check logistic regression accuracy: {acc:.3f}")


if __name__ == "__main__":
    main()
