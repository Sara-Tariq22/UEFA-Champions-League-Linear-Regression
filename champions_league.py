import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# 1. Import the Excel dataset
def create_dataset():
    df = pd.read_excel("champions_league.xlsx")

    df["X"] = df["Shots"] / df["Matches"]
    df["Y"] = df["Goals"] / df["Matches"]

    return df


# 2. Statistical calculations
def calculate_statistics(x, y):
    mean_x = np.mean(x)
    mean_y = np.mean(y)

    dx = x - mean_x
    dy = y - mean_y

    variance = np.mean(dx ** 2)
    covariance = np.mean(dx * dy)

    print("\n===== STATISTICAL CALCULATIONS =====")
    print(f"Mean X: {mean_x:.6f}")
    print(f"Mean Y: {mean_y:.6f}")
    print(f"Variance: {variance:.6f}")
    print(f"Covariance: {covariance:.6f}")

    return mean_x, mean_y, variance, covariance


# 3. Regression without bias
def without_bias(x, y):
    w = np.sum(x * y) / np.sum(x ** 2)

    print("\n===== WITHOUT BIAS =====")
    print(f"Weight: {w:.6f}")

    return w


# 4. Regression with bias
def with_bias(mean_x, mean_y, variance, covariance):
    w = covariance / variance
    b = mean_y - w * mean_x

    print("\n===== WITH BIAS =====")
    print(f"Weight: {w:.6f}")
    print(f"Bias: {b:.6f}")

    return w, b


# 5. Prediction
def predict(x, w, b=0):
    return w * x + b


# 6. Mean squared error
def calculate_mse(y, predicted):
    error = predicted - y
    squared_error = error ** 2
    return np.mean(squared_error)


# 7. Predictions and errors
def evaluate_model(df, x, y, w, b, name):
    predicted = predict(x, w, b)
    error = predicted - y
    squared_error = error ** 2

    results = pd.DataFrame({
        "Club": df["Team"],
        "Actual": y,
        "Predicted": predicted,
        "Error": error,
        "Squared Error": squared_error
    })

    mse = np.mean(squared_error)

    print(f"\n===== {name} =====")
    print(results.round(6).to_string(index=False))
    print(f"\nMSE: {mse:.6f}")

    return mse


# 8. Gradient descent
def gradient_descent(x, y, alpha=0.01, epochs=10000):
    w = 0.0
    b = 0.0
    n = len(x)

    initial_prediction = predict(x, w, b)
    initial_mse = calculate_mse(y, initial_prediction)

    history = [initial_mse]

    print("\n===== GRADIENT DESCENT =====")
    print(f"Learning rate: {alpha}")
    print(f"Initial weight: {w}")
    print(f"Initial bias: {b}")
    print(f"Initial MSE: {initial_mse:.6f}")

    for epoch in range(1, epochs + 1):

        # Calculate predictions and errors
        predicted = predict(x, w, b)
        error = predicted - y

        # Calculate gradients
        dw = (2 / n) * np.sum(x * error)
        db = (2 / n) * np.sum(error)

        # Update weight and bias
        w = w - alpha * dw
        b = b - alpha * db

        # Calculate the new loss
        predicted = predict(x, w, b)
        mse = calculate_mse(y, predicted)

        history.append(mse)

        if epoch in [1, 2, epochs]:
            print(f"\nIteration {epoch}")
            print(f"dw: {dw:.6f}")
            print(f"db: {db:.6f}")
            print(f"Weight: {w:.6f}")
            print(f"Bias: {b:.6f}")
            print(f"MSE: {mse:.6f}")

    return w, b, history


# 9. Draw the regression lines
def plot_regression(x, y, w1, w2, b2):
    line = np.linspace(0, max(x) + 0.5, 100)

    plt.figure()
    plt.scatter(x, y, label="Actual data")

    plt.plot(
        line, predict(line, w1),
        "--", label="Without bias"
    )

    plt.plot(
        line, predict(line, w2, b2),
        label="With bias"
    )

    plt.xlabel("Shots on target per match")
    plt.ylabel("Goals per match")
    plt.title("Regression Lines")
    plt.legend()
    plt.grid()
    plt.show()


# 10. Draw the gradient descent graph
def plot_loss(history):
    plt.figure()
    plt.plot(history)
    plt.xscale("symlog")
    plt.xlabel("Iterations")
    plt.ylabel("MSE")
    plt.title("Gradient Descent - Learning Rate 0.01")
    plt.grid()
    plt.show()


# 11. Compare both models
def compare_models(mse1, mse2):
    print("\n===== MODEL COMPARISON =====")
    print(f"Without bias MSE: {mse1:.6f}")
    print(f"With bias MSE: {mse2:.6f}")

    if mse2 < mse1:
        print("The model with bias fits the data better.")
    elif mse1 < mse2:
        print("The model without bias fits the data better.")
    else:
        print("Both models have the same MSE.")

    plt.figure()
    bars = plt.bar(
        ["Without Bias", "With Bias"],
        [mse1, mse2]
    )
    plt.bar_label(bars, fmt="%.6f")
    plt.ylabel("MSE")
    plt.title("Model Comparison")
    plt.show()


# 12. Main program
def main():
    df = create_dataset()

    print("===== CHAMPIONS LEAGUE DATASET =====")
    print(df.round(6).to_string(index=False))

    x = df["X"].to_numpy()
    y = df["Y"].to_numpy()

    mean_x, mean_y, variance, covariance = (
        calculate_statistics(x, y)
    )

    w1 = without_bias(x, y)

    w2, b2 = with_bias(
        mean_x, mean_y, variance, covariance
    )

    mse1 = evaluate_model(
        df, x, y, w1, 0, "WITHOUT BIAS"
    )

    mse2 = evaluate_model(
        df, x, y, w2, b2, "WITH BIAS"
    )

    w, b, history = gradient_descent(x, y)

    compare_models(mse1, mse2)
    plot_regression(x, y, w1, w2, b2)
    plot_loss(history)


if __name__ == "__main__":
    main()
