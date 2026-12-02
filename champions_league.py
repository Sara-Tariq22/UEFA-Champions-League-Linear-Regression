
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# ==================================================
# 1. DATASET
# ==================================================

def create_dataset():

    data = {
        "Team": [
            "Manchester City",
            "Real Madrid",
            "Barcelona",
            "Bayern Munich",
            "Arsenal",
            "Inter Milan",
            "Milan",
            "Celtic"
        ],

        "Matches": [10, 13, 10, 12, 10, 8, 6, 6],

        "Shots on Target": [85, 74, 56, 52, 43, 38, 29, 22],

        "Goals": [28, 28, 20, 21, 19, 10, 5, 5]
    }

    df = pd.DataFrame(data)

    # Calculate shots and goals per match
    df["X"] = df["Shots on Target"] / df["Matches"]
    df["Y"] = df["Goals"] / df["Matches"]

    return df


# ==================================================
# 2. MEAN, VARIANCE, COVARIANCE AND CORRELATION
# ==================================================

def calculate_statistics(df, x, y):

    mean_x = np.mean(x)
    mean_y = np.mean(y)

    variance_x = np.var(x)
    variance_y = np.var(y)

    covariance = np.mean(
        (x - mean_x) * (y - mean_y)
    )

    correlation = np.corrcoef(x, y)[0, 1]

    # Intermediate calculations
    df["X - Mean X"] = x - mean_x
    df["Y - Mean Y"] = y - mean_y

    df["(X - Mean X)^2"] = (x - mean_x) ** 2
    df["(Y - Mean Y)^2"] = (y - mean_y) ** 2

    df["Covariance Terms"] = (
        (x - mean_x) * (y - mean_y)
    )

    print("\n========== STATISTICS ==========")

    print(f"Mean X: {mean_x:.6f}")
    print(f"Mean Y: {mean_y:.6f}")

    print(f"Variance X: {variance_x:.6f}")
    print(f"Variance Y: {variance_y:.6f}")

    print(f"Covariance: {covariance:.6f}")
    print(f"Correlation: {correlation:.6f}")

    print("\nStatistical Calculation Table:")

    print(df[[
        "Team",
        "X - Mean X",
        "Y - Mean Y",
        "(X - Mean X)^2",
        "(Y - Mean Y)^2",
        "Covariance Terms"
    ]].to_string(index=False))

    return mean_x, mean_y, variance_x, covariance


# ==================================================
# 3. LINEAR REGRESSION WITHOUT BIAS
# ==================================================

def regression_without_bias(df, x, y):

    df["X^2"] = x ** 2
    df["XY"] = x * y

    sum_x_squared = np.sum(x ** 2)
    sum_xy = np.sum(x * y)

    w = sum_xy / sum_x_squared

    print("\n========== WITHOUT BIAS ==========")

    print(df[[
        "Team", "X", "Y", "X^2", "XY"
    ]].to_string(index=False))

    print(f"\nSum X^2: {sum_x_squared:.6f}")
    print(f"Sum XY: {sum_xy:.6f}")

    print(f"Weight: {w:.6f}")
    print("Bias: 0")

    print(f"Equation: Y_hat = {w:.6f}X")

    return w


# ==================================================
# 4. LINEAR REGRESSION WITH BIAS
# ==================================================

def regression_with_bias(
        mean_x, mean_y, variance_x, covariance):

    w = covariance / variance_x

    b = mean_y - w * mean_x

    print("\n========== WITH BIAS ==========")

    print(f"Weight: {w:.6f}")
    print(f"Bias: {b:.6f}")

    print(f"Equation: Y_hat = {w:.6f}X {b:+.6f}")

    return w, b


# ==================================================
# 5. PREDICTION FUNCTION
# ==================================================

def predict(x, w, b=0):

    return w * x + b


# ==================================================
# 6. LOSS FUNCTION (MSE)
# ==================================================

def calculate_loss(y, y_pred):

    return np.mean((y_pred - y) ** 2)


# ==================================================
# 7. PREDICTIONS, ERRORS AND EVALUATION
# ==================================================

def evaluate_model(df, x, y, w, b, model_name):

    # Calculate predictions
    y_pred = predict(x, w, b)

    # Calculate errors
    errors = y_pred - y

    # Calculate squared errors
    squared_errors = errors ** 2

    # Sum of Squared Errors
    sse = np.sum(squared_errors)

    # Mean Squared Error
    mse = calculate_loss(y, y_pred)

    # Total Sum of Squares
    sst = np.sum((y - np.mean(y)) ** 2)

    # Coefficient of Determination
    r2 = 1 - (sse / sst)

    # Root Mean Squared Error
    rmse = np.sqrt(mse)

    results = pd.DataFrame({
        "Team": df["Team"],
        "Actual Y": y,
        "Predicted Y": y_pred,
        "Error": errors,
        "Squared Error": squared_errors
    })

    print(f"\n========== {model_name} ==========")

    print(results.to_string(index=False))

    print(f"\nSSE: {sse:.6f}")
    print(f"MSE (Loss): {mse:.6f}")
    print(f"SST: {sst:.6f}")

    print(f"R Squared: {r2:.6f}")
    print(f"R Squared Percentage: {r2 * 100:.2f}%")

    print(f"RMSE: {rmse:.6f}")

    return {
        "Weight": w,
        "Bias": b,
        "SSE": sse,
        "MSE": mse,
        "SST": sst,
        "R2": r2,
        "RMSE": rmse
    }


# ==================================================
# 8. FIRST AND SECOND DERIVATIVES
# ==================================================

def calculate_derivatives(x, y):

    n = len(x)

    sum_x_squared = np.sum(x ** 2)
    sum_xy = np.sum(x * y)
    sum_y_squared = np.sum(y ** 2)

    # Loss function: L(w) = Aw^2 + Bw + C
    A = sum_x_squared / n
    B = -2 * sum_xy / n
    C = sum_y_squared / n

    # First derivative: 2Aw + B
    first_derivative_coefficient = 2 * A

    # Second derivative: 2A
    second_derivative = 2 * A

    # Find optimal weight
    optimal_w = -B / (2 * A)

    print("\n========== DERIVATIVES ==========")

    print(f"Sum X^2: {sum_x_squared:.6f}")
    print(f"Sum XY: {sum_xy:.6f}")
    print(f"Sum Y^2: {sum_y_squared:.6f}")

    print("\nLoss Function:")

    print(
        f"L(w) = {A:.6f}w^2 "
        f"{B:+.6f}w + {C:.6f}"
    )

    print("\nFirst Derivative:")

    print(
        f"dL/dw = {first_derivative_coefficient:.6f}w "
        f"{B:+.6f}"
    )

    print("\nSecond Derivative:")

    print(f"d2L/dw2 = {second_derivative:.6f}")

    print(f"\nOptimal Weight: {optimal_w:.6f}")

    if second_derivative > 0:
        print("The loss function has a minimum.")

    return A, B, C


# ==================================================
# 9. PARTIAL DERIVATIVES AND GRADIENTS
# ==================================================

def calculate_gradients(x, y, w, b):

    y_pred = predict(x, w, b)

    errors = y_pred - y

    # Partial derivative with respect to weight
    dw = 2 * np.mean(x * errors)

    # Partial derivative with respect to bias
    db = 2 * np.mean(errors)

    return dw, db


# ==================================================
# 10. INITIAL LOSS AND GRADIENTS
# ==================================================

def initial_calculations(df, x, y):

    # Initialize weight and bias
    w = 0.0
    b = 0.0

    y_pred = predict(x, w, b)

    errors = y_pred - y

    loss = calculate_loss(y, y_pred)

    dw, db = calculate_gradients(x, y, w, b)

    results = pd.DataFrame({
        "Team": df["Team"],
        "Initial Prediction": y_pred,
        "Error": errors,
        "Squared Error": errors ** 2,
        "X * Error": x * errors
    })

    print("\n========== INITIAL MODEL ==========")

    print(results.to_string(index=False))

    print(f"\nInitial Weight: {w}")
    print(f"Initial Bias: {b}")

    print(f"Initial Loss: {loss:.6f}")

    print(f"Gradient of Weight: {dw:.6f}")
    print(f"Gradient of Bias: {db:.6f}")

    print(f"Gradient Vector: [{dw:.6f}, {db:.6f}]")


# ==================================================
# 11. GRADIENT DESCENT
# ==================================================

def gradient_descent(x, y, alpha, iterations):

    # Initialize weight and bias
    w = 0.0
    b = 0.0

    # Store initial loss
    loss_history = [
        calculate_loss(y, predict(x, w, b))
    ]

    training_results = []

    selected_iterations = [
        0, 1, 2, 10, 100, 1000, iterations
    ]

    training_results.append({
        "Iteration": 0,
        "Weight": w,
        "Bias": b,
        "Loss": loss_history[0]
    })

    for i in range(1, iterations + 1):

        # Calculate gradients
        dw, db = calculate_gradients(x, y, w, b)

        # Update weight and bias
        w = w - alpha * dw
        b = b - alpha * db

        # Calculate new predictions
        y_pred = predict(x, w, b)

        # Calculate new loss
        loss = calculate_loss(y, y_pred)

        loss_history.append(loss)

        # Store selected iterations
        if i in selected_iterations:

            training_results.append({
                "Iteration": i,
                "Weight": w,
                "Bias": b,
                "Loss": loss
            })

    return w, b, loss_history, training_results


# ==================================================
# 12. LEARNING RATE COMPARISON
# ==================================================

def compare_learning_rates(x, y):

    alphas = [0.001, 0.01, 0.03]

    iterations = 10000

    histories = {}

    final_results = []
    first_iteration_results = []

    print("\n========== GRADIENT DESCENT ==========")

    for alpha in alphas:

        w, b, history, training = gradient_descent(
            x, y, alpha, iterations
        )

        histories[alpha] = history

        print(f"\nLearning Rate: {alpha}")

        training_df = pd.DataFrame(training)

        print(training_df.to_string(index=False))

        first_iteration_results.append({
            "Alpha": alpha,
            "Weight": training[1]["Weight"],
            "Bias": training[1]["Bias"],
            "Loss": training[1]["Loss"]
        })

        final_results.append({
            "Alpha": alpha,
            "Weight": w,
            "Bias": b,
            "Final Loss": history[-1]
        })

    print("\n========== FIRST ITERATION ==========")

    print(
        pd.DataFrame(first_iteration_results)
        .to_string(index=False)
    )

    print("\n========== AFTER 10000 ITERATIONS ==========")

    print(
        pd.DataFrame(final_results)
        .to_string(index=False)
    )

    return histories


# ==================================================
# 13. SCIKIT-LEARN AND NUMPY VERIFICATION
# ==================================================

def verify_results(x, y):

    # Reshape X for Scikit-learn
    x_reshaped = x.reshape(-1, 1)

    print("\n========== LIBRARY VERIFICATION ==========")

    for fit_intercept in [False, True]:

        model = LinearRegression(
            fit_intercept=fit_intercept
        )

        # Train the model
        model.fit(x_reshaped, y)

        # Calculate predictions
        y_pred = model.predict(x_reshaped)

        # Evaluate the model
        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        rmse = np.sqrt(mse)

        if fit_intercept:
            print("\nScikit-learn: With Bias")
        else:
            print("\nScikit-learn: Without Bias")

        print(f"Weight: {model.coef_[0]:.6f}")
        print(f"Bias: {model.intercept_:.6f}")

        print(f"MSE: {mse:.6f}")
        print(f"R Squared: {r2:.6f}")
        print(f"RMSE: {rmse:.6f}")

    # NumPy verification
    w, b = np.polyfit(x, y, 1)

    print("\nNumPy Verification:")

    print(f"Weight: {w:.6f}")
    print(f"Bias: {b:.6f}")


# ==================================================
# 14. REGRESSION GRAPH
# ==================================================

def plot_regression(df, x, y, w1, w2, b2):

    x_line = np.linspace(0, max(x) + 1, 100)

    plt.figure(figsize=(10, 6))

    # Actual data
    plt.scatter(
        x, y,
        color="royalblue",
        s=70,
        label="Actual Teams"
    )

    # Regression without bias
    plt.plot(
        x_line,
        predict(x_line, w1),
        color="orange",
        linestyle="--",
        label="Without Bias"
    )

    # Regression with bias
    plt.plot(
        x_line,
        predict(x_line, w2, b2),
        color="green",
        label="With Bias"
    )

    # Display team names
    for i, team in enumerate(df["Team"]):

        plt.annotate(
            team,
            (x[i], y[i]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8
        )

    plt.title(
        "Champions League 2023/2024 - Linear Regression"
    )

    plt.xlabel("Shots on Target per Match")
    plt.ylabel("Goals per Match")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig("regression_graph.png", dpi=200)


# ==================================================
# 15. LOSS FUNCTION GRAPH
# ==================================================

def plot_loss_function(A, B, C):

    weights = np.linspace(0, 0.65, 200)

    losses = A * weights ** 2 + B * weights + C

    optimal_w = -B / (2 * A)

    minimum_loss = (
        A * optimal_w ** 2 + B * optimal_w + C
    )

    plt.figure(figsize=(9, 5))

    plt.plot(
        weights,
        losses,
        color="royalblue",
        label="Loss Function"
    )

    plt.scatter(
        optimal_w,
        minimum_loss,
        color="red",
        s=90,
        label="Minimum Loss"
    )

    plt.title("Loss Function Without Bias")

    plt.xlabel("Weight (w)")
    plt.ylabel("Loss (MSE)")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig("loss_function.png", dpi=200)


# ==================================================
# 16. GRADIENT DESCENT GRAPH
# ==================================================

def plot_gradient_descent(histories):

    plt.figure(figsize=(10, 6))

    for alpha, history in histories.items():

        plt.plot(
            range(len(history)),
            history,
            label=f"Alpha = {alpha}"
        )

    plt.title(
        "Gradient Descent - Learning Rate Comparison"
    )

    plt.xlabel("Iterations")
    plt.ylabel("Loss (MSE)")

    plt.xscale("symlog", linthresh=1)

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig("gradient_descent.png", dpi=200)


# ==================================================
# 17. MODEL COMPARISON GRAPH
# ==================================================

def plot_model_comparison(model1, model2):

    names = ["Without Bias", "With Bias"]

    losses = [
        model1["MSE"],
        model2["MSE"]
    ]

    plt.figure(figsize=(7, 5))

    bars = plt.bar(
        names,
        losses,
        color=["orange", "green"]
    )

    for bar, loss in zip(bars, losses):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            loss + 0.002,
            f"{loss:.6f}",
            ha="center"
        )

    plt.title("Model Performance Comparison")

    plt.ylabel("Loss (MSE)")
    plt.ylim(0, max(losses) * 1.2)

    plt.tight_layout()

    plt.savefig("model_comparison.png", dpi=200)


# ==================================================
# 18. MAIN PROGRAM
# ==================================================

def main():

    pd.set_option(
        "display.float_format", "{:.6f}".format
    )

    print("=" * 60)
    print("UEFA CHAMPIONS LEAGUE 2023/2024")
    print("PREDICTING GOALS USING LINEAR REGRESSION")
    print("=" * 60)

    # Step 1: Create dataset
    df = create_dataset()

    print("\n========== DATASET ==========")

    print(df.to_string(index=False))

    x = df["X"].to_numpy()
    y = df["Y"].to_numpy()

    print(f"\nNumber of Teams: {len(df)}")
    print(f"Sum X: {np.sum(x):.6f}")
    print(f"Sum Y: {np.sum(y):.6f}")

    # Step 2: Statistical calculations
    mean_x, mean_y, variance_x, covariance = (
        calculate_statistics(df, x, y)
    )

    # Step 3: Regression without bias
    w1 = regression_without_bias(df, x, y)

    # Step 4: Regression with bias
    w2, b2 = regression_with_bias(
        mean_x, mean_y, variance_x, covariance
    )

    # Step 5: Evaluate both models
    model1 = evaluate_model(
        df, x, y, w1, 0,
        "WITHOUT BIAS EVALUATION"
    )

    model2 = evaluate_model(
        df, x, y, w2, b2,
        "WITH BIAS EVALUATION"
    )

    # Step 6: Compare models
    comparison = pd.DataFrame({
        "Without Bias": model1,
        "With Bias": model2
    })

    print("\n========== FINAL MODEL COMPARISON ==========")

    print(comparison)

    # Step 7: First and second derivatives
    A, B, C = calculate_derivatives(x, y)

    # Step 8: Initial loss and gradients
    initial_calculations(df, x, y)

    # Step 9: Gradient descent and learning rates
    histories = compare_learning_rates(x, y)

    # Step 10: Verify using libraries
    verify_results(x, y)

    # Step 11: Generate graphs
    plot_regression(df, x, y, w1, w2, b2)

    plot_loss_function(A, B, C)

    plot_gradient_descent(histories)

    plot_model_comparison(model1, model2)

    # Step 12: Conclusion
    print("\n========== CONCLUSION ==========")

    print("There is a positive relationship between")
    print("shots on target and goals scored.")

    print("\nThe model with bias has a lower training loss.")

    print(
        f"MSE Without Bias: {model1['MSE']:.6f}"
    )

    print(
        f"MSE With Bias: {model2['MSE']:.6f}"
    )

    print(
        f"R Squared With Bias: {model2['R2'] * 100:.2f}%"
    )

    print("\nResults are based on eight selected teams.")
    print("The models have not been tested on unseen data.")

    print("\nFour graphs have been saved as PNG files.")

    # Display all graphs
    plt.show()


if __name__ == "__main__":
    main()
