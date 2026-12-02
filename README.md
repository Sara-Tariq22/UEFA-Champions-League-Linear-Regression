# ⚽ UEFA Champions League — Linear Regression

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-success)
![Season](https://img.shields.io/badge/Season-2023%2F2024-blue)

## 📖 Project Overview

This project explores the relationship between shots on 
target and goals scored in the UEFA Champions League 
2023–2024 season using Simple Linear Regression.

The project applies mathematical and statistical concepts 
to football data from eight selected Champions League teams.

Two regression models are developed and compared:

- Linear Regression Without Bias
- Linear Regression With Bias

The project also demonstrates Gradient Descent and 
investigates how different learning rates affect model 
training and loss minimization.

---

## 🎯 Research Question

**Can we estimate the average number of goals scored by 
a football team based on its average number of shots 
on target per match?**

### Project Objectives

- Analyze the relationship between shots on target and goals.
- Apply statistical and mathematical concepts.
- Implement linear regression from scratch.
- Compare regression models with and without bias.
- Calculate and minimize prediction loss.
- Investigate the effect of different learning rates.
- Verify mathematical results using machine learning libraries.
- Visualize regression models and training performance.

---

## 📊 Dataset

The dataset consists of eight selected teams from the 
UEFA Champions League 2023–2024 season.

| Team | Matches | Shots on Target | Goals |
|---|---:|---:|---:|
| Manchester City | 10 | 85 | 28 |
| Real Madrid | 13 | 74 | 28 |
| Barcelona | 10 | 56 | 20 |
| Bayern Munich | 12 | 52 | 21 |
| Arsenal | 10 | 43 | 19 |
| Inter Milan | 8 | 38 | 10 |
| AC Milan | 6 | 29 | 5 |
| Celtic | 6 | 22 | 5 |

### Feature Preparation

Since the teams played different numbers of matches, 
the total statistics are converted into averages.

- **X — Independent Variable:** Shots on target per match.
- **Y — Dependent Variable:** Goals scored per match.
- **n — Number of Observations:** 8.

$$
X=\frac{\text{Total Shots on Target}}{\text{Matches}}
$$

$$
Y=\frac{\text{Total Goals}}{\text{Matches}}
$$

### Processed Dataset

| Team | X | Y |
|---|---:|---:|
| Manchester City | 8.5000 | 2.8000 |
| Real Madrid | 5.6923 | 2.1538 |
| Barcelona | 5.6000 | 2.0000 |
| Bayern Munich | 4.3333 | 1.7500 |
| Arsenal | 4.3000 | 1.9000 |
| Inter Milan | 4.7500 | 1.2500 |
| AC Milan | 4.8333 | 0.8333 |
| Celtic | 3.6667 | 0.8333 |

Reference: [StatMuse Football Statistics](https://www.statmuse.com/fc/ask/most-shots-on-target-per-game-teams-2024?l=ucl)

---

## 🛠️ Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Mathematical and statistical calculations |
| Pandas | Data preparation and result tables |
| Matplotlib | Data visualization |
| Scikit-learn | Regression and evaluation verification |
| VS Code | Development environment |

---

## 🧠 Methodology

The project follows the workflow below:

```mermaid
flowchart TD
    A[Dataset Preparation] --> B[Statistical Analysis]
    B --> C[Linear Regression]
    C --> D[Predictions and Errors]
    D --> E[Model Evaluation]
    E --> F[Derivatives and Gradients]
    F --> G[Gradient Descent]
    G --> H[Learning Rate Comparison]
    H --> I[Library Verification]
    I --> J[Visualization and Conclusion]
```

---

## 📐 1. Statistical Analysis

Before constructing the regression models, statistical
calculations are performed to understand the dataset.

### Expectation — Mean

$$
\bar{x}=\frac{1}{n}\sum_{i=1}^{n}x_i
$$

$$
\bar{y}=\frac{1}{n}\sum_{i=1}^{n}y_i
$$

### Variance

$$
Var(X)=\frac{1}{n}\sum_{i=1}^{n}(x_i-\bar{x})^2
$$

### Covariance

$$
Cov(X,Y)=\frac{1}{n}\sum_{i=1}^{n}(x_i-\bar{x})(y_i-\bar{y})
$$

### Correlation

$$
r=\frac{Cov(X,Y)}{\sqrt{Var(X)Var(Y)}}
$$

### Statistical Results

| Calculation | Result |
|---|---:|
| Mean X | 5.209455 |
| Mean Y | 1.690064 |
| Variance X | 1.942602 |
| Variance Y | 0.406551 |
| Covariance | 0.700002 |
| Correlation | 0.787680 |

The positive covariance and correlation indicate a strong 
positive linear relationship between shots on target 
and goals scored in the selected dataset.

---

## 📈 2. Linear Regression Without Bias

The first model predicts goals without an intercept.

### Mathematical Model

$$
\hat{y}=wx
$$

### Weight Calculation

$$
w=\frac{\sum xy}{\sum x^2}
$$

### Calculated Weight

$$
w=0.326822
$$

### Final Regression Equation

$$
\boxed{\hat{y}=0.326822x}
$$

This model forces the regression line to pass through 
the origin.

---

## 📈 3. Linear Regression With Bias

The second model includes a bias term, allowing the 
regression line to shift vertically.

### Mathematical Model

$$
\hat{y}=wx+b
$$

### Weight Calculation

$$
w=\frac{Cov(X,Y)}{Var(X)}
$$

### Bias Calculation

$$
b=\bar{y}-w\bar{x}
$$

### Calculated Parameters

| Parameter | Value |
|---|---:|
| Weight | 0.360342 |
| Bias | -0.187124 |

### Final Regression Equation

$$
\boxed{\hat{y}=0.360342x-0.187124}
$$

The bias provides additional flexibility for fitting 
the observed data.

---

## 🔍 4. Predictions and Errors

Predictions are calculated for all eight teams using 
both regression models.

The prediction error is calculated as:

$$
e=\hat{y}-y
$$

The squared error is:

$$
SE=(\hat{y}-y)^2
$$

### Worked Example — Manchester City

- Actual goals per match: 2.8000
- Shots on target per match: 8.5000

Without Bias:

$$
\hat{y}=0.326822(8.5)\approx2.7780
$$

With Bias:

$$
\hat{y}=0.360342(8.5)-0.187124\approx2.8758
$$

---

## 📏 5. Model Evaluation

The models are evaluated using the following metrics.

### Sum of Squared Errors — SSE

$$
SSE=\sum_{i=1}^{n}(\hat{y}_i-y_i)^2
$$

### Mean Squared Error — MSE

$$
MSE=\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2
$$

### Total Sum of Squares — SST

$$
SST=\sum_{i=1}^{n}(y_i-\bar{y})^2
$$

### Coefficient of Determination — R²

$$
R^2=1-\frac{SSE}{SST}
$$

### Root Mean Squared Error — RMSE

$$
RMSE=\sqrt{MSE}
$$

### Model Performance Comparison

| Metric | Without Bias | With Bias |
|---|---:|---:|
| Weight | 0.326822 | 0.360342 |
| Bias | 0.000000 | -0.187124 |
| SSE | 1.253197 | 1.234485 |
| MSE | 0.156650 | 0.154311 |
| SST | 3.252409 | 3.252409 |
| R² | 0.614687 | 0.620440 |
| RMSE | 0.395790 | 0.392824 |

**Best Training Fit: Linear Regression With Bias**

The model with bias achieves a lower loss and explains 
approximately 62.04% of the variation in goals scored 
within the selected dataset.

---

## 🧮 6. Derivatives and Optimization

Derivatives are used to determine how the loss function 
changes when the model parameters change.

### Loss Function Without Bias

$$
L(w)=\frac{1}{n}\sum_{i=1}^{n}(wx_i-y_i)^2
$$

After substituting the dataset values:

$$
L(w)=29.081025w^2-19.008630w+3.262868
$$

### First Derivative

$$
\frac{dL}{dw}=58.162050w-19.008630
$$

Setting the first derivative equal to zero gives:

$$
w=0.326822
$$

### Second Derivative

$$
\frac{d^2L}{dw^2}=58.162050
$$

Since the second derivative is positive, the loss 
function is convex and the stationary point represents 
the global minimum.

### Partial Derivatives

For the regression model with bias:

$$
\frac{\partial L}{\partial w}
=\frac{2}{n}\sum_{i=1}^{n}x_i(\hat{y}_i-y_i)
$$

$$
\frac{\partial L}{\partial b}
=\frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)
$$

### Initial Model Parameters

| Parameter | Initial Value |
|---|---:|
| Weight | 0 |
| Bias | 0 |
| Initial Loss | 3.262868 |
| Weight Gradient | -19.008630 |
| Bias Gradient | -3.380128 |

---

## 🚀 7. Gradient Descent

Gradient Descent is implemented manually to minimize 
the Mean Squared Error by repeatedly updating the 
weight and bias.

### Update Equations

$$
w_{new}=w_{old}-\alpha\frac{\partial L}{\partial w}
$$

$$
b_{new}=b_{old}-\alpha\frac{\partial L}{\partial b}
$$

Where alpha represents the learning rate.

### Learning Rates

Three different learning rates are investigated:

- 0.001
- 0.01
- 0.03

Each model is trained for 10,000 iterations, starting 
with a weight and bias of zero.

### First Iteration Results

| Alpha | Weight | Bias | Loss |
|---:|---:|---:|---:|
| Initial | 0 | 0 | 3.262868 |
| 0.001 | 0.019009 | 0.003380 | 2.901303 |
| 0.01 | 0.190086 | 0.033801 | 0.654199 |
| 0.03 | 0.570259 | 0.101404 | 2.150051 |

The learning rate of 0.01 achieves the lowest loss 
after the first iteration.

### Results After 10,000 Iterations

| Alpha | Final Weight | Final Bias | Final Loss |
|---:|---:|---:|---:|
| 0.001 | 0.348340 | -0.120268 | 0.154609 |
| 0.01 | 0.360342 | -0.187123 | 0.154311 |
| 0.03 | 0.360342 | -0.187124 | 0.154311 |

The gradient descent results approach the optimal 
parameters obtained using the Least Squares Method.

---

## ✅ 8. Library Verification

The mathematical results are verified using:

### NumPy

```python
w, b = np.polyfit(x, y, 1)
```

### Scikit-learn

```python
model = LinearRegression(fit_intercept=True)
model.fit(x.reshape(-1, 1), y)
```

Both libraries confirm the calculated regression 
parameters.

Scikit-learn is used for verification rather than 
replacing the manual mathematical implementation.

---

## 📉 9. Data Visualization

The program generates four visualizations using 
Matplotlib.

### Linear Regression Graph

Displays the actual observations and compares the 
regression lines with and without bias.

### Loss Function Graph

Visualizes the convex loss function and identifies 
the optimal weight.

### Gradient Descent Graph

Demonstrates how the loss decreases across iterations 
for different learning rates.

### Model Comparison Graph

Compares the Mean Squared Error of both regression 
models.

---

## 💻 Project Structure

```text
champions-league-linear-regression/
│
├── champions_league.py
└── README.md
```

The Python implementation is organized into reusable 
functions to improve readability and maintainability.

### Main Functions

| Function | Description |
|---|---|
| create_dataset() | Prepares the dataset |
| calculate_statistics() | Calculates statistical measures |
| linear_regression() | Constructs both regression models |
| predict() | Calculates predicted goals |
| loss() | Calculates Mean Squared Error |
| evaluate_model() | Evaluates model performance |
| calculate_derivatives() | Calculates first and second derivatives |
| calculate_gradients() | Calculates partial derivatives |
| gradient_descent() | Optimizes weight and bias |
| verify_model() | Verifies results using libraries |
| plot_graphs() | Generates visualizations |
| main() | Executes the complete program |

---

## ⚙️ Installation and Usage

### 1. Requirements

Make sure Python 3 is installed.

### 2. Install Dependencies

Open the terminal and execute:

```bash
python -m pip install numpy pandas matplotlib scikit-learn
```

### 3. Run the Project

```bash
python champions_league.py
```

The program automatically:

- Loads and prepares the dataset.
- Performs statistical calculations.
- Constructs both regression models.
- Calculates predictions and evaluation metrics.
- Calculates derivatives and gradients.
- Runs gradient descent using three learning rates.
- Verifies the results using libraries.
- Displays four graphs.

No interactive user input is required.

---

## 📌 Key Findings

- Shots on target and goals scored have a positive 
  linear relationship in the selected dataset.

- The correlation coefficient is approximately 0.788.

- The regression model with bias achieves a lower 
  training loss than the model without bias.

- The model with bias explains approximately 62.04% 
  of the variation in goals scored.

- Different learning rates affect the speed of 
  gradient descent convergence.

- Least Squares and Gradient Descent approach the 
  same optimal regression parameters.

---

## ⚠️ Limitations

- The dataset contains only eight selected teams.
- Only one independent variable is considered.
- Other factors, such as shot quality, defensive 
  performance and goalkeeper performance, are excluded.
- The models are evaluated on training data rather 
  than independent test data.
- The model estimates average goals rather than 
  predicting exact match results.
- Original football statistics should be checked 
  against the referenced source before publication.

---

## 🔮 Future Improvements

- Include all Champions League teams.
- Analyze multiple seasons.
- Include additional football statistics.
- Apply Multiple Linear Regression.
- Evaluate the model using independent test data.
- Compare additional machine learning algorithms.

---

## 🏁 Conclusion

This project demonstrates the practical application 
of Linear Regression, statistical analysis, 
derivatives and Gradient Descent to football data.

The results show that shots on target are positively 
associated with goals scored in the selected UEFA 
Champions League teams.

The model with bias provides a slightly better 
training fit, while Gradient Descent successfully 
approaches the parameters obtained using Least Squares.

The project connects mathematical theory with a 
real-world sports analytics application.

---

## 📚 References

- [StatMuse Football](https://www.statmuse.com/fc)
- [UEFA Champions League](https://www.uefa.com/uefachampionsleague/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)

---

## 🎓 Academic Information

**Course:** Machine Learning

**Project:** Midterm Project

**Topic:** Simple Linear Regression

**Case Study:** UEFA Champions League 2023–2024

---

<p align="center">
  ⚽ Football × Mathematics × Machine Learning
</p>
