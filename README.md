# ⚽ UEFA Champions League — Linear Regression

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blue)
![OpenPyXL](https://img.shields.io/badge/OpenPyXL-Excel-green)
![Season](https://img.shields.io/badge/Season-2023%2F2024-green)

## 📖 Project Overview

This machine learning project investigates the relationship
between shots on target and goals scored in the UEFA
Champions League 2023–2024 season.

Using data from eight selected teams, the project applies
Simple Linear Regression with and without bias, statistical
analysis, partial derivatives and Gradient Descent.

The regression models are implemented mathematically using
NumPy, without relying on pre-built machine learning models.

**Research Question:** How well can average shots on target
explain a team's average goals scored per match, and does
including a bias improve the regression model's fit?

---

## 🎯 Project Objectives

- Investigate the relationship between shots on target
  and goals scored.
- Estimate average goals scored per match.
- Calculate regression weights and biases mathematically.
- Compare regression models with and without bias.
- Evaluate model performance using Mean Squared Error.
- Implement Gradient Descent manually.
- Visualize regression lines and training convergence.

---

## 📊 Visualizations

### Linear Regression

![Regression Graph](images/regression_graph.png)

Comparison of the regression lines with and without bias
against the actual dataset.

### Model Training and Evaluation

<table>
  <tr>
    <td align="center" width="50%">
      <b>Gradient Descent</b><br>
      <img src="images/gradient_descent.png" width="100%">
    </td>
    <td align="center" width="50%">
      <b>Model Comparison</b><br>
      <img src="images/model_comparison.png" width="100%">
    </td>
  </tr>
</table>

The Gradient Descent graph demonstrates how the training
loss decreases over repeated iterations.

The Model Comparison graph compares the Mean Squared Error
of the regression models with and without bias.

---

## 🏆 Dataset

The dataset is imported from an Excel file named
`champions_league.xlsx` using Pandas.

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

Since teams played different numbers of matches,
the statistics are converted into per-match averages.

- **X:** Shots on target per match.
- **Y:** Goals scored per match.
- **Observations:** 8 teams.

### Feature Preparation

$$
X=\frac{Shots}{Matches}
$$

$$
Y=\frac{Goals}{Matches}
$$

The Excel file must contain the following column names:

- `Team`
- `Matches`
- `Shots`
- `Goals`

The `Shots` column represents shots on target,
rather than total shot attempts.

Data reference: [StatMuse](https://www.statmuse.com/fc/ask/most-shots-on-target-per-game-teams-2024?l=ucl)

---

## 🧠 Methodology

```mermaid
flowchart TD
    A[Import Excel Dataset] --> B[Feature Preparation]
    B --> C[Statistical Analysis]
    C --> D[Linear Regression]
    D --> E[Predictions and Errors]
    E --> F[Mean Squared Error]
    F --> G[Partial Derivatives]
    G --> H[Gradient Descent]
    H --> I[Model Comparison]
    I --> J[Data Visualization]
```

The project covers:

- Mean of X and Y.
- Variance of X.
- Covariance between X and Y.
- Linear regression with and without bias.
- Predictions, errors and squared errors.
- Mean Squared Error.
- Partial derivatives and gradients.
- Learning rate and iterative training.
- Gradient Descent.
- Model comparison and visualization.

---

## 📐 Mathematical Calculations

### Mean

The mean represents the average value of the dataset.

$$
\bar{x}=\frac{1}{n}\sum_{i=1}^{n}x_i
$$

$$
\bar{y}=\frac{1}{n}\sum_{i=1}^{n}y_i
$$

### Variance

Variance measures how spread out the input values
are around their mean.

$$
Var(X)=\frac{1}{n}\sum_{i=1}^{n}(x_i-\bar{x})^2
$$

### Covariance

Covariance measures how the input and output
variables change together.

$$
Cov(X,Y)=\frac{1}{n}\sum_{i=1}^{n}(x_i-\bar{x})(y_i-\bar{y})
$$

A positive covariance indicates a positive relationship
between shots on target and goals scored.

---

## 📏 Regression Models

### Without Bias

The regression line passes through the origin.

$$
\hat{y}=wx
$$

The weight is calculated using:

$$
w=\frac{\sum xy}{\sum x^2}
$$

Final model:

$$
\hat{y}=0.326822x
$$

### With Bias

The bias allows the regression line to shift vertically
to improve its fit to the dataset.

$$
\hat{y}=wx+b
$$

The weight is calculated using:

$$
w=\frac{Cov(X,Y)}{Var(X)}
$$

The bias is calculated using:

$$
b=\bar{y}-w\bar{x}
$$

Final model:

$$
\hat{y}=0.360342x-0.187124
$$

Where:

- **x:** Average shots on target per match.
- **w:** Weight or slope.
- **b:** Bias or intercept.
- **ŷ:** Estimated goals scored per match.

---

## 🔍 Predictions and Errors

The regression models calculate estimated goals scored
for each team using the existing input values.

The estimated values are compared with the actual goals
scored to evaluate the regression models.

### Error

$$
e_i=\hat{y}_i-y_i
$$

### Squared Error

$$
e_i^2=(\hat{y}_i-y_i)^2
$$

### Mean Squared Error

Mean Squared Error measures the average squared
difference between the predicted and actual values.

$$
MSE=\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2
$$

A lower MSE indicates a better fit to the training dataset.

---

## 🚀 Gradient Descent

Gradient Descent is implemented manually to optimize
the weight and bias by minimizing Mean Squared Error.

### Training Configuration

| Parameter | Value |
|---|---:|
| Initial Weight | 0 |
| Initial Bias | 0 |
| Learning Rate (α) | 0.01 |
| Iterations | 10,000 |

### Partial Derivatives

The gradients determine how the loss changes
with respect to the weight and bias.

Weight gradient:

$$
\frac{\partial L}{\partial w}
=\frac{2}{n}\sum_{i=1}^{n}x_i(\hat{y}_i-y_i)
$$

Bias gradient:

$$
\frac{\partial L}{\partial b}
=\frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)
$$

### Parameter Updates

$$
w_{new}=w_{old}-\alpha\frac{\partial L}{\partial w}
$$

$$
b_{new}=b_{old}-\alpha\frac{\partial L}{\partial b}
$$

The learning rate controls the size of each update
to the weight and bias.

### Training Process

```mermaid
flowchart TD
    A[Initialize Weight and Bias] --> B[Calculate Predictions]
    B --> C[Calculate Errors]
    C --> D[Calculate Gradients]
    D --> E[Update Weight and Bias]
    E --> F[Calculate New MSE]
    F --> G{Training Complete?}
    G -->|No| B
    G -->|Yes| H[Final Weight and Bias]
```

### Training Results

| Iteration | Weight | Bias | MSE |
|---:|---:|---:|---:|
| 0 | 0.000000 | 0.000000 | 3.262868 |
| 1 | 0.190086 | 0.033801 | 0.654199 |
| 2 | 0.266093 | 0.047122 | 0.237484 |
| 10,000 | 0.360342 | -0.187123 | 0.154311 |

The results demonstrate how Gradient Descent gradually
reduces the loss and approaches the regression parameters
obtained using the analytical method.

---

## 📈 Results

### Statistical Analysis

| Metric | Result |
|---|---:|
| Mean X | 5.209455 |
| Mean Y | 1.690064 |
| Variance X | 1.942602 |
| Covariance | 0.700002 |

### Model Comparison

| Metric | Without Bias | With Bias |
|---|---:|---:|
| Weight | 0.326822 | 0.360342 |
| Bias | 0 | -0.187124 |
| MSE | 0.156650 | **0.154311** |

**Best Training Fit: Linear Regression With Bias**

The regression model with bias achieves a slightly
lower Mean Squared Error than the model without bias.

The positive regression weight indicates that teams
with more shots on target generally have higher
average goals scored per match.

According to the fitted model, an increase of one
average shot on target per match is associated with
approximately 0.36 additional goals per match.

---

## 💡 Prediction Example

Using the regression model with bias:

$$
\hat{y}=0.360342x-0.187124
$$

For a team averaging six shots on target per match:

$$
\hat{y}=0.360342(6)-0.187124
$$

$$
\hat{y}\approx1.975
$$

The model estimates approximately 1.97 goals per match.

This is an illustrative calculation using the fitted
regression equation, rather than an interactive prediction
feature in the current program.

---

## ⚙️ Program Structure

| Function | Purpose |
|---|---|
| `create_dataset()` | Imports Excel data and calculates X and Y |
| `calculate_statistics()` | Calculates means, variance and covariance |
| `without_bias()` | Calculates the regression weight without bias |
| `with_bias()` | Calculates the regression weight and bias |
| `predict()` | Calculates estimated goals scored |
| `calculate_mse()` | Calculates Mean Squared Error |
| `evaluate_model()` | Displays predictions, actual values and errors |
| `gradient_descent()` | Optimizes the weight and bias |
| `plot_regression()` | Displays the regression lines |
| `plot_loss()` | Displays training loss over iterations |
| `compare_models()` | Compares the MSE of both models |
| `main()` | Executes the complete program |

---

## 🛠️ Technologies Used

| Library | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Mathematical and statistical calculations |
| Pandas | Excel import and data preparation |
| Matplotlib | Graphs and visualizations |
| OpenPyXL | Excel file support |

---

## 📁 Project Structure

```text
champions-league-linear-regression/
│
├── champions_league.py
├── champions_league.xlsx
├── README.md
│
└── images/
    ├── regression_graph.png
    ├── gradient_descent.png
    └── model_comparison.png
```

---

## 💻 Installation and Usage

### Install Dependencies

```bash
python -m pip install numpy pandas matplotlib openpyxl
```

### Prepare the Dataset

Ensure that `champions_league.xlsx` is available in
the project directory.

### Run the Program

```bash
python champions_league.py
```

The program automatically:

1. Imports the Excel dataset.
2. Calculates the per-match averages.
3. Performs statistical calculations.
4. Calculates regression weights and bias.
5. Generates predictions and errors.
6. Calculates Mean Squared Error.
7. Performs Gradient Descent.
8. Compares both regression models.
9. Displays three graphs.

No interactive user input is required.

Close each graph window to display the next graph
if necessary.

---

## 🏁 Conclusion

The results demonstrate a positive linear relationship
between shots on target and goals scored within the
selected Champions League dataset.

The regression model with bias provides a slightly
better fit to the existing data.

Gradient Descent successfully reduces the training loss
from 3.262868 to approximately 0.154311 and approaches
the parameters obtained using Least Squares.

This project demonstrates how statistical calculations,
linear regression and optimization techniques can be
applied to football analytics.

### Limitations

- Only eight selected teams are included.
- Only one independent variable is considered.
- Other factors affecting goals scored are not considered.
- No independent test dataset is used.
- Model evaluation is performed on the training dataset.
- Future-match prediction accuracy is not verified.
- A statistical relationship does not establish causation.
- Original statistics require source verification.

---

## 📚 References

- [StatMuse Football](https://www.statmuse.com/fc)
- [UEFA Champions League](https://www.uefa.com/uefachampionsleague/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [OpenPyXL Documentation](https://openpyxl.readthedocs.io/)

---

## 🎓 Academic Information

**Course:** Machine Learning  
**Project:** Midterm Project  
**Topic:** Simple Linear Regression  
**Season:** UEFA Champions League 2023–2024  

---

<p align="center">
  ⚽ Football × Mathematics × Machine Learning
</p>
