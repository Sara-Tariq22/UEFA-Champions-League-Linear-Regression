
# ⚽ UEFA Champions League — Linear Regression

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Season](https://img.shields.io/badge/Season-2023%2F2024-green)

## 📖 Project Overview

This machine learning project investigates the relationship
between shots on target and goals scored in the UEFA
Champions League 2023–2024 season.

Using data from eight selected teams, the project applies
Simple Linear Regression with and without bias, statistical
analysis, derivatives and Gradient Descent.

**Research Question:** Can we estimate the average number
of goals scored by a team based on its average number
of shots on target per match?

---

## 📊 Visualizations

### Linear Regression

![Regression Graph](images/regression_graph.png)

Comparison of the regression lines with and without bias.

### Model Training and Evaluation

<table>
  <tr>
    <td align="center" width="50%">
      <b>Gradient Descent</b>
      <img src="images/gradient_descent.png" width="100%">
    </td>
    <td align="center" width="50%">
      <b>Loss Function</b>
      <img src="images/loss_function.png" width="100%">
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <b>Model Comparison</b><br>
      <img src="images/model_comparison.png" width="65%">
    </td>
  </tr>
</table>

---

## 🏆 Dataset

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

Data reference: [StatMuse](https://www.statmuse.com/fc/ask/most-shots-on-target-per-game-teams-2024?l=ucl)

---

## 🧠 Methodology

```mermaid
flowchart TD
    A[Dataset Preparation] --> B[Statistical Analysis]
    B --> C[Linear Regression]
    C --> D[Predictions and Loss]
    D --> E[Derivatives and Gradients]
    E --> F[Gradient Descent]
    F --> G[Model Evaluation]
```

The project covers:

- Mean, variance, covariance and correlation.
- Linear regression with and without bias.
- Predictions, errors and squared errors.
- SSE, SST, MSE, R² and RMSE.
- First, second and partial derivatives.
- Gradients and learning rates.
- Gradient Descent and library verification.

---

## 📐 Mathematical Models

### Without Bias

$$
\hat{y}=wx
$$

$$
w=\frac{\sum xy}{\sum x^2}
$$

Final model:

$$
\hat{y}=0.326822x
$$

### With Bias

$$
\hat{y}=wx+b
$$

$$
w=\frac{Cov(X,Y)}{Var(X)}
$$

$$
b=\bar{y}-w\bar{x}
$$

Final model:

$$
\hat{y}=0.360342x-0.187124
$$

### Loss Function

Mean Squared Error is used to measure and minimize
the prediction error.

$$
MSE=\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2
$$

---

## 🚀 Gradient Descent

Gradient Descent is implemented manually to optimize
the weight and bias by minimizing the loss function.

$$
w_{new}=w_{old}-\alpha\frac{\partial L}{\partial w}
$$

$$
b_{new}=b_{old}-\alpha\frac{\partial L}{\partial b}
$$

Three learning rates are tested over 10,000 iterations.

| Learning Rate | Initial Loss | First Iteration | Final Loss |
|---:|---:|---:|---:|
| 0.001 | 3.262868 | 2.901303 | 0.154609 |
| 0.01 | 3.262868 | 0.654199 | 0.154311 |
| 0.03 | 3.262868 | 2.150051 | 0.154311 |

The results demonstrate how the learning rate affects
the speed of convergence.

---

## 📈 Results

### Statistical Analysis

| Metric | Result |
|---|---:|
| Mean X | 5.209455 |
| Mean Y | 1.690064 |
| Variance X | 1.942602 |
| Variance Y | 0.406551 |
| Covariance | 0.700002 |
| Correlation | 0.787680 |

### Model Comparison

| Metric | Without Bias | With Bias |
|---|---:|---:|
| Weight | 0.326822 | 0.360342 |
| Bias | 0 | -0.187124 |
| SSE | 1.253197 | 1.234485 |
| SST | 3.252409 | 3.252409 |
| MSE | 0.156650 | **0.154311** |
| R² | 61.47% | **62.04%** |
| RMSE | 0.395790 | **0.392824** |

**Best Training Fit: Linear Regression With Bias**

The model with bias achieves a lower training loss
and explains approximately 62% of the variation in
goals scored within the selected dataset.

The mathematical results are also verified using
NumPy and Scikit-learn.

---

## 🛠️ Technologies Used

| Library | Purpose |
|---|---|
| NumPy | Mathematical calculations |
| Pandas | Data preparation and tables |
| Matplotlib | Graphs and visualizations |
| Scikit-learn | Model verification |

---

## 📁 Project Structure

```text
champions-league-linear-regression/
│
├── champions_league.py
├── README.md
│
└── images/
    ├── regression_graph.png
    ├── gradient_descent.png
    ├── loss_function.png
    └── model_comparison.png
```

---

## 💻 Installation and Usage

### Install Dependencies

```bash
python -m pip install numpy pandas matplotlib scikit-learn
```

### Run the Program

```bash
python champions_league.py
```

The program automatically performs all calculations,
trains both regression models, compares learning rates
and displays four graphs.

No interactive user input is required.

---

## 🏁 Conclusion

The results demonstrate a positive linear relationship
between shots on target and goals scored.

The regression model with bias achieves a slightly
better training fit, while Gradient Descent approaches
the optimal parameters obtained using Least Squares.

This project demonstrates how mathematical concepts
can be applied to real-world football analytics.

### Limitations

- Only eight selected teams are included.
- Only one independent variable is considered.
- No independent test dataset is used.
- Other factors affecting goals are not considered.
- Original statistics require source verification.

---

## 📚 References

- [StatMuse Football](https://www.statmuse.com/fc)
- [UEFA Champions League](https://www.uefa.com/uefachampionsleague/)
- [NumPy](https://numpy.org/doc/)
- [Scikit-learn](https://scikit-learn.org/stable/)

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
