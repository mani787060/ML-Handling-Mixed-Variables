# Handling Mixed Variables in Machine Learning

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Domain-Machine%20Learning-blue)](https://scikit-learn.org/)
[![Scikit-learn](https://img.shields.io/badge/Library-Scikit--learn-orange)](https://scikit-learn.org/)
[![Feature Engineering](https://img.shields.io/badge/Focus-Feature%20Engineering-green)](https://scikit-learn.org/stable/modules/compose.html)
[![Dataset](https://img.shields.io/badge/Dataset-Titanic-lightgrey)](https://www.kaggle.com/competitions/titanic)

## 📌 Project Overview

Real-world machine learning datasets often contain a combination of numerical, categorical, and mixed-type variables. These features cannot always be passed directly into machine learning algorithms because different data types require different preprocessing techniques.

This project explores **handling mixed variables in machine learning** using the Titanic dataset. It demonstrates how to identify different feature types, apply appropriate transformations, and combine the processed features into a consistent numerical representation.

The project focuses on Scikit-learn preprocessing techniques, including `StandardScaler`, `OneHotEncoder`, and `ColumnTransformer`, along with feature extraction strategies for alphanumeric columns.

The primary objective is to understand how different preprocessing operations can be organized into a structured workflow before training machine learning models.

---

## 🎯 Project Objectives

- Understand the difference between numerical, categorical, and mixed-type variables.
- Identify suitable preprocessing techniques for different feature types.
- Apply scaling to numerical features.
- Encode categorical variables into machine-readable representations.
- Extract useful information from alphanumeric features such as `Cabin` and `Ticket`.
- Use `ColumnTransformer` to organize transformations across multiple columns.
- Understand how preprocessing contributes to a consistent machine learning feature matrix.

---

## 🧩 Understanding Mixed Variables

A dataset may contain several types of variables, each requiring a different preprocessing strategy.

| Variable Type | Example Features | Typical Preprocessing |
|---|---|---|
| Continuous numerical | `Age`, `Fare` | Standardization |
| Discrete numerical | `SibSp`, `Parch` | Scaling or retaining as numerical features |
| Nominal categorical | `Sex`, `Embarked` | One-hot encoding |
| Alphanumeric | `Cabin`, `Ticket` | String extraction and encoding |

### 1. Numerical Features

Numerical variables represent measurable quantities.

Examples:
- `Age`
- `Fare`
- `SibSp`
- `Parch`

Numerical features can have very different ranges. Standardization helps bring selected numerical columns onto a comparable scale.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)
```

### 2. Categorical Features

Categorical variables represent groups or labels rather than measurable quantities.

Examples:
- `Sex`
- `Embarked`

One-hot encoding converts categorical values into numerical indicator columns.

```python
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(
    drop="first",
    handle_unknown="ignore"
)
```

Using `drop="first"` can reduce redundant encoded columns for certain models. It is a modelling choice rather than a requirement for every algorithm.

### 3. Alphanumeric Features

Some dataset columns contain a combination of letters, numbers, and symbols.

Examples:
- `Cabin`
- `Ticket`

These features may contain useful information that can be extracted through string processing.

For example, the leading alphabetic character in a cabin identifier can represent a deck category. Ticket strings may also contain prefixes and numeric portions that can be examined separately.

The usefulness of extracted features should be evaluated rather than assumed.

---

## ⚙️ Preprocessing Architecture

The project demonstrates how different transformations can be organized using Scikit-learn's `ColumnTransformer`.

Instead of applying the same operation to every column, `ColumnTransformer` allows separate preprocessing operations to be assigned to selected feature groups.

### Workflow

```text
             Raw Titanic Dataset
                      |
                      v
             Feature Identification
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
       Numeric    Categorical  Alphanumeric
       Features    Features      Features
          |           |           |
          v           v           v
    StandardScaler  OneHotEncoder  String
                                  Extraction
                                      |
                                      v
                                  Encoding
          |           |           |
          +-----------+-----------+
                      |
                      v
             ColumnTransformer
                      |
                      v
             Processed Feature Matrix
                      |
                      v
             Downstream ML Models
```

### Example: ColumnTransformer

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(
            drop="first",
            handle_unknown="ignore"
        ), categorical_features)
    ],
    remainder="drop"
)
```

Here, `numerical_features` and `categorical_features` represent the corresponding column selections defined during preprocessing.

The example illustrates the routing concept. Additional feature extraction or imputation steps can be incorporated according to the dataset and the implementation.

---

## 🔬 Key Implementation Areas

The repository explores the following preprocessing concepts:

**1. Feature Identification**

Identifying numerical, categorical, and alphanumeric columns based on their data types and contents.

**2. String Feature Extraction**

Examining mixed-type columns such as `Cabin` and `Ticket` and extracting potentially useful components.

**3. Missing Value Handling**

Understanding how missing values affect preprocessing and why imputation strategies should be learned from training data.

**4. Numerical Scaling**

Applying `StandardScaler` to selected numerical features to standardize their distributions.

**5. Categorical Encoding**

Using `OneHotEncoder` to represent nominal categorical variables numerically.

**6. ColumnTransformer**

Combining different transformations into a centralized preprocessing structure.

**7. Processed Feature Verification**

Checking the resulting feature matrix and its dimensions to ensure that the transformed features are suitable for downstream machine learning workflows.

---

## 📊 Feature Transformation Reference

| Feature | Variable Type | Preprocessing Technique |
|---|---|---|
| `Age` | Numerical | StandardScaler |
| `Fare` | Numerical | StandardScaler |
| `SibSp` | Discrete numerical | Numerical handling |
| `Parch` | Discrete numerical | Numerical handling |
| `Sex` | Categorical | OneHotEncoder |
| `Embarked` | Categorical | OneHotEncoder |
| `Cabin` | Alphanumeric | Feature extraction and encoding |
| `Ticket` | Alphanumeric | String analysis and feature extraction |

*The exact transformation applied to each column depends on the preprocessing implementation and selected feature groups.*

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing and feature transformation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Jupyter Notebook | Interactive development environment |

---

## 📁 Repository Structure

```text
ML-Handling-Mixed-Variables/
│
├── Handle-Mixed-Variables.ipynb
├── Titanic-Disaster.ipynb
└── README.md
```

The notebooks contain the project implementation and related exploration. The Titanic CSV dataset should be made available separately if it is not included in the repository.

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/mani787060/ML-Handling-Mixed-Variables.git

cd ML-Handling-Mixed-Variables
```

### 2. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 4. Explore the Notebooks

Open `Handle-Mixed-Variables.ipynb` to explore the mixed-variable preprocessing workflow.

You can also explore `Titanic-Disaster.ipynb` for the related Titanic dataset work.

---

## 💡 Key Learning Outcomes

By working through this project, you can develop an understanding of:

- How to distinguish between numerical, categorical, and alphanumeric variables.
- Why different feature types require different preprocessing operations.
- How numerical scaling and categorical encoding work.
- How to extract potentially useful information from string-based features.
- How `ColumnTransformer` simplifies preprocessing across heterogeneous datasets.
- Why preprocessing operations should be fitted using training data to avoid data leakage.

---

## 🔮 Possible Improvements

The preprocessing workflow can be extended further by:

- Combining imputers, encoders, and scalers using Scikit-learn Pipelines.
- Adding cross-validation for more reliable evaluation.
- Comparing different encoding strategies.
- Evaluating the contribution of extracted `Cabin` and `Ticket` features.
- Integrating the preprocessing workflow with classification algorithms.

---

## 👨‍💻 Author

**Mani Ratan**

B.Tech Computer Science and Engineering (AI & Data Science)

- GitHub: [@mani787060](https://github.com/mani787060)
- Kaggle: [@mani787060](https://www.kaggle.com/mani787060)
- LinkedIn: [Mani Ratan](https://www.linkedin.com/in/mani-ratan-159963289/)

---

## 📄 License

This project is intended for educational and learning purposes. Add a license file to the repository if you want to specify reuse and distribution permissions.
