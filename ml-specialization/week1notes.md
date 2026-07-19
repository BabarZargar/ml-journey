# Andrew Ng's ML Specialization - Week 1 Notes
## Course 1: Supervised Machine Learning: Regression and Classification

---

## Part 1: Overview of Machine Learning

### What is Machine Learning?
- **Definition**: Field of computer science that gives computers the ability to learn from data without being explicitly programmed
- **Key idea**: Instead of hardcoding rules, we let algorithms discover patterns from data

### Two Types of Machine Learning

#### Supervised Learning
- **What it is**: Learning from labeled data (you provide input-output pairs)
- **Goal**: Learn a function that maps inputs → outputs
- **When to use**: When you have labeled training data
- **Examples**:
  - Predicting house prices (input: house features → output: price)
  - Email spam detection (input: email → output: spam or not spam)
  - Medical diagnosis (input: symptoms → output: disease/no disease)

#### Unsupervised Learning
- **What it is**: Finding hidden patterns in unlabeled data
- **Goal**: Discover structure or groupings in data
- **When to use**: When you don't have labeled outputs
- **Examples**:
  - Customer segmentation (grouping similar customers)
  - Dimensionality reduction (finding the most important features)
  - Anomaly detection (finding unusual data points)

### Key Difference
| Aspect | Supervised | Unsupervised |
|--------|-----------|------------|
| **Data** | Labeled (x, y) pairs | Unlabeled data |
| **Goal** | Learn mapping x → y | Find hidden patterns |
| **Feedback** | You guide the learning | Algorithm explores |

---

## Part 2: Regression Model

### What is Regression?
- **Definition**: Predicting continuous numerical values
- **vs Classification**: Classification predicts categories (discrete), regression predicts numbers (continuous)
- **Example**: Predicting house prices, temperature, stock prices

### Linear Regression

#### The Model (Single Variable - Univariate)
```
f(x) = wx + b
```
- **f(x)**: prediction for input x
- **w**: weight/slope (controls how much x influences output)
- **b**: bias/intercept (baseline prediction)
- **Goal**: Find w and b that make predictions accurate

#### Intuition
- The simplest model: a straight line through the data
- w controls the slope (steepness)
- b controls where the line crosses the y-axis
- We want to find the line that fits the data best

---

## Part 3: Cost Function

### What is a Cost Function?
- **Purpose**: Measures how wrong our predictions are (quantifies "badness" of our model)
- **Goal**: Minimize the cost function → find w and b that make best predictions
- **Interpretation**: Lower cost = better predictions

### Mean Squared Error (MSE) Cost Function
```
J(w, b) = (1/2m) × Σ(f(x^(i)) - y^(i))²

where:
- m = number of training examples
- f(x^(i)) = predicted value for example i
- y^(i)) = actual value for example i
- Σ = sum over all training examples
- The (1/2) is for convenience in calculus
```

### Breaking it Down
1. **f(x^(i)) - y^(i))**: Prediction error for one example
2. **(f(x^(i)) - y^(i))²**: Square the error (makes big errors bigger, small errors smaller)
3. **Σ(...)**: Sum up all squared errors
4. **(1/2m) ×**: Average the squared errors

### Why Square the Error?
- Penalizes large errors more than small ones
- Treats positive and negative errors the same way
- Mathematically convenient for optimization

### Cost Function Intuition
- When predictions are perfect: J = 0 (best possible)
- When predictions are far off: J is large (bad)
- Our job: Find w and b that minimize J

### Visualization
- In 2D (w and b as axes): J forms a bowl/parabola shape
- Minimum at the bottom of the bowl
- We need to find that minimum point

---

## Part 4: Linear Regression with Multiple Variables

### Multivariate Linear Regression
```
f(x) = w₁x₁ + w₂x₂ + ... + wₙxₙ + b

Or in vector form:
f(x) = w·x + b
```

### Key Differences from Univariate
- **Univariate**: 1 feature (x) → 1D problem
- **Multivariate**: n features (x₁, x₂, ..., xₙ) → n-dimensional problem
- **Example**: Predict house price using:
  - x₁ = size
  - x₂ = number of bedrooms
  - x₃ = age of house
  - etc.

### Vectorization
- **Non-vectorized**: Loop through each feature, multiply and add
- **Vectorized**: Use matrix multiplication (w·x)
- **Why it matters**: Vectorized code is 100-1000x faster in NumPy!

#### Example (House Price Prediction)
```python
# Non-vectorized (slow)
f = w[0]*x[0] + w[1]*x[1] + w[2]*x[2] + b

# Vectorized (fast)
f = np.dot(w, x) + b
```

### Cost Function (Multivariate)
```
J(w, b) = (1/2m) × Σ(f(x^(i)) - y^(i))²
```
- **Same formula as before** (w and b are now vectors/scalars respectively)
- Now we need to find optimal w₁, w₂, ..., wₙ and b

---

## Part 5: Feature Scaling & Normalization

### Why Feature Scaling?
**Problem**: When features have very different ranges, optimization becomes slow and inefficient

#### Example
- Feature 1: House size (100-10,000 sq ft) — large range
- Feature 2: Number of bedrooms (1-10) — small range
- The cost function becomes elongated/elliptical, not circular
- Gradient descent zigzags inefficiently to the minimum

### Normalization Techniques

#### Standardization (Z-score normalization)
```
x_scaled = (x - mean) / standard_deviation
```
- Centers data around 0
- Scales to typical range of [-1, 1] to [3, 3]
- **Best for**: Most ML algorithms

#### Min-Max Scaling (Normalization)
```
x_scaled = (x - min) / (max - min)
```
- Scales to [0, 1] range
- **Best for**: When you need bounded values

#### Mean Normalization
```
x_scaled = (x - mean) / (max - min)
```
- Scales to approximately [-0.5, 0.5]

### When to Use
- Use standardization for gradient descent (speeds up convergence)
- Helps when features have wildly different scales
- **Important**: Fit scaling on training data, then apply same scaling to test data

---

## Part 6: Gradient Descent

### What is Gradient Descent?
- **Purpose**: Algorithm to find the minimum of the cost function (optimal w and b)
- **Intuition**: Imagine you're on a hill and want to reach the valley. You look around, find the steepest downhill direction, take a step, repeat.

### The Algorithm
```
Repeat until convergence:
    w = w - α × (∂J/∂w)
    b = b - α × (∂J/∂b)
```

### Key Components

#### Learning Rate (α)
- **What it is**: How big a step you take downhill each iteration
- **Too small**: Takes forever to converge (slow)
- **Too large**: Might overshoot the minimum, diverge, or oscillate
- **Typical values**: 0.01, 0.03, 0.1, 0.3, 1, 3, 10 (try in order)
- **How to choose**: Start with 0.01, increase by 3x if training too slow, decrease by 3x if overshooting

#### Gradient (∂J/∂w and ∂J/∂b)
- **What it is**: Direction of steepest increase of cost function
- **Why we use it**: Negative gradient = steepest downhill direction
- **Interpretation**: How much J changes when we change w or b slightly

### Gradient Descent Intuition
1. **Start**: Pick random w and b
2. **Each iteration**:
   - Calculate cost J(w, b)
   - Calculate gradients (how steep is the hill?)
   - Take a step in the negative gradient direction (go downhill)
   - Update w and b
3. **Stop**: When gradient becomes very small (reached minimum)

### Convergence
- **What it means**: Cost function stops decreasing meaningfully
- **In practice**: Plot cost vs iteration number, should see J smoothly decreasing
- **If it's bouncing around**: Learning rate is too high
- **If it's barely changing**: Learning rate might be too low or model is stuck

---

## Part 7: Practical Implementation Tips

### Common Pitfalls

#### 1. Forgetting Feature Scaling
- **Problem**: Gradient descent converges very slowly
- **Solution**: Always scale features first

#### 2. Learning Rate Too High
- **Problem**: Cost function increases or oscillates wildly
- **Sign**: J goes up instead of down
- **Solution**: Decrease α by 3x and retry

#### 3. Learning Rate Too Low
- **Problem**: Takes thousands of iterations to converge
- **Solution**: Increase α by 3x

#### 4. Not Checking Convergence
- **Problem**: Algorithm runs for 1000s of iterations but cost barely changes
- **Solution**: Plot learning curves, set early stopping criteria

### Implementation Checklist
- [ ] Load data
- [ ] Visualize data (scatter plot, check for outliers)
- [ ] Scale features (standardization)
- [ ] Initialize w and b (usually to 0 or small random values)
- [ ] Set learning rate α (start with 0.01)
- [ ] Run gradient descent for N iterations
- [ ] Plot cost vs iteration (should decrease smoothly)
- [ ] Make predictions on new data
- [ ] Evaluate predictions (calculate error)

---

## Summary Table: Key Formulas

| Concept | Formula |
|---------|---------|
| Linear Regression (univariate) | f(x) = wx + b |
| Linear Regression (multivariate) | f(x) = w·x + b |
| Cost Function (MSE) | J(w,b) = (1/2m) × Σ(f(x^(i)) - y^(i))² |
| Gradient w | ∂J/∂w = (1/m) × Σ(f(x^(i)) - y^(i)) × x^(i) |
| Gradient b | ∂J/∂b = (1/m) × Σ(f(x^(i)) - y^(i)) |
| Gradient Descent Update w | w = w - α × ∂J/∂w |
| Gradient Descent Update b | b = b - α × ∂J/∂b |
| Standardization | x_scaled = (x - mean) / std_dev |

---

## Key Takeaways (Review These!)
1. **Supervised learning** = learning from labeled data
2. **Regression** = predicting continuous numbers
3. **Cost function** = measures how wrong predictions are
4. **Gradient descent** = algorithm to minimize cost function
5. **Feature scaling** = speeds up gradient descent dramatically
6. **Learning rate** = controls step size; tune carefully
7. **Vectorization** = make code 100-1000x faster using NumPy

---

## Practice Questions to Test Yourself
1. What's the difference between supervised and unsupervised learning? Give examples.
2. Why do we use a cost function? What does minimizing it mean?
3. Explain gradient descent in your own words (as if teaching someone).
4. When would feature scaling help? When is it unnecessary?
5. Your learning curve shows cost function increasing. What's likely wrong?
6. Why square the error instead of taking absolute value?
7. How do you pick the learning rate α?

---

## Next Steps After This
- Implement linear regression from scratch (don't copy-paste!)
- Try different learning rates and observe convergence
- Practice feature scaling on different datasets
- Understand why gradient descent works (optional: read about calculus/derivatives)