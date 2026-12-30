# Data Science Assignment

## Task 1 · General Questions

### 1. What is your preferred language when building predictive models and why?

My preferred language is Python. I can use it throughout a modeling project, from cleaning and exploring the data to visualizing results and comparing models. I use pandas to prepare data, Matplotlib to understand patterns and inspect model errors, and libraries such as scikit-learn and PyTorch to build models. Working in one language makes it easier for me to try different approaches and keep the analysis reproducible.

### 2. Provide an example of when you used SQL to extract data.

My SQL experience so far comes from practice exercises. In my projects, I have mainly used Python to extract, clean, and prepare data for analysis.

### 3. Give an example of a situation where you disagreed upon an idea or solution design with a co-worker. How did you handle the case?

My experience has been primarily in academia, so I can describe how I would handle a disagreement about a proposed solution on a data science team. I would first ask my colleague to walk me through their reasoning and clarify what they want the solution to achieve. That might reveal a constraint I had overlooked or give me a reason to revise my view. If I still preferred a different approach, I would explain how it addresses the same goal and discuss the trade-offs. If we could test both approaches quickly, I would suggest agreeing on an evaluation criterion and using a small experiment to help us decide.

### 4. What are your greatest strengths and weaknesses and how will these affect your performance here?

One of my greatest strengths is my ability to work through unfamiliar problems and learn the tools I need to solve them. During my PhD, I learned to break down complex questions, identify which assumptions mattered, and apply new methods in my research. As a data scientist, I would use that same approach to clarify the problem and choose a practical way to address it.

One area I’m working on is knowing how much time to spend on a question. I’m curious and sometimes go deeper into a secondary issue than the project needs. At work, I would clarify the priority and expected deliverable upfront, then set a time limit for exploratory work. That would help me deliver the most important work on time while keeping track of questions worth revisiting.

## Task 2 · Bank Customer Churn Prediction

I compared logistic regression, random forest, and histogram gradient boosting on a stratified 80/20 split. I used cross-validation on the training split to tune tree models and out-of-fold predictions to choose an F1 threshold for each candidate. I selected the final model by validation ROC-AUC.

The selected HistGradientBoosting model achieved **0.8897 ROC-AUC**, **0.7297 average precision**, and **0.3195 log loss** on validation. Its cross-validation threshold raised recall from **55.4% to 67.2%** compared with 0.5. I refit the pipeline on all labeled rows to generate probabilities for the unlabeled test set.

[Task 2 README and run instructions](bank-customer-churn-prediction/README.md)

## Task 3 · MNIST Digit Classification

I used a stratified 70/15/15 split of the official training set to train CNNs, select checkpoints, and compare architectures. The experiments covered kernel sizes, downsampling, learning-rate schedules, weighted loss, and class balancing. A mixed-kernel CNN led the initial val2 comparison, but its average gain over three additional paired seeds was **0.060 percentage points** in macro-F1. I selected the smaller `deep_3x3` model for the final evaluation.

On the official 10,000-image test set, `deep_3x3` achieved **99.15% accuracy** and **0.9914 macro-F1**, with **85 errors**.

[Task 3 README and notebook instructions](mnist-digit-classification/README.md)
