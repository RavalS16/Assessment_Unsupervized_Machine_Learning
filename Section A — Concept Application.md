Section A — Concept Application

Q1. Mean, median and skewness

The mean is affected by extreme delivery times above 90 minutes, making it higher than the time most customers experience. The median is a better measure of typical delivery time because it is less affected by outliers. The distribution is positively or right-skewed, with a long tail extending towards higher delivery times.

Q2. Bayes' theorem

Given:
- Prior probability of fraud = 0.05
- Probability of flagging a fraudulent order = 0.90
- Probability of flagging a legitimate order = 0.08
\[
P(F|Flag)=\frac{P(Flag|F)P(F)}
{P(Flag|F)P(F)+P(Flag|L)P(L)}
\]

\[
=\frac{0.90\times0.05}
{(0.90\times0.05)+(0.08\times0.95)}
\]

\[
=\frac{0.045}{0.121}=0.3719
\]

Answer: 37.19%

This may surprise a stakeholder because even though the model detects fraud correctly 90% of the time, many legitimate orders are also flagged. Since fraud is uncommon, a flagged order is not necessarily fraudulent.

Q3. Preprocessing problems
1. Missing restaurant ratings: fill missing numeric values using the column mean. Missing values can cause errors or inconsistent model training.
2. Categorical text features: apply one-hot encoding to payment method and cuisine type. Machine learning models generally require numeric input, so leaving text categories unencoded prevents the model from processing them correctly.
The assessment's large training–test accuracy gap also warrants checking overfitting and ensuring preprocessing is fitted on training data only.

Q4. Accuracy versus recall

Accuracy can be misleading because only 1% of orders are fraudulent. A model could predict almost every order as legitimate and still achieve high accuracy.

Recall is:
\[
Recall=\frac{TP}{TP+FN}
\]

For Model B:
\[
Recall=\frac{420}{500}=84\%
\]

Model B should be selected because it identifies 84% of fraudulent orders, which better supports the finance team's priority of minimising undetected fraud.

Q5. K-Means versus DBSCAN

K-Means divides data into a specified number of clusters and works well when groups are reasonably compact and have similar density. DBSCAN groups nearby dense points and identifies outliers as noise.

K-Means is recommended because the customers naturally form 3–4 similar-density groups and there are very few outliers. One limitation is that K-Means requires the number of clusters to be selected in advance and can be affected by outliers and feature scaling.

Q6. PCA before K-Means

PCA reduces the number of features by transforming correlated variables into new, uncorrelated principal components. The first components retain the greatest amount of variance in the data.

The explained variance ratio helps decide how many components to retain. For example, the team may retain enough components to explain around 90–95% of the total variance. Retaining more components preserves more information but reduces the benefits of dimensionality reduction; retaining fewer components simplifies the model but may lose useful information.