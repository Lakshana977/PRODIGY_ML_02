# Task-02: Customer Segmentation with K-Means

Groups the customers of a retail store by annual income and spending score.

## Dataset
[Mall Customer Segmentation](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

Download `Mall_Customers.csv` and place it in the project folder. It has 200 customers. It has no item-level purchase history, so the spending score is used to represent buying behaviour.

## How to run
```bash
pip install -r requirements.txt
python customer_segmentation.py
```

## Method
1. Select annual income and spending score.
2. Standardise both features.
3. Try 2 to 10 clusters, using the elbow method and silhouette score.
4. Fit K-means with the best number of clusters.

## Choosing the number of clusters
Five clusters gave the best silhouette score (0.555).

![Choosing k](choosing_k.png)

## Results
| Cluster | Customers | Avg income (k$) | Avg spending score | Segment |
|---|---|---|---|---|
| 0 | 81 | 55.3 | 49.5 | Average income, average spending |
| 1 | 39 | 86.5 | 82.1 | High income, high spending |
| 2 | 22 | 25.7 | 79.4 | Low income, high spending |
| 3 | 35 | 88.2 | 17.1 | High income, low spending |
| 4 | 23 | 26.3 | 20.9 | Low income, low spending |

![Customer segments](customer_clusters.png)

## Business ideas
- **High income, high spending:** loyalty rewards and premium offers.
- **High income, low spending:** targeted campaigns to increase visits.
- **Low income, high spending:** discounts and value bundles.
