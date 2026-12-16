# Smart Cart – Customer Segmentation

A customer segmentation project built in Python using unsupervised machine learning. The notebook explores customer demographic, household, purchasing, and campaign-response data, then applies dimensionality reduction and clustering to identify groups of customers with similar characteristics.

The project is implemented in `Smart_cart.ipynb`.

## Project workflow

### 1. Load and inspect the data
- Load `smartcart_customers.csv` with Pandas.
- Inspect the dataset structure and sample records.

### 2. Handle missing values
- Impute missing values in the `Income` column using the median.

### 3. Feature transformation and engineering
The notebook creates and transforms several customer features:
- `Age`: calculated from `Year_Birth` using 2027 as the reference year.
- `Children`: combines `Kidhome` and `Teenhome`.
- `Total_Expense`: sums spending across wine, fruit, meat, fish, sweets, and gold products.
- `Customer_Tenure_Days`: calculates the time since the customer registration date, using the latest registration date in the dataset as the reference.
- Groups marital-status categories into `Partner` and `Alone`.
- Groups education categories into `Graduate`, `Post_Graduate`, and `Under_Graduate`.
- `Total_Purchase`: sums web, catalogue, and store purchases.
- Renames `Marital_Status` to `Living_with`.

### 4. Clean and explore the data
- Removes selected original columns after feature creation.
- Uses pair plots to inspect selected numerical features.
- Filters records with `Income` of 600,000 or more and `Age` of 90 or more.
- Examines numeric feature correlations with a heatmap.

### 5. Encode and scale features
- Applies one-hot encoding to `Education` and `Living_with`.
- Converts the resulting feature table to integer values.
- Standardizes the features using `StandardScaler`.

### 6. Dimensionality reduction with PCA
- Applies Principal Component Analysis (PCA).
- Explores 2-component and 3-component representations.
- Visualizes the transformed customers using 2D and 3D scatter plots.
- Checks the explained variance ratio.

### 7. Choose the number of clusters
The notebook explores cluster counts from 1 to 10 using:
- **Elbow Method:** compares Within-Cluster Sum of Squares (WCSS).
- **Silhouette Score:** evaluates how well-separated the clusters are.

The notebook then uses 4 clusters for the clustering experiments.

### 8. Customer clustering
Two clustering algorithms are applied to the PCA-transformed data:
- **K-Means**
- **Agglomerative Clustering** with Ward linkage

The notebook visualizes the resulting cluster assignments in 3D PCA space and includes plots for examining customer income and total spending by cluster.

## Dataset

The notebook expects a CSV file named:

```text
smartcart_customers.csv
```

The dataset is expected to contain customer information used in the notebook, including demographic and household fields, income, product spending, purchase-channel activity, registration date, and campaign-response information.

Place the CSV file in the same directory as the notebook, or update the file path in the data-loading cell. The dataset is not included in this repository unless you add it.

## Technologies and libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- kneed
- Jupyter Notebook

## Installation

Install the required packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn kneed jupyter
```

## Run the project

1. Clone or download this repository.
2. Place `smartcart_customers.csv` in the project directory.
3. Install the dependencies.
4. Start Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

5. Open `Smart_cart.ipynb` and run the cells in order.

## Project objective

The objective is to explore customer behaviour and segment customers based on similarities in their demographic and purchasing features. These segments can help support customer analysis and more targeted marketing strategies.

## Notes

- This is an **unsupervised customer segmentation** project, not a supervised loan or purchase prediction model.
- The notebook sets the number of clusters to 4 for both K-Means and Agglomerative Clustering after exploring cluster-selection methods.
- The README does not claim a particular clustering algorithm is better; no comparative evaluation conclusion is recorded in the notebook.
