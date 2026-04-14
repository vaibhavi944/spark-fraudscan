# Credit Card Fraud Detection with PySpark MLlib

A machine learning project for detecting fraudulent credit card transactions at scale using distributed computing with Apache Spark and MLlib.

## Overview

This project builds a binary classification pipeline to identify fraudulent credit card activity from large-scale transaction data. It uses PySpark for distributed preprocessing and MLlib for scalable model training, deployed on a cloud cluster.

## Dataset

The dataset contains credit card transaction records with the following features:

- Transaction details (merchant, amount, currency, country, city)
- Card information (card type, card presence)
- Temporal features (timestamp, transaction hour, weekend flag)
- Risk indicators (high-risk merchant, distance from home location)
- Device and channel metadata
- Target variable: `is_fraud` (binary classification)

**Dataset Statistics:**

- Total transactions: ~7.5M
- Fraud cases: ~1.5M (20%)
- Non-fraud cases: ~6M (80%)

## Technology Stack

- **Apache Spark**: Distributed data processing engine
- **PySpark**: Python API for Apache Spark
- **MLlib**: Spark's scalable machine learning library
- **Python**: Primary programming language
- **Jupyter Notebook**: Development and experimentation environment

## Project Structure

```bash
CreditCardFraudDetection/
├── pipeline.ipynb          # Main notebook with end-to-end ML pipeline
├── README.md               # Project documentation
└── data/                   # Dataset files (not included in repo)
```

## Methodology

### 1. Data Preprocessing

- **Feature Selection**: Dropped high-cardinality columns (transaction IDs, raw timestamps, device fingerprints)
- **Data Cleaning**: Resolved missing values and corrected data types
- **Feature Engineering**:
  - String indexing for categorical variables
  - One-hot encoding for multi-class categorical features
  - Feature vector assembly using `VectorAssembler`
  - Feature normalization with `StandardScaler`

### 2. Model Development

- **Algorithm**: Logistic Regression (binary classification)
- **Train-Test Split**: 80/20 stratified split
- **Distributed Training**: Leveraged Spark's parallel processing across cluster nodes

### 3. Model Evaluation

- **Primary Metric**: AUC-ROC = 0.845
- **Confusion Matrix Analysis**: Assessed precision, recall, and F1-score
- **Class Imbalance Handling**: Applied threshold tuning for better fraud recall

## Key Results

- **AUC Score**: 0.845 — strong discrimination between fraud and legitimate transactions
- **Model Approach**: Conservative threshold yielding high precision with moderate recall
- **Scalability**: Successfully processed a 3GB+ dataset using distributed Spark execution

## Implementation Highlights

### Distributed Data Processing

```python
# Spark session configuration
spark = SparkSession.builder \
    .appName('CreditFraudDetection') \
    .master('local[*]') \
    .config("spark.driver.memory", "8g") \
    .getOrCreate()

# Data partitioning for parallel processing
txn_df = spark.read.csv(path, header=True, inferSchema=True)
print(f"Data distributed across {txn_df.rdd.getNumPartitions()} partitions")
```

### ML Pipeline

```python
# Feature preprocessing pipeline
pipeline = Pipeline(stages=indexers + encoders + [assembler, scaler])
pipeline_model = pipeline.fit(txn_df)
preprocessed_df = pipeline_model.transform(txn_df)

# Model training and evaluation
lr = LogisticRegression(featuresCol="scaled_features", labelCol="is_fraud")
model = lr.fit(train_df)
predictions = model.transform(test_df)
```

## Google Cloud Dataproc Deployment

This project was deployed and executed on a real Google Cloud Dataproc cluster.

### Proof of Deployment

- **Cluster:** 3-node Dataproc cluster (`n1-standard-4` workers) in `us-central1`
- **Data Source:** Google Cloud Storage (`gs://fin_data_bucket/transactions_dataset.csv`)
- **Job Submission:** Used `gcloud dataproc jobs submit pyspark`
- **Distributed Execution:** Verified via Spark logs and job output

#### Example Output

```txt
Master: yarn
App Name: CreditFraudDetection
Number of partitions : 22
Test AUC : 0.84
+------+---------+-------+
|actual|predicted|  count|
+------+---------+-------+
|     0|        0|1197521|
|     1|        0| 168253|
|     1|        1| 129903|
+------+---------+-------+
```

#### Screenshots

1. **Cluster**
![Dataproc Cluster](image.png)

2. **Job Output**
![Job Output](output.png)

## Challenges and Solutions

1. **Memory Management**:
   - Issue: `OutOfMemoryError` encountered with the full 3GB+ dataset
   - Solution: Increased driver memory allocation and optimized partition count

2. **Class Imbalance**:
   - Issue: 80/20 class split introduced prediction bias toward non-fraud
   - Solution: Adjusted decision threshold and used AUC-ROC as the primary metric

3. **High Cardinality Features**:
   - Issue: Several features had too many unique values for direct encoding
   - Solution: Cardinality-based feature selection before pipeline assembly

## Usage

1. **Setup Environment**:

   ```bash
   pip install pyspark
   ```

2. **Run the Pipeline**:

   ```python
   # Open pipeline.ipynb in Jupyter Notebook
   # Execute cells sequentially
   ```

3. **Model Training**:

   ```python
   # The notebook includes the full pipeline from data ingestion to evaluation
   ```

## Performance Considerations

- **Scalability**: Architected for multi-node distributed execution
- **Memory Optimization**: Driver and executor memory tuned for large datasets
- **Data Partitioning**: Balanced partition strategy for efficient parallel workloads

## Future Improvements

- Experiment with ensemble models (Random Forest, Gradient Boosted Trees)
- Integrate Spark Structured Streaming for real-time fraud scoring
- Add automated feature selection and importance ranking
- Implement k-fold cross-validation and hyperparameter tuning via `CrossValidator`

## License

This project is intended for educational and research purposes.

## Contact

For questions or collaboration, feel free to reach out via GitHub.