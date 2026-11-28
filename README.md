# Reducing Inventory Waste in Grocery Stores

### PROJECT OVERVIEW
This project investigates whether machine learning models can predict food spoilage risk in grocery stores using operational and inventory-related features. A Naive Benchmark, k-Nearest Neighbours (kNN), Logistic Regression, and Random Forest were evaluated on a dataset containing 100,000 records. The best-performing model was Random Forest, achieving a test Macro F1 score of 0.5237 and spoiled-class Precision of 0.2400, while Logistic Regression achieved the highest spoiled-class Recall (0.5617) and PR-AUC (0.2454).

### ENVIRONMENT SETUP

#### Software
- Python 3.13+
- pandas
- NumPy
- scikit-learn
- matplotlib
- seaborn
#### Hardware Tested
- Google Colab CPU Runtime

#### Installation Commands
Run this command to install the software needed to run the environment:
`pip install pandas numpy scikit-learn matplotlib seaborn`
### DATA SETUP

#### Dataset
- **Name:** Perishable Goods Management Dataset
- **Source:** https://www.kaggle.com/datasets/likithagedipudi/perishable-goods-management
- **License:** CC0 Public Domain

#### Download the Dataset
- **url** = "https://drive.google.com/uc?export=download&id=1mtKaQBoUcGrpH2ppFvM6JPbYfzYeu_4E"

### MAIN RESULT REGENERATION
#### Regenerate Results
Open the notebook named `Project_Milestone_6_Final_Experiments_and_Analysis.ipynb` and run all cells from top to bottom.
The notebook will:
- Load the dataset
- Remove leakage features
- Encode categorical variables
- Perform the time-based split
- Train:
	- Naive Benchmark
	- kNN
	- Logistic Regression
	- Random Forest
- Generate:
	- Validation results table
	- Test results table
	- PR Curve
	- ROC Curve
	- Confusion Matrices
	- Feature Importance
	- Recommendation System
	- Experiment Log

#### Fixed Random Seeds
The following fixed seeds were used:
- random_state = 42
- Bootstrap sampling: np.random.default_rng(42)

#### Expected Runtime
|Model| Training Time | Prediction Time
|---|---|---|
Baseline: kNN (k=4) | ≈ 0.0185s |≈ 27.50s
Logistic Regression | ≈ 0.4555s |≈ 0.0099s
Random Forest| ≈ 21.0981s | ≈ 0.2616s 

### EXPECTED OUTPUT
The main test results should be:
Model | Accuracy | Macro F1 | Recall (spoiled=1) | Precision (spoiled=1) | F1 (spoiled=1) | PR-AUC
| :--- | :--- | :---: | :---: |  :---: |  :---: |  :---: |				
|Naive Benchmark |0.8044| 0.4458 |0.0000|0.0000	|0.0000	|0.1956|
|kNN Baseline (k=4)|0.7889|	0.4664|	0.0293|	0.2129|	0.0515|	0.2032|
|Logistic Regression|0.5557|0.4992|	0.5617|	0.2346|	0.3309|	0.2454|
|Random Forest|	0.6133|	0.5237|	0.4591|	0.2423|	0.3172|	0.2409|

### REPRODUCIBILITY NOTES
- All models use the same preprocessing pipeline.
- Hyperparameter tuning was performed using the validation set only.
- The test set was used only for final evaluation.
- Results are reproducible using the provided notebook and fixed random seeds.
- Training and prediction times may vary depending on CPU runtime.
