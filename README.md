# Thiranex – Task 2: Predictive Modeling Using Machine Learning

## Project overview
This is a complete beginner-friendly Python project for the Task 2 dashboard requirement:
- prepare and inspect a dataset
- train and test machine-learning models
- compare Logistic Regression, Decision Tree, and Random Forest
- evaluate classification using accuracy, precision, recall, F1-score, confusion matrices, and ROC-AUC
- save charts, a metrics file, and the best model

**Dataset note:** The included `data/customer_purchase_data.csv` is a clearly labelled sample dataset generated for this runnable demonstration. It is not claimed to be real customer information. If your mentor requires the exact Task 1 cleaned dataset, replace this CSV only after checking that it has the same input columns and a binary `Purchased` target column (0 = No, 1 = Yes).

## Run only in VS Code
1. Extract this ZIP file.
2. Open the extracted `Thiranex_Task_2_Predictive_Modeling` folder in VS Code (`File` → `Open Folder`).
3. Open `Terminal` → `New Terminal`. Make sure the terminal is in the project folder.
4. Check Python is installed:
   ```powershell
   python --version
   ```
5. Create a virtual environment:
   ```powershell
   python -m venv .venv
   ```
6. Activate it in the VS Code PowerShell terminal:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation, use the VS Code terminal dropdown to open **Command Prompt**, then run:
   ```cmd
   .venv\Scripts\activate.bat
   ```
7. Install the required libraries:
   ```powershell
   python -m pip install -r requirements.txt
   ```
8. Run the project:
   ```powershell
   python run_project.py
   ```
9. Open the `outputs` folder to see the generated results.

## Files and folders
- `data/customer_purchase_data.csv` – sample dataset
- `src/train_model.py` – complete data preparation, training, evaluation and visualization code
- `run_project.py` – simple project runner
- `outputs/` – generated automatically when the project runs
- `requirements.txt` – required Python libraries

## Expected output files
After a successful run, `outputs/` will contain:
- `model_comparison.csv`
- `classification_report.txt`
- `confusion_matrix_logistic_regression.png`
- `confusion_matrix_decision_tree.png`
- `confusion_matrix_random_forest.png`
- `roc_curve.png`
- `feature_importance.png`
- `best_model.joblib`

The exact scores may vary slightly with library versions, but the project should run with the included dataset.

## Important submission check
Run the program yourself in VS Code and inspect the output files before submitting. Do not submit screenshots of outputs you have not generated. Follow any additional report, naming, or upload instructions given by your Thiranex mentor.
