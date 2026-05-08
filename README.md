# AI-Driven Intrusion Detection on Network Traffic

This project builds and evaluates a machine learning-based Intrusion Detection System (IDS) for classifying network traffic as either **benign** or **malicious**. The experiment uses flow-based traffic features from the CIC-IDS2017 dataset and compares three models: **Logistic Regression**, **Random Forest**, and **XGBoost**.

The goal of this project is not just to train a classifier, but to understand how well flow-based machine learning can support intrusion detection, especially when considering important IDS concerns such as false positives, missed attacks, threshold selection, and model interpretability.

---

## Project Overview

Traditional network defenses such as firewalls and access control lists are useful for enforcing known rules, but they may not detect suspicious behavior that occurs inside traffic that is already allowed. An IDS adds another layer of monitoring by analyzing network activity and raising alerts when behavior appears malicious.

In this project, network flows are represented using selected numerical features such as traffic volume, packet counts, flow duration, rates, TCP flag counts, destination ports, and average packet size. These features are used to train machine learning models that classify each flow as:

```text
BENIGN = 0
ATTACK = 1
```

The project compares three models:

- Logistic Regression
- Random Forest
- XGBoost

The final analysis includes:

- model comparison
- threshold tuning
- confusion matrix evaluation
- false positive rate analysis
- feature importance interpretation

---

## Dataset

This project uses the **CIC-IDS2017** dataset.

The dataset contains labeled network traffic flows for benign traffic and multiple attack types. For this experiment, the original dataset labels are converted into a binary classification format:

```text
BENIGN traffic      = 0
All attack traffic  = 1
```

The experiment expects the raw CIC-IDS2017 CSV files to be placed inside:

```text
data/raw/
```

Example expected files include:

```text
data/raw/Monday-WorkingHours.pcap_ISCX.csv
data/raw/Tuesday-WorkingHours.pcap_ISCX.csv
data/raw/Wednesday-workingHours.pcap_ISCX.csv
data/raw/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
data/raw/Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
data/raw/Friday-WorkingHours-Morning.pcap_ISCX.csv
data/raw/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

The files do not need to be renamed as long as they remain CSV files and are placed inside the `data/raw/` folder.

---

## Features Used

The experiment uses selected flow-based traffic features that are meaningful for network intrusion detection.

The selected feature groups include:

- flow duration
- destination port
- packet counts
- byte counts
- flow rates
- TCP flag counts
- average packet size

These features summarize network behavior without requiring full packet payload inspection. This makes the approach easier to compute, easier to store, and easier to interpret than analyzing raw packet contents.

---

## Requirements

This project requires Python and common machine learning libraries.

Recommended Python version:

```text
Python 3.10 or newer
```

The main packages used are:

```text
pandas
numpy
scikit-learn
matplotlib
xgboost
joblib
```

---

## Installation and Setup

### Step 1: Clone the Repository

Clone the GitHub repository to your local computer:

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
cd YOUR_REPOSITORY_NAME
```

Replace `YOUR_USERNAME` and `YOUR_REPOSITORY_NAME` with the actual GitHub username and repository name.

---

### Step 2: Create a Virtual Environment

A virtual environment keeps the project dependencies separate from other Python projects on your computer.

For Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

For Git Bash on Windows:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

For macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

After activation, the terminal should show the virtual environment name, usually:

```text
(.venv)
```

---

### Step 3: Install Dependencies

Install all required packages using:

```bash
pip install -r requirements.txt
```

If `requirements.txt` does not already exist, create it with the following content:

```text
pandas
numpy
scikit-learn
matplotlib
xgboost
joblib
```

Then run:

```bash
pip install -r requirements.txt
```

---

### Step 4: Add the Dataset

Create the dataset folder if it does not already exist.

For Git Bash, macOS, or Linux:

```bash
mkdir -p data/raw
```

For Windows PowerShell:

```powershell
mkdir data\raw
```

Place all CIC-IDS2017 CSV files inside:

```text
data/raw/
```

Your folder should look similar to this:

```text
data/
└── raw/
    ├── Monday-WorkingHours.pcap_ISCX.csv
    ├── Tuesday-WorkingHours.pcap_ISCX.csv
    ├── Wednesday-workingHours.pcap_ISCX.csv
    ├── Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
    ├── Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
    ├── Friday-WorkingHours-Morning.pcap_ISCX.csv
    ├── Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
    └── Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

---

## How to Run the Experiment

After installing the required packages and placing the dataset files inside `data/raw/`, run:

```bash
python run_experiment.py
```

This script runs the full experiment from model training to evaluation.

It should:

1. load the CIC-IDS2017 CSV files
2. merge the files into one dataset
3. clean the dataset
4. convert the original labels into binary labels
5. select the required flow-based features
6. split the data into training, validation, and test sets
7. train Logistic Regression, Random Forest, and XGBoost
8. compare validation performance
9. tune the Random Forest decision threshold
10. evaluate Random Forest on the final test set
11. show the top Random Forest feature importances

---

## Author

**Israel Odugboye**  
West Virginia University  
CPE 553: Advanced Networking Concepts  
Instructor: Brian D. Woerner
