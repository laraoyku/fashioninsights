# FashionInsights

FashionInsights is a Python-based customer satisfaction analysis
and decision-support dashboard for fashion e-commerce.

## Dataset

The project uses the Women's E-Commerce Clothing Reviews dataset,
containing 23,486 anonymized customer reviews.

Source: https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews

Download the original CSV file and save it as `data/reviews.csv`.

## Features

- Data cleaning and validation
- Descriptive statistical analysis
- Customer satisfaction and recommendation rates
- Department and age group comparisons
- Chi-square tests and Cramér's V
- Rule-based complaint identification
- Product prioritization
- Interactive dashboard and CSV exports

## Technologies

- Python
- Pandas
- SciPy
- Matplotlib
- Pytest

## Installation

Python 3.10–3.13 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Running the Analysis

```bash
python run_analysis.py --data data/reviews.csv --out results/real
```

## Running the Dashboard

```bash
python dashboard.py --data data/reviews.csv
```

Open http://127.0.0.1:8000 in your browser.

## Running Tests

```bash
python -m pytest -q
```

## Demo Mode

```bash
python dashboard.py --demo
```

Demo mode uses synthetic records for software testing only.
These records are not included in the empirical research findings.

## Project Structure

- `fashioninsights/` - Data processing and statistical analysis
- `data/` - Dataset documentation
- `docs/` - Project screenshots and figures
- `results/` - Statistical results and visualizations
- `tests/` - Automated software tests
- `dashboard.py` - Interactive dashboard
- `run_analysis.py` - Main analysis script
- `demo_data.py` - Synthetic test data generator
- `requirements.txt` - Python dependencies

## Key Findings

| Metric | Result |
|---|---:|
| Total reviews | 23,486 |
| Average rating | 4.20/5 |
| Recommendation rate | 82.24% |
| Low-rating rate | 10.25% |
| Distinct products | 1,206 |

## Limitations

The dataset does not contain transaction prices, purchase dates,
customer identifiers or confirmed return records.

Keyword matches indicate potential customer concerns rather than
confirmed complaints. Statistical associations do not establish
causal relationships.

The analysis uses descriptive statistics, hypothesis testing and
deterministic rules without machine learning.