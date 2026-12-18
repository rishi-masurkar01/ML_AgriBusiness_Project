# ML_AgriBusiness_Project

End-to-end Machine Learning Engineering capstone project for **Sahyadri Agro-Link Enterprises** *(illustrative Indian agribusiness operating across Western Maharashtra and Northern Karnataka: 2,500 partner farmers, 5 FPOs, 4,000 hectares, 8 crops)*.

**Author:** Krishna Masurkar — Machine Learning Engineering Intern (AgriTech Project)  
**Date:** December 2026

## Repository Structure

```text
ML_AgriBusiness_Project/
├── docs/
│   ├── Agribusiness_ML_Strategic_Plan.docx                       # Week 1: Strategic Plan
│   ├── Week2_Data_Exploration_Preprocessing_Strategy.docx        # Week 2: Data & EDA Strategy
│   ├── Week3_Model_Development_and_Evaluation_Plan_Final.docx    # Week 3: Model & Evaluation Plan
│   └── Week4_Comprehensive_Project_Report_and_Recommendations.docx # Week 4: Final Capstone Report
├── src/
│   ├── ingest/nasa_power_client.py                               # NASA POWER daily extraction client
│   └── preprocessing/pipeline.py                                 # Cleaning, FAO-56 VPD, splitters & run_split_assertions()
├── tests/
│   └── test_pipeline.py                                          # Automated leakage & boundary-assertion tests
├── data/raw/
│   ├── nasa_power_nashik_2016_2025.json                          # 10-year Nashik extraction (n = 3,653)
│   └── checksums.sha256                                          # SHA-256 verification file
├── notebooks/
│   └── 02_pipeline_demo_eda.ipynb                                # Reproducible Week 2 empirical EDA demo
├── figures/                                                      # Verified architecture, EDA, workflow & SWOT figures
└── requirements.txt
```

## Quick Verification & Reproduction

```bash
# 1. Verify raw NASA POWER payload integrity (SHA-256)
sha256sum -c data/raw/checksums.sha256

# 2. Install dependencies and run automated leakage & boundary-assertion tests
pip install -r requirements.txt pytest
python -m pytest -v tests/test_pipeline.py   # or: pytest -v tests/test_pipeline.py
```
