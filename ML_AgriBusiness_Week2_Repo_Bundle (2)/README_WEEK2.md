# ML_AgriBusiness_Project — Week 2 Deliverable Bundle

**Author:** Krishna Masurkar  
**Deliverable:** Week 2 Data Exploration & Preprocessing Strategy (`docs/Week2_Data_Exploration_Preprocessing_Strategy.docx`)

## Repository Structure

```text
├── docs/
│   └── Week2_Data_Exploration_Preprocessing_Strategy.docx
├── data/raw/
│   ├── nasa_power_nashik_2016_2025.json
│   └── checksums.sha256
├── src/
│   ├── ingest/nasa_power_client.py
│   └── preprocessing/pipeline.py
├── notebooks/
│   └── 02_pipeline_demo_eda.ipynb
├── figures/
│   ├── w2_fig1_preprocessing_pipeline.png
│   ├── w2_fig2_cleaning_decision_tree.png
│   ├── w2_fig3_spatiotemporal_cv.png
│   └── w2_fig4_empirical_eda_snapshot.png
└── requirements.txt
```

## Quick Reproduction

```bash
pip install -r requirements.txt
cd data/raw && sha256sum -c checksums.sha256 && cd ../..
jupyter notebook notebooks/02_pipeline_demo_eda.ipynb
```
