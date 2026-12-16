# Product GNN starter

This is a standalone GCN pipeline for product export-competitiveness prediction.
It uses PyTorch only (no PyTorch Geometric).

## Install
```bash
pip install pandas numpy scikit-learn torch
```

## Prepare three input files

### features.csv
One row per country-product-as-of-year. Required columns:
`year,country,product_code`
Include `product_name` if available. Numeric columns such as `rca3,pci,density`
are automatically detected as features, but for safety use `--feature-cols` to
explicitly specify the columns known at prediction time.

### labels.csv
Required columns:
`year,country,product_code,label`
`label=1` if the product reaches RCA >= 1 five years after `year`, otherwise 0.
The label year must be the as-of year, not the future year.

If your current outcome column is named `reached_RCA>=1_after_5y`, the script
recognizes it.

### proximity.csv
Square matrix: first column is product code, column headers are product codes.
Values are product-product proximity weights.

## Run
```bash
python product_gnn.py --features features.csv --labels labels.csv \
  --proximity proximity.csv --train-years 2005,2010 --test-year 2015 \
  --feature-cols rca3,pci,density --epochs 100
```

Change feature names to exactly match your CSV. If you want additional features,
add them to `--feature-cols`.

## Outputs
- `product_gnn_output/product_gnn_predictions.csv`
- `product_gnn_output/product_gnn_metrics.json`
- `product_gnn_output/product_gnn.pt`

## Important methodological notes
- The 2015 test year is not used for training or feature-scaler fitting.
- The script reports retrospective results only if test-year labels are present.
- Check that your proximity matrix and feature codes use the same HS/product-code
  format (including leading zeros).
- This baseline uses the same static proximity graph for each year. If you have
  year-specific proximity matrices, modify `load_proximity` to load the graph
  corresponding to each as-of year.
- For a rigorous model comparison, use the same train/test split and label
  definitions as your existing XGBoost evaluation.
