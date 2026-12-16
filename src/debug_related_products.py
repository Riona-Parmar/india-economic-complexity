
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Preserve product codes as strings
predictions = pd.read_csv(
    ROOT / "outputs" / "india_shap_explanations.csv",
    dtype={"product": str}
)

trade = pd.read_parquet(
    ROOT / "data" / "processed" / "trade_rca_v1.parquet"
)

for year in [2010, 2015]:

    phi = pd.read_parquet(
        ROOT / "p2" / "data-p2" /
        "proximity" / f"proximity_A{year}.parquet"
    )

    top_candidate = predictions[
        predictions["asof_year"] == year
    ].sort_values(
        "probability", ascending=False
    ).iloc[0]["product"]

    # Latest observation first, then select m = 1
    latest = (
        trade[
            (trade["country"] == "IND") &
            (trade["year"] <= year)
        ]
        .sort_values("year")
        .groupby("product")
        .tail(1)
    )

    competitive = set(
        latest.loc[latest["m"] == 1, "product"]
    )

    related = phi[
        (phi["product_i"] == top_candidate) &
        (phi["product_j"] != top_candidate)
    ]

    print(f"\nYEAR: {year}")
    print("Candidate:", repr(top_candidate))
    print("Candidate type:", type(top_candidate))
    print("Proximity product type:", phi["product_i"].dtype)
    print("Total proximity matches:", len(related))
    print("India competitive products:", len(competitive))
    print(
        "Related products also competitive in India:",
        related["product_j"].isin(competitive).sum()
    )
