"""
generate_sample_data.py - Sample Retail Sales Dataset Generator
================================================================
Generates a realistic 2-year retail dataset for demo purposes.
Run once: python generate_sample_data.py
"""

import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

PRODUCTS = {
    "Electronics": ["Laptop Pro", "Wireless Headphones", "Smart Watch", "Bluetooth Speaker", "USB-C Hub"],
    "Clothing":    ["Running Shoes", "Winter Jacket", "Casual T-Shirt", "Denim Jeans", "Sports Hoodie"],
    "Home":        ["Coffee Maker", "Air Purifier", "LED Desk Lamp", "Yoga Mat", "Kitchen Scale"],
    "Books":       ["Data Science Guide", "AI for Business", "Python Cookbook", "Finance Basics", "Leadership 101"],
    "Beauty":      ["Face Moisturizer", "Vitamin C Serum", "Lip Balm Set", "Sunscreen SPF50", "Eye Cream"],
}

REGIONS   = ["North", "South", "East", "West", "Central"]
SEGMENTS  = ["Enterprise", "SMB", "Individual", "Government", "Education"]
CHANNELS  = ["Online", "In-Store", "Mobile App", "Partner"]

rows = []
start = datetime(2023, 1, 1)

for i in range(2500):
    date = start + timedelta(days=random.randint(0, 730))
    category = random.choice(list(PRODUCTS.keys()))
    product  = random.choice(PRODUCTS[category])
    region   = random.choice(REGIONS)
    segment  = random.choice(SEGMENTS)
    channel  = random.choice(CHANNELS)

    base_price = {"Electronics": 800, "Clothing": 80, "Home": 120, "Books": 30, "Beauty": 45}[category]
    units    = random.randint(1, 50)
    price    = round(base_price * np.random.lognormal(0, 0.25), 2)
    revenue  = round(price * units, 2)
    cost     = round(revenue * random.uniform(0.4, 0.75), 2)
    profit   = round(revenue - cost, 2)

    # Seasonal boost Q4
    if date.month in [11, 12]:
        revenue = round(revenue * 1.35, 2)
        profit  = round(profit  * 1.35, 2)

    # Inject a few anomalies
    if i % 200 == 0:
        revenue *= 8
        profit  *= 8

    # Occasional missing values
    rating  = round(random.uniform(1, 5), 1) if random.random() > 0.08 else None
    returns = random.randint(0, max(1, units // 5)) if random.random() > 0.7 else 0

    rows.append({
        "order_id":        f"ORD-{10000 + i}",
        "date":            date.strftime("%Y-%m-%d"),
        "product":         product,
        "category":        category,
        "region":          region,
        "customer_segment": segment,
        "channel":         channel,
        "units_sold":      units,
        "unit_price":      price,
        "revenue":         revenue,
        "cost":            cost,
        "profit":          profit,
        "customer_rating": rating,
        "returns":         returns,
    })

df = pd.DataFrame(rows)

out = Path(__file__).parent / "data"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "sample_retail_sales.csv", index=False)

print(f"[OK] Generated {len(df):,} rows -> data/sample_retail_sales.csv")
print(df.describe())
