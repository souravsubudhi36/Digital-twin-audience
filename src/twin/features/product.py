"""H2: product descriptors that can stand in for product identity (needed for new products).

* Text embeddings of the product description (local sentence-transformers model),
  reduced with PCA. The PCA is fit on the 40 product *descriptions* only, never on outcomes.
* Optional LLM attribute JSON per product (necessity, indulgence, health, eco, purchase
  frequency, brand premium, whether it only matters to some households, typical price).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

ATTRIBUTES = {
    "necessity": "1 = pure luxury or optional, 10 = everyday essential most households need",
    "indulgence": "1 = purely functional, 10 = a treat bought for pleasure",
    "health": "1 = unhealthy, 10 = strongly associated with health or wellness",
    "eco": "1 = no environmental angle, 10 = strongly marketed as eco-friendly",
    "purchase_frequency": "1 = bought rarely (a few times a year), 10 = bought every week",
    "brand_premium": "1 = generic/value brand, 10 = premium or name brand that costs more than store brands",
    "household_specific": "1 = relevant to almost every household, 10 = only relevant to households with a specific "
                          "need (e.g. a pet, a baby, a medical condition, drinking alcohol)",
}

ATTR_SYSTEM = "You are a consumer-goods analyst. Rate products on fixed scales and answer only with the requested JSON."
ATTR_SCHEMA = {
    "type": "object",
    "properties": {**{k: {"type": "integer"} for k in ATTRIBUTES},
                   "typical_us_price_usd": {"type": "number"}},
    "required": [*ATTRIBUTES, "typical_us_price_usd"], "additionalProperties": False,
}


def attribute_request(model: str, row, effort: str = "low") -> dict:
    scales = "\n".join(f"- {k}: {v}" for k, v in ATTRIBUTES.items())
    text = (f"Product category: {row.category}\nProduct: {row.product_name}\n\n"
            f"Rate this product on each scale (integer 1-10):\n{scales}\n"
            "- typical_us_price_usd: the typical regular shelf price of this exact item in a US grocery store, in dollars.")
    return {"model": model, "max_tokens": 2000, "system": ATTR_SYSTEM,
            "messages": [{"role": "user", "content": text}],
            "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": ATTR_SCHEMA}}}


def product_embeddings(products: pd.DataFrame, n_components: int = 8, seed: int = 0) -> pd.DataFrame:
    from sentence_transformers import SentenceTransformer
    from sklearn.decomposition import PCA

    m = SentenceTransformer(EMBED_MODEL)
    E = m.encode(products.description.tolist(), normalize_embeddings=True)
    Zp = PCA(n_components=n_components, random_state=seed).fit_transform(E)
    Zp = (Zp - Zp.mean(0)) / Zp.std(0)
    return pd.DataFrame(Zp, index=products.product_id.to_numpy(),
                        columns=[f"emb_{i}" for i in range(n_components)])


def attribute_frame(records: dict[str, dict]) -> pd.DataFrame:
    """{product_id: parsed JSON} -> numeric frame; price enters as log ratio to the study's
    reference price is NOT done here (kept as the LLM's own price belief)."""
    df = pd.DataFrame.from_dict(records, orient="index")
    df["log_typical_price"] = np.log(df.pop("typical_us_price_usd").clip(lower=0.05))
    return df.astype(float)
