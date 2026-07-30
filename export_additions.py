"""
ADD THESE SNIPPETS TO YOUR EXISTING house_price_model.py SCRIPT.
They don't change any modeling logic — they just save two extra files
so the Flask app can rebuild a correct feature row from simple form inputs.

WHERE TO PASTE EACH SNIPPET IS MARKED BELOW.
"""

# -----------------------------------------------------------------
# SNIPPET 1
# Paste this RIGHT AFTER Section 3 (DATA CLEANING) ends,
# i.e. right after the "remaining_missing" cleanup loop,
# and BEFORE Section 4 (FEATURE ENGINEERING) begins.
# -----------------------------------------------------------------
"""
# --- Save raw-column defaults (median/mode) for inference ---
defaults = {}
for col in all_data.columns:
    if all_data[col].dtype == 'object':
        defaults[col] = all_data[col].mode()[0]
    else:
        defaults[col] = float(all_data[col].median())
joblib.dump(defaults, 'defaults.pkl')
print("Saved defaults.pkl (raw column medians/modes for web app inference)")
"""

# -----------------------------------------------------------------
# SNIPPET 2
# Paste this RIGHT AFTER the line:
#   high_skew = skewed_feats[abs(skewed_feats) > 0.75]
# and BEFORE the "for feat in high_skew.index:" loop that applies log1p.
# -----------------------------------------------------------------
"""
# --- Save which columns get log1p'd, so the web app applies the same transform ---
joblib.dump(high_skew.index.tolist(), 'skewed_features.pkl')
print("Saved skewed_features.pkl (columns that get log1p transform)")
"""

# feature_columns.pkl and model.pkl are ALREADY saved by your existing script
# at the very end — no change needed there.
