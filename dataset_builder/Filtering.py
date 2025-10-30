# ----------------------- RAW DATA ----------------------
import pandas as pd
AllRecords = pd.read_json("PJ data/Final Codebase/Processed Records/AllRecords.json")
filtered_AllRecords = AllRecords[~AllRecords['Record Type'].str.contains('Table')]
filtered_AllRecords = filtered_AllRecords.drop_duplicates().reset_index(drop=True)
)

# ----------------------- EXPAND ----------------------
import ast

def to_values(x):
    # turn the cell into a list of values
    if pd.isna(x):
        return []
    if isinstance(x, str):
        try:
            x = ast.literal_eval(x)  # parse "{'a','b'}" -> {'a','b'}
        except Exception:
            return [x]               # plain string like "Ti-6Al-4V"
    if isinstance(x, (set, list, tuple)):
        # sort for deterministic order (sets are unordered)
        return sorted(list(x))
    return [x]

df2 = filtered_AllRecords.copy()
df2["Compound"] = df2["Compound"].apply(to_values)
df2 = df2.explode("Compound", ignore_index=True)

# If you really want each row to hold a single-element *set* like {'Polyethylene'}:
df2["Compound"] = df2["Compound"].apply(lambda v: {v})

# ----------------------- FILTER ----------------------
import pandas as pd
import numpy as np
import re
import ast
import unicodedata
from collections import Counter

# ---------- Load ----------
counts_df = pd.read_excel("counts_df_e.xlsx")

# ---------- Parse ----------
def parse_compound_cell(cell):
    """Convert things like {'Ti-6Al-4V'} -> 'Ti-6Al-4V' safely."""
    try:
        parsed = ast.literal_eval(cell) if isinstance(cell, str) else cell
        if isinstance(parsed, (set, list, tuple)) and len(parsed) == 1:
            return next(iter(parsed))
        if isinstance(parsed, str):
            return parsed
        if isinstance(parsed, (set, list, tuple)):
            return " ".join(map(str, parsed))
    except Exception:
        pass
    return str(cell).strip()

# ---------- Normalize ----------
DASHES_PATTERN = r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u2043\u00B7\u22C5\u2219\u2027\u30FB]"

def normalize_token(t: str) -> str:
    t = str(t)
    t = unicodedata.normalize("NFKC", t)      # unicode normalize
    t = re.sub(DASHES_PATTERN, "-", t)        # normalize dashes/middots to "-"
    t = re.sub(r"\s+", " ", t).strip()        # collapse spaces
    # strip outer braces/brackets/quotes if they wrap the whole token
    t = re.sub(r"^[\[\{\(\<\"']+(.*?)[\]\}\)\>\"']+$", r"\1", t)
    return t

# ---------- Heuristics ----------
generic_terms = {
    'steel','steels','stainless','stainless steel','tool steel','hsla','alloy','alloys',
    'metal','metals','intermetallic','intermetallics','superalloy','superalloys',
    'composite','composites','polymer','polymers','plastic','plastics','ceramic','ceramics',
    'concrete','cement','glass','graphene','wood','rubber','foam','soil','rock',
    'al','cu','ti','fe','ni','mg','zn','si','c','w','mo','cr',
    'aluminum','aluminium','copper','titanium','iron','nickel','magnesium','zinc','silicon'
}

# lowercase element symbols for quick checks
element_symbols = {
    'h','he','li','be','b','c','n','o','f','ne','na','mg','al','si','p','s','cl','ar',
    'k','ca','sc','ti','v','cr','mn','fe','co','ni','cu','zn','ga','ge','as','se','br','kr',
    'rb','sr','y','zr','nb','mo','tc','ru','rh','pd','ag','cd','in','sn','sb','te','i','xe',
    'cs','ba','la','ce','pr','nd','pm','sm','eu','gd','tb','dy','ho','er','tm','yb','lu',
    'hf','ta','w','re','os','ir','pt','au','hg','tl','pb','bi','po','at','rn','fr','ra','ac',
    'th','pa','u','np','pu','am','cm','bk','cf','es','fm','md','no','lr'
}
# Proper-cased symbols for segmentation like NiTi, FeMnC
element_symbols_title = {s.capitalize() for s in element_symbols}

# Domain blacklist: welding/microstructure/transition-zone acronyms to DROP
zone_acronyms = {
    "PMZ","HAZ","FZ","SZ","NZ","BM","WM","TMAZ","ITZ","CGHAZ","FGHAZ","ICHAZ","LZ","WZ"
}
# Also drop common non-material structure acronyms
structure_acronyms = {"FCC","BCC","HCP","BCT","SC"}

# Keep-list for common polymer/material acronyms you WANT to keep
polymer_keep = {
    # "PVC","PTFE","PMMA","PEEK","PVDF","POM","PPS","PBT","PC","PET","ABS","PLA","PE","PP","PS","PA","PAA"
}

# Pattern like Mg-Nd-Zn-Zr or Ti-6Al-4V
DELIMS = r"[-/]"
ELEMENT_CHUNK = r"(?:[A-Z][a-z]?)(?:\d+(?:\.\d+)?)?"
ALLOY_PATTERN = rf"^{ELEMENT_CHUNK}(?:\s*{DELIMS}\s*{ELEMENT_CHUNK})+$"

def matches_element_run(token: str) -> bool:
    """
    True if token is a run of >=2 valid element symbols concatenated: NiTi, FeMnC, AlCuMg.
    Greedy 2-letter segmentation, fallback to 1-letter.
    """
    if not re.fullmatch(r"(?:[A-Z][a-z]?)+", token):
        return False
    i, n, k = 0, len(token), 0
    while i < n:
        two = token[i:i+2] if i+1 < n else ""
        one = token[i:i+1]
        if two in element_symbols_title:
            i += 2; k += 1
        elif one in element_symbols_title:
            i += 1; k += 1
        else:
            return False
    return k >= 2

ALLOW_ELEMENT_RUNS = False

def is_specific(token: str) -> bool:
    if re.search(r"[\d/\.\(\)_]|[α-ωΑ-Ω]|-", token):
        return True
    if re.match(ALLOY_PATTERN, token):
        return True
    if ALLOW_ELEMENT_RUNS and matches_element_run(token):
        return True
    return False

def is_valid_material_token(token: str) -> bool:
    """Require letters; reject numeric/symbol-only junk like '2', '[~45]', '~0.3', '±5', etc."""
    if not re.search(r"[A-Za-z]", token):
        return False
    numeric_like = re.fullmatch(r"^[~±\+\-]*\d+(?:\.\d+)?(?:[eE][\+\-]?\d+)?%?$", token)
    wrapped_numeric_like = re.fullmatch(
        r"^[\(\[\{<\s]*[~±\+\-]*\d+(?:\.\d+)?(?:[eE][\+\-]?\d+)?%?[\)\]\}> \s]*$", token
    )
    if numeric_like or wrapped_numeric_like:
        return False
    return True

def is_upper_acronym(token: str) -> bool:
    """ALL-CAPS letter-only tokens (2–6 chars), e.g., PMZ, HAZ, FCC, BCC."""
    return bool(re.fullmatch(r"[A-Z]{2,6}", token))

# ---------- Apply ----------
df = counts_df.copy()
df["token_raw"] = df["Compound"].apply(parse_compound_cell)
df["token"] = df["token_raw"].apply(normalize_token)
df["token_norm"] = df["token"].str.lower()
df["token_upper"] = df["token"].str.upper()

# compute props
df["valid_token"] = df["token"].apply(is_valid_material_token)
df["is_specific"] = df["token"].apply(is_specific)

# frequency threshold (95th percentile, capped)
freq_threshold = int(min(np.percentile(df["Count"], 95), 2000))

# classify removal with reasons (helps audit)
def remove_reason(row):
    t = row["token"]
    tl = row["token_norm"]
    tu = row["token_upper"]
    cnt = row["Count"]

    if not row["valid_token"]:
        return "invalid_token_no_letters_or_numeric_like"
    if tl in generic_terms:
        return "generic_term"
    if tl in element_symbols:
        return "element_symbol"
    # DROP known zone/structure acronyms
    if tu in zone_acronyms or tu in structure_acronyms:
        return "non_material_acronym"
    # DROP general ALL-CAPS acronyms unless in polymer keep-list
    if is_upper_acronym(t) and (tu not in polymer_keep):
        return "uppercase_acronym"
    # very short all-alpha (lowercase) like 'al', 'cu' (already caught by generic/element, but keep as safeguard)
    if len(tl) < 3 and re.fullmatch(r"[a-z]+", tl):
        return "very_short_alpha"
    # frequent & non-specific
    if (cnt > freq_threshold) and (not row["is_specific"]):
        return "freq_and_nonspecific"
    return None

df["remove_reason"] = df.apply(remove_reason, axis=1)
df["remove"] = df["remove_reason"].notna()

whitelist_df = (
    df[~df["remove"]][["token","Count"]]
    .rename(columns={"token":"Compound"})
    .sort_values("Count", ascending=False)
    .reset_index(drop=True)
)
removed_df = (
    df[df["remove"]][["token","Count","remove_reason"]]
    .rename(columns={"token":"Compound"})
    .sort_values("Count", ascending=False)
    .reset_index(drop=True)
)

# ---------- Reporting ----------
print(f"Threshold used: {freq_threshold}")
print(f"Kept (Whitelist): {len(whitelist_df)} | Removed: {len(removed_df)}")
print("\nRemoval reasons (top):")
print(df["remove_reason"].value_counts().head(10))


# ---------- Save ----------
whitelist_df.to_csv("compound_whitelist.csv", index=False)
removed_df.to_csv("emoved_compounds.csv", index=False)

print("\nWhitelist preview:")
print(whitelist_df.head(10))

# ----------------------- FILTER DATASET ----------------------
# Load whitelist we generated earlier
whitelist_path = "compound_whitelist.csv"  # from previous step
whitelist_df = pd.read_csv(whitelist_path)

# Normalize compound strings for comparison
def parse_compound_cell(cell):
    """Convert {'Ti-6Al-4V'} -> 'Ti-6Al-4V' safely."""
    try:
        parsed = ast.literal_eval(cell) if isinstance(cell, str) else cell
        if isinstance(parsed, (set, list, tuple)) and len(parsed) == 1:
            return next(iter(parsed))
        if isinstance(parsed, str):
            return parsed
    except Exception:
        pass
    return str(cell).strip("{}'\" ")

records_df["Compound_str"] = records_df["Compound"].apply(parse_compound_cell)
whitelist_set = set(whitelist_df["Compound"].str.strip())

# Filter only valid compounds
filtered_records = records_df[records_df["Compound_str"].isin(whitelist_set)].reset_index(drop=True)


# ---------- Save ----------
filtered_records.to_json('filter_compound_e.json')
print(f"Original records: {len(records_df)}, after filtering: {len(filtered_records)}")
print(filtered_records.head(10))

