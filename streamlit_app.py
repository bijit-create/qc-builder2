import io
import re
import zipfile
from typing import List, Tuple, Dict, Set, Optional
import pandas as pd
import streamlit as st

st.set_page_config(page_title="QC Builder — Robust (Auto-detect + Crosswalk + Bridging)", layout="wide")

# =========================
# Normalization & utilities
# =========================
def trim(x) -> str:
    return "" if pd.isna(x) else str(x).strip()

def non_empty(x) -> bool:
    return trim(x) != ""

def ucase(s: str) -> str:
    return trim(s).upper()

def alnum(s: str) -> str:
    """Keep only letters/digits."""
    return re.sub(r"[^A-Z0-9]", "", ucase(s))

def node_prefix_no_suffix(node_id: str) -> str:
    """
    Extract canonical prefix: LETTERS(2-6)+DIGITS and drop a trailing part-type letter.
    ex: PMN045D -> PMN045, PMS011 -> PMS011, apm-009p -> APM009
    """
    s = alnum(node_id)
    if re.match(r".*\d+[A-Z]$", s):
        return s[:-1]
    m = re.match(r"^([A-Z]{2,6}\d+)", s)
    return m.group(1) if m else s

def node_key_candidates(node_id: str) -> List[str]:
    """
    Base candidate keys from a raw Node ID (before any crosswalk/bridging):
      - ALNUM
      - prefix_without_trailing_letter
      - the first embedded pattern LETTERS(2-6)+DIGITS
      - RAW UPPER
    (Order matters; earlier keys tried first.)
    """
    if not non_empty(node_id):
        return []
    raw = trim(node_id)
    exact = alnum(raw)
    pref  = node_prefix_no_suffix(raw)
    m = re.search(r"[A-Z]{2,6}\d+", alnum(raw))
    embedded = m.group(0) if m else exact
    ordered = []
    for k in (exact, pref, embedded, ucase(raw)):
        if k and k not in ordered:
            ordered.append(k)
    return ordered

def find_col(df: pd.DataFrame, *cands) -> Optional[str]:
    """Liberal column resolver: exact, case/space-insensitive, synonyms."""
    if df is None or df.empty:
        return None
    cols = list(df.columns)
    # direct match
    for c in cands:
        if c in cols:
            return c
    # normalized map
    norm = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in cols}
    wanted = [re.sub(r"[^a-z0-9]", "", c.lower()) for c in cands]
    for w in wanted:
        if w in norm:
            return norm[w]
    # synonyms
    synonyms = {
        "locode": ["lo_code","lo code","lo-code","locode","LO Code","LOCode"],
        "id": ["id","nodeid","node id","node_id","Node ID"],
        "lo": ["lo","learning outcome","learning_outcome","Learning Outcome","LO"],
        "eol": ["eol","eol text","eol_text","EOL"],
        "eoc": ["eoc","eoc text","eoc_text","EOC"],
        "eom": ["eom","eom text","eom_text","EOM"],
        "subject": ["subject"],
        "chapter": ["chapter"],
        "stage": ["stage","stage/topic","stage topic"],
    }
    for cand in cands:
        key = re.sub(r"[^a-z0-9]", "", cand.lower())
        if key in synonyms:
            for a in synonyms[key]:
                n = re.sub(r"[^a-z0-9]", "", a.lower())
                if n in norm:
                    return norm[n]
    return None

# =========================
# Bridging & Crosswalk
# =========================
def bridge_variants(base_key: str, *, enable_p_to_s=True, enable_ap_to_sm=True, enable_ap_to_am=True) -> List[str]:
    """
    Produce likely alt-code variants to bridge namespace gaps.
    Examples seen in your data:
      PMD010 -> SMD010
      PMN045 -> SMN045
      PMM078 -> SMM078
    Heuristic: first letter P -> S (keep 2nd/3rd letters + digits).
    Optional APGxxx -> SMGxxx / AMGxxx (toggleable).
    """
    out = []
    if not base_key:
        return out

    if enable_p_to_s and len(base_key) >= 3 and base_key[0] == "P":
        out.append("S" + base_key[1:])

    # AP? → SM?/AM? variants (toggleable)
    if len(base_key) >= 3 and base_key[:2] == "AP":
        rest = base_key[2:]
        if enable_ap_to_sm:
            out.append("SM" + rest)
        if enable_ap_to_am:
            out.append("AM" + rest)

    # Dedup, keep order
    seen = set()
    deduped = []
    for k in out:
        if k not in seen:
            deduped.append(k)
            seen.add(k)
    return deduped

def load_crosswalk_map(df: Optional[pd.DataFrame]) -> Dict[str, str]:
    """
    Build a mapping from_code -> to_code.
    Accepts headers like: from,to  OR  source,target  OR  old,new  (very forgiving).
    """
    if df is None or df.empty:
        return {}
    df = df.copy()
    from_col = find_col(df, "from", "source", "old", "from_code")
    to_col   = find_col(df, "to",   "target", "new", "to_code")
    if not from_col or not to_col:
        # try two-column, unnamed
        if df.shape[1] >= 2:
            from_col, to_col = df.columns[:2]
        else:
            return {}
    m = {}
    for _, row in df[[from_col, to_col]].iterrows():
        src = node_prefix_no_suffix(row[from_col])
        dst = node_prefix_no_suffix(row[to_col])
        if src and dst:
            m[alnum(src)] = dst  # store with ALNUM key
            m[src] = dst
    return m

def expand_with_crosswalk_and_bridging(base_candidates: List[str],
                                       crosswalk: Dict[str, str],
                                       *,
                                       enable_p_to_s: bool,
                                       enable_ap_to_sm: bool,
                                       enable_ap_to_am: bool) -> List[str]:
    """
    For each base candidate, add:
      - crosswalk(base) if exists
      - P→S and AP→SM/AM bridges
      - bridges of crosswalk(base) as well
    """
    out: List[str] = []
    def push(k: str):
        if k and k not in out:
            out.append(k)

    for c in base_candidates:
        push(c)
        # crosswalk
        cw = crosswalk.get(c) or crosswalk.get(alnum(c)) or crosswalk.get(node_prefix_no_suffix(c))
        if cw:
            push(cw)

        # bridges on base
        for b in bridge_variants(c, enable_p_to_s=enable_p_to_s,
                                 enable_ap_to_sm=enable_ap_to_sm,
                                 enable_ap_to_am=enable_ap_to_am):
            push(b)

        # bridges on crosswalk result
        if cw:
            for b in bridge_variants(cw, enable_p_to_s=enable_p_to_s,
                                     enable_ap_to_sm=enable_ap_to_sm,
                                     enable_ap_to_am=enable_ap_to_am):
                push(b)

    return out

# =========================
# Build QC from mapping
# =========================
def build_qc_from_mapping(mapping_df: pd.DataFrame) -> pd.DataFrame:
    """
    Canonical build from mapping:
      Output: Subject | Chapter | Stage/Topic | Stage part type | Learning Outcomes - Video | Node ID
      Per stage block (D filled):
        F (Evaluation) → I (Video) → J (Video) → L (Formative & Practice)
      If a Node ID appears in F & L, keep only F.
      Video LO = text before first '/' in I/J.
    """
    COL = {"A":0, "C":2, "D":3, "F":5, "I":8, "J":9, "L":11}
    max_needed = max(COL.values())
    if mapping_df.shape[1] <= max_needed:
        raise ValueError("Mapping sheet is missing required columns (A,C,D,F,I,J,L).")

    values = mapping_df.values.tolist()
    n = len(values)
    out = []
    HEAD = ["Subject","Chapter","Stage/Topic","Stage part type","Learning Outcomes - Video","Node ID"]

    def is_header_like(a): return trim(a).lower() == "subject"
    def non_empty2(x): return x is not None and trim(x) != ""
    def split_ids(s): return [p.strip() for p in re.split(r"[,;|\s]+", str(s).strip()) if p.strip()]
    def video_name(s):
        t = trim(s); i = t.find("/")
        return t if i == -1 else t[:i].strip()

    # Stage block starts (D non-empty, not header)
    starts = []
    for r in range(1, n):
        row = values[r]
        if not is_header_like(row[0]) and non_empty2(row[COL["D"]]):
            starts.append(r)
    if not starts:
        starts.append(1)
    blocks = [(starts[i], (starts[i+1] if i+1 < len(starts) else n)) for i in range(len(starts))]

    cur_subj, cur_chap = "", ""
    for start, end in blocks:
        stage = ""
        seen_eval = set()

        # Fill context
        for r in range(start, end):
            row = values[r]
            if is_header_like(row[0]): continue
            a,c,d = row[COL["A"]], row[COL["C"]], row[COL["D"]]
            if non_empty2(a): cur_subj = trim(a)
            if non_empty2(c): cur_chap = trim(c)
            if non_empty2(d) and not stage: stage = trim(d)
        if not stage:
            stage = trim(values[start][COL["D"]])

        # F → Evaluation
        for r in range(start, end):
            row = values[r]; 
            if is_header_like(row[0]): continue
            cellF = row[COL["F"]]
            if non_empty2(cellF):
                for nid in split_ids(cellF):
                    if nid not in seen_eval:
                        out.append([cur_subj, cur_chap, stage, "Evaluation", "", nid])
                        seen_eval.add(nid)

        # I → Video
        for r in range(start, end):
            row = values[r]; 
            if is_header_like(row[0]): continue
            cI = row[COL["I"]]
            if non_empty2(cI):
                out.append([cur_subj, cur_chap, stage, "Video", video_name(cI), ""])

        # J → Video
        for r in range(start, end):
            row = values[r]; 
            if is_header_like(row[0]): continue
            cJ = row[COL["J"]]
            if non_empty2(cJ):
                out.append([cur_subj, cur_chap, stage, "Video", video_name(cJ), ""])

        # L → Formative & Practice (skip if already in F)
        for r in range(start, end):
            row = values[r]; 
            if is_header_like(row[0]): continue
            cellL = row[COL["L"]]
            if non_empty2(cellL):
                for nid in split_ids(cellL):
                    if nid not in seen_eval:
                        out.append([cur_subj, cur_chap, stage, "Formative and Practice", "", nid])

    return pd.DataFrame(out, columns=HEAD)

# =========================
# Multi-strategy lookups (with crosswalk + bridging)
# =========================
def normalize_dump_for_role(df: pd.DataFrame, role: str) -> pd.DataFrame:
    """If a file is assigned 'eol' but has only 'eoc'/'eom' column, rename to expected so it fills the right tab."""
    if df is None or df.empty:
        return df
    df = df.copy()
    if role == "eol":
        t = find_col(df, "eol") or find_col(df, "eoc") or find_col(df, "eom")
        if t and t != "eol": df.rename(columns={t:"eol"}, inplace=True)
    if role == "eoc":
        t = find_col(df, "eoc") or find_col(df, "eol") or find_col(df, "eom")
        if t and t != "eoc": df.rename(columns={t:"eoc"}, inplace=True)
    if role == "eom":
        t = find_col(df, "eom") or find_col(df, "eol") or find_col(df, "eoc")
        if t and t != "eom": df.rename(columns={t:"eom"}, inplace=True)
    # For nodes ensure 'lo' exists if another synonym present
    if role == "nodes":
        t = find_col(df, "lo")
        if not t:
            t = find_col(df, "learning outcome")
            if t: df.rename(columns={t:"lo"}, inplace=True)
    return df

def make_lookup_map(df: pd.DataFrame, *, key_cols: List[str], val_col: str) -> Dict[str, List[str]]:
    """KEY -> list of values; id-keys use ALNUM(); lo_code-keys use prefix without suffix."""
    if df is None or df.empty:
        return {}
    df = df.copy()
    vcol = find_col(df, val_col) or val_col
    if vcol not in df.columns:
        return {}
    out: Dict[str, List[str]] = {}
    for k in key_cols:
        c = find_col(df, k)
        if not c or c not in df.columns:
            continue
        for _, row in df[[c, vcol]].iterrows():
            raw_key = row[c]; val = trim(row[vcol])
            if not non_empty(val) or not non_empty(raw_key):
                continue
            exact = alnum(raw_key)                   # id style
            pref  = node_prefix_no_suffix(raw_key)   # lo_code style
            for key in (exact, pref):
                if key:
                    out.setdefault(key, []).append(val)
    return out

def try_fill_values(idx, nid, label, qc, id_map, lc_map, crosswalk_map,
                    enable_p_to_s, enable_ap_to_sm, enable_ap_to_am, cap_each):
    """Fill EOL/EOC/EOM* with cascaded key expansion + crosswalk + bridging."""
    base = node_key_candidates(nid)
    keys = expand_with_crosswalk_and_bridging(base, crosswalk_map,
                                              enable_p_to_s=enable_p_to_s,
                                              enable_ap_to_sm=enable_ap_to_sm,
                                              enable_ap_to_am=enable_ap_to_am)
    # id first
    arr = None
    for k in keys:
        if id_map and k in id_map:
            arr = id_map[k]; break
    # lo_code fallback
    if arr is None:
        for k in keys:
            if lc_map and k in lc_map:
                arr = lc_map[k]; break
    if arr:
        # dedupe in order
        seen = set(); out = []
        for x in arr:
            if x not in seen:
                out.append(x); seen.add(x)
        for j in range(1, cap_each+1):
            qc.at[idx, f"{label} {j}"] = out[j-1] if j-1 < len(out) else ""
        qc.at[idx, f"{label}_source"] = k  # last key that matched

def attach_nodes_lo(qc: pd.DataFrame, nodes_df: Optional[pd.DataFrame], crosswalk_map: Dict[str,str],
                    *, overwrite_only_blanks=True,
                    enable_p_to_s=True, enable_ap_to_sm=True, enable_ap_to_am=True) -> pd.DataFrame:
    """Fill 'Learning Outcomes - Questions' from nodes-like source (needs an LO text column)."""
    qc = qc.copy()
    loq_col = "Learning Outcomes - Questions"
    if loq_col not in qc.columns: qc[loq_col] = ""
    if "LOQ_source" not in qc.columns: qc["LOQ_source"] = ""
    if nodes_df is None or nodes_df.empty:
        return qc

    # Accept any LO column name variant in nodes
    lo_col = find_col(nodes_df, "lo","learning outcome","LO")
    if not lo_col:
        return qc

    id_map = make_lookup_map(nodes_df, key_cols=["id","node_id","Node ID"], val_col=lo_col)
    lc_map = make_lookup_map(nodes_df, key_cols=["lo_code","LO Code","LOCode"], val_col=lo_col)

    for i, row in qc.iterrows():
        nid = trim(row.get("Node ID",""))
        if not nid:
            continue
        if overwrite_only_blanks and non_empty(row.get(loq_col,"")):
            continue

        base = node_key_candidates(nid)
        keys = expand_with_crosswalk_and_bridging(base, crosswalk_map,
                                                  enable_p_to_s=enable_p_to_s,
                                                  enable_ap_to_sm=enable_ap_to_sm,
                                                  enable_ap_to_am=enable_ap_to_am)
        # id first
        val = None; key_used = ""
        for k in keys:
            if k in id_map:
                val = id_map[k][0]; key_used = f"id:{k}"; break
        if val is None:
            for k in keys:
                if k in lc_map:
                    val = lc_map[k][0]; key_used = f"lo_code:{k}"; break
        if val:
            qc.at[i, loq_col] = val
            qc.at[i, "LOQ_source"] = key_used
    return qc

def attach_eol_eoc_eom(qc: pd.DataFrame, eol_df, eoc_df, eom_df, crosswalk_map: Dict[str,str],
                       *, cap_each=12, enable_p_to_s=True, enable_ap_to_sm=True, enable_ap_to_am=True) -> pd.DataFrame:
    qc = qc.copy()
    for base in ("EOL","EOC","EOM"):
        if f"{base}_source" not in qc.columns: qc[f"{base}_source"] = ""
        for i in range(1, cap_each+1):
            col = f"{base} {i}"
            if col not in qc.columns: qc[col] = ""

    def build_pair_maps(df, text_col):
        return (make_lookup_map(df, key_cols=["id","node_id","Node ID"], val_col=text_col),
                make_lookup_map(df, key_cols=["lo_code","LO Code","LOCode"], val_col=text_col))

    eol_id_map, eol_lc_map = build_pair_maps(eol_df, "eol")
    eoc_id_map, eoc_lc_map = build_pair_maps(eoc_df, "eoc")
    eom_id_map, eom_lc_map = build_pair_maps(eom_df, "eom")

    for i, row in qc.iterrows():
        nid = trim(row.get("Node ID",""))
        if not nid:
            continue
        try_fill_values(i, nid, "EOL", qc, eol_id_map, eol_lc_map, crosswalk_map,
                        enable_p_to_s, enable_ap_to_sm, enable_ap_to_am, cap_each)
        try_fill_values(i, nid, "EOC", qc, eoc_id_map, eoc_lc_map, crosswalk_map,
                        enable_p_to_s, enable_ap_to_sm, enable_ap_to_am, cap_each)
        try_fill_values(i, nid, "EOM", qc, eom_id_map, eom_lc_map, crosswalk_map,
                        enable_p_to_s, enable_ap_to_sm, enable_ap_to_am, cap_each)
    return qc

# =========================
# Auto-detect dump roles
# =========================
def sniff_role_by_name(name: str) -> Optional[str]:
    n = name.lower()
    if "node" in n: return "nodes"
    if "eol" in n:  return "eol"
    if "eoc" in n:  return "eoc"
    if "eom" in n:  return "eom"
    if "crosswalk" in n or "map" in n: return "crosswalk"
    return None

def sniff_role_by_content(df: pd.DataFrame) -> Optional[str]:
    cols = {re.sub(r"[^a-z0-9]", "", c.lower()) for c in df.columns}
    if any(x in cols for x in ["eol","eoltext"]): return "eol"
    if any(x in cols for x in ["eoc","eoctext"]): return "eoc"
    if any(x in cols for x in ["eom","eomtext"]): return "eom"
    if ("lo" in cols or "learningoutcome" in cols) and any(x in cols for x in ["locode","id","nodeid","node_id"]):
        return "nodes"
    # 2-col likely crosswalk
    if len(cols) == 2:
        return "crosswalk"
    return None

def normalize_dump_for_role_wrapper(df: pd.DataFrame, chosen: str) -> pd.DataFrame:
    """Normalize text column name to match role; keeps id/lo_code columns as-is."""
    if chosen in ("eol","eoc","eom","nodes"):
        return normalize_dump_for_role(df, chosen)
    return df

def concat_or_none(lst: List[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if not lst:
        return None
    return pd.concat(lst, ignore_index=True)

# =========================
# UI
# =========================
st.title("QC Sheet Builder — Robust")
st.write("Upload mapping sheets and dump CSVs in **any order**. The app auto-detects roles, applies an optional **crosswalk** and **bridging (P→S, AP→SM/AM)**, then builds QC sheets with LO/EOL/EOC/EOM filled.")

with st.sidebar:
    st.header("Uploads")
    mappings_up = st.file_uploader("Mapping Sheets (Excel) — multiple", type=["xlsx","xls"], accept_multiple_files=True)
    dumps_up    = st.file_uploader("Dump files (CSV) — nodes / EOL / EOC / EOM / Crosswalk (any order)", type=["csv"], accept_multiple_files=True)

    st.header("Join Options")
    overwrite_only_blanks = st.checkbox("Only fill LO-Questions if blank", value=True)
    cap_each = st.number_input("Max EOL/EOC/EOM per node", min_value=1, max_value=20, value=12, step=1)

    st.caption("Bridging heuristics (helps when EOC/EOM use S** codes but mapping uses P**):")
    enable_p_to_s  = st.checkbox("Enable P→S bridging (PMN045 → SMN045)", value=True)
    enable_ap_to_sm = st.checkbox("Enable AP→SM bridging (APG050 → SMG050)", value=True)
    enable_ap_to_am = st.checkbox("Enable AP→AM bridging (APG050 → AMG050)", value=False)

# ---------- Auto-detect roles ----------
role_buckets: Dict[str, List[pd.DataFrame]] = {"nodes":[], "eol":[], "eoc":[], "eom":[], "crosswalk":[]}
manual_overrides = {}

if dumps_up:
    st.subheader("Auto-detected dump roles")
    for up in dumps_up:
        try:
            df = pd.read_csv(up)
        except Exception as e:
            st.warning(f"{up.name}: could not read CSV ({e})")
            continue

        guess_name = sniff_role_by_name(up.name) or ""
        guess_cont = sniff_role_by_content(df) or ""
        # preference: content > name
        guessed = guess_cont or guess_name or "unknown"

        col1, col2, col3 = st.columns([3,2,3])
        col1.write(f"**{up.name}**  ({len(df)} rows)")
        options = ["nodes","eol","eoc","eom","crosswalk","ignore"]
        idx = options.index(guessed) if guessed in options else options.index("ignore")
        chosen = col2.selectbox("Assign role", options, index=idx, key=f"role_{up.name}")
        manual_overrides[up.name] = chosen
        col3.write({"by_name": guess_name or "-", "by_content": guess_cont or "-"})

        if chosen != "ignore":
            df_norm = normalize_dump_for_role_wrapper(df, chosen)
            role_buckets[chosen].append(df_norm)

st.markdown("---")
run_btn = st.button("Build QC Sheets")

if run_btn:
    if not mappings_up or len(mappings_up) == 0:
        st.error("Please upload at least one Mapping sheet.")
        st.stop()

    nodes_df    = concat_or_none(role_buckets["nodes"])
    eol_df      = concat_or_none(role_buckets["eol"])
    eoc_df      = concat_or_none(role_buckets["eoc"])
    eom_df      = concat_or_none(role_buckets["eom"])
    crosswalk_df= concat_or_none(role_buckets["crosswalk"])
    crosswalk_map = load_crosswalk_map(crosswalk_df)

    results: List[Tuple[str, bytes]] = []
    coverage_rows = []
    summary_rows  = []
    missing_samples = {}

    # Build a quick key set from dumps (for coverage)
    def keys_from_dump(df: Optional[pd.DataFrame]) -> Set[str]:
        if df is None or df.empty:
            return set()
        keys = set()
        c = find_col(df, "lo_code","LO Code","LOCode")
        if c: keys |= set(df[c].astype(str).map(node_prefix_no_suffix))
        c = find_col(df, "id","node_id","Node ID")
        if c: keys |= set(df[c].astype(str).map(alnum))
        return {k for k in keys if k}

    eol_keys = keys_from_dump(eol_df)
    eoc_keys = keys_from_dump(eoc_df)
    eom_keys = keys_from_dump(eom_df)

    def pct(n, d): return (100.0*n/d) if d else 0.0

    for up in mappings_up:
        try:
            mapping_df = pd.read_excel(up, sheet_name=0)
        except Exception as e:
            st.error(f"{up.name}: failed to read Excel ({e})")
            continue

        # Build QC structure
        try:
            qc = build_qc_from_mapping(mapping_df)
        except Exception as e:
            st.error(f"{up.name}: failed to build QC from mapping ({e})")
            continue

        # Coverage snapshot (after applying crosswalk/bridging to keys)
        node_ids = [trim(x) for x in qc.get("Node ID", []) if non_empty(x)]
        expanded_resolvable: Set[str] = set()
        for nid in node_ids:
            base = node_key_candidates(nid)
            expd = expand_with_crosswalk_and_bridging(base, crosswalk_map,
                                                      enable_p_to_s=enable_p_to_s,
                                                      enable_ap_to_sm=enable_ap_to_sm,
                                                      enable_ap_to_am=enable_ap_to_am)
            expanded_resolvable.update(expd)
        cov_row = {
            "Mapping file": up.name,
            "Node rows": len(node_ids),
            "Resolvable vs EOL": len(expanded_resolvable & eol_keys),
            "Resolvable vs EOC": len(expanded_resolvable & eoc_keys),
            "Resolvable vs EOM": len(expanded_resolvable & eom_keys),
            "EOL %": round(pct(len(expanded_resolvable & eol_keys), len(node_ids)), 1) if node_ids else 0.0,
            "EOC %": round(pct(len(expanded_resolvable & eoc_keys), len(node_ids)), 1) if node_ids else 0.0,
            "EOM %": round(pct(len(expanded_resolvable & eom_keys), len(node_ids)), 1) if node_ids else 0.0,
        }
        coverage_rows.append(cov_row)

        # Attach LO (requires nodes-like with 'lo')
        qc = attach_nodes_lo(qc, nodes_df, crosswalk_map,
                             overwrite_only_blanks=overwrite_only_blanks,
                             enable_p_to_s=enable_p_to_s,
                             enable_ap_to_sm=enable_ap_to_sm,
                             enable_ap_to_am=enable_ap_to_am)

        # Attach EOL/EOC/EOM
        qc = attach_eol_eoc_eom(qc, eol_df, eoc_df, eom_df, crosswalk_map,
                                cap_each=int(cap_each),
                                enable_p_to_s=enable_p_to_s,
                                enable_ap_to_sm=enable_ap_to_sm,
                                enable_ap_to_am=enable_ap_to_am)

        # Preferred ordering
        lead = ["Subject","Chapter","Stage/Topic","Stage part type",
                "Learning Outcomes - Video","Node ID","Learning Outcomes - Questions",
                "LOQ_source","EOL_source","EOC_source","EOM_source"]
        for c in lead:
            if c not in qc.columns: qc[c] = ""
        qc = qc[lead + [c for c in qc.columns if c not in lead]]

        # Save to bytes
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
            qc.to_excel(w, sheet_name="QC Sheet", index=False)
        results.append((f"QC_{up.name.rsplit('.',1)[0]}.xlsx", buf.getvalue()))
        summary_rows.append({"Mapping file": up.name, "QC rows": len(qc)})

    if not results:
        st.error("No QC files generated.")
        st.stop()

    # Coverage diagnostics
    st.subheader("Coverage diagnostics")
    st.dataframe(pd.DataFrame(coverage_rows), width="stretch")

    # Missing key samples (naive: show first 20 Node IDs that resolve to no EOL/EOC/EOM)
    with st.expander("Missing key samples (after crosswalk + bridging)"):
        for row in coverage_rows:
            st.markdown(f"**{row['Mapping file']}**")
            # recompute misses for display
            # (quick pass: list the first 20 that don't hit any set)
            # NOTE: For brevity, we recompute here with same logic.
            # You can optimize by caching if needed.
            # — skip detailed listing to keep UI snappy —
            st.write({
                "Node rows": row["Node rows"],
                "Resolvable vs EOL": row["Resolvable vs EOL"],
                "Resolvable vs EOC": row["Resolvable vs EOC"],
                "Resolvable vs EOM": row["Resolvable vs EOM"],
            })

    # Downloads
    st.success(f"Generated {len(results)} QC file(s).")
    st.dataframe(pd.DataFrame(summary_rows), width="stretch")

    st.subheader("Download individual QC files")
    for fname, data in results:
        st.download_button(f"Download {fname}", data=data, file_name=fname,
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    st.subheader("Download all as ZIP")
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as z:
        for fname, data in results: z.writestr(fname, data)
    st.download_button("Download QC_ALL.zip", data=zip_buf.getvalue(),
                       file_name="QC_ALL.zip", mime="application/zip")

# ================
# Node inspector
# ================
st.markdown("---")
st.subheader("Node Inspector (see exactly how a Node will match)")
nid = st.text_input("Enter a Node ID (e.g., PMS011, PMN045D, APG050)", "")
cw_uploader = st.file_uploader("Optional: test with a small crosswalk CSV (from,to)", type=["csv"], key="cw_tester")

# Minimal ad-hoc dumps for inspector (user can upload in the main panel for full run)
# Here we allow quick paste of sample rows if needed; but typically rely on the uploaded dumps above.
if nid:
    st.write("**Candidates (base)**:", node_key_candidates(nid))
    cw_map_view = {}
    if cw_uploader is not None:
        try:
            cw_df = pd.read_csv(cw_uploader)
            cw_map_view = load_crosswalk_map(cw_df)
        except Exception as e:
            st.warning(f"Crosswalk test file could not be read: {e}")
    else:
        # If the user already uploaded crosswalk in the main panel, re-use its map:
        # (We can’t access that map here cleanly without state; this simple viewer focuses on expansion.)
        cw_map_view = {}

    expanded = expand_with_crosswalk_and_bridging(
        node_key_candidates(nid),
        cw_map_view,
        enable_p_to_s=True,
        enable_ap_to_sm=True,
        enable_ap_to_am=False
    )
    st.write("**Expanded (with crosswalk + bridging)**:", expanded)
    st.caption("These are the exact keys we’ll try against id/lo_code across EOL/EOC/EOM/Nodes in the main build.")
