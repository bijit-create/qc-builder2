# QC Sheet Builder — Robust (Auto-detect + Crosswalk + Bridging)

Upload:
- Mapping sheets (Excel, multiple)
- Dump CSVs in any order (nodes / EOL / EOC / EOM / optional crosswalk)

Features:
- Auto-detect dump roles by filename/content and fix swapped files
- Crosswalk CSV (from_code → to_code)
- Bridging (P→S, AP→SM/AM)
- Multi-key joins (id, lo_code prefix)
- Coverage diagnostics + Node Inspector

## Run locally
python -m pip install -r requirements.txt
python -m streamlit run app.py
