# ingest/extract_layout.py
import pdfplumber
import pandas as pd
import json
from pathlib import Path

def extract_pdf_to_json(pdf_path: str, out_json: str):
    """
    Extrae texto y tablas básicas del PDF y guarda un JSON.
    """
    doc = {"doc_id": Path(pdf_path).stem, "pages": []}
    with pdfplumber.open(pdf_path) as pdf:
        for pnum, page in enumerate(pdf.pages, start=1):
            # texto completo de la página
            page_text = page.extract_text() or ""
            # extraer tablas (si hay)
            tables = []
            for table in page.extract_tables():
                try:
                    df = pd.DataFrame(table[1:], columns=table[0])
                except Exception:
                    # tabla sin encabezados
                    df = pd.DataFrame(table)
                tables.append({"table_md": df.to_markdown(index=False), "rows": len(df), "cols": len(df.columns)})
            doc["pages"].append({
                "page": pnum,
                "text": page_text,
                "tables": tables
            })
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    print(f"[ingest] JSON guardado en {out_json}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Uso: python extract_layout.py input.pdf output.json")
    else:
        extract_pdf_to_json(sys.argv[1], sys.argv[2])