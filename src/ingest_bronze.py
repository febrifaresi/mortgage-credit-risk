"""Bronze: the 22 Freddie Mac sample zips as typed-string parquet, one file per vintage and table, plus a manifest."""
import hashlib
import json
import zipfile

import duckdb

from config import BRONZE, ORIG_COLS, PERF_COLS, RAW, VINTAGES


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def ingest() -> dict:
    BRONZE.mkdir(parents=True, exist_ok=True)
    tmp = BRONZE / "_tmp"
    tmp.mkdir(exist_ok=True)
    con = duckdb.connect()
    manifest = {"source": "Freddie Mac Single-Family Loan-Level Dataset, release R48, sample files", "files": []}
    for y in VINTAGES:
        z = RAW / f"sample_{y}.zip"
        entry = {"file": z.name, "bytes": z.stat().st_size, "sha256": sha256(z)}
        with zipfile.ZipFile(z) as zf:
            for kind, cols in (("orig", ORIG_COLS), ("perf", PERF_COLS)):
                member = f"sample_{kind}_{y}.txt"
                zf.extract(member, tmp)
                src = tmp / member
                colspec = "{" + ", ".join(f"'{c}': 'VARCHAR'" for c in cols) + "}"
                out = BRONZE / f"{kind}_{y}.parquet"
                con.execute(f"""COPY (SELECT * FROM read_csv('{src}', delim='|', header=false, columns={colspec},
                                quote='', null_padding=true)) TO '{out}' (FORMAT parquet, COMPRESSION zstd)""")
                n = con.execute(f"SELECT count(*) FROM '{out}'").fetchone()[0]
                entry[f"{kind}_rows"] = n
                src.unlink()
        manifest["files"].append(entry)
        print(y, entry["orig_rows"], entry["perf_rows"], flush=True)
    tmp.rmdir()
    (BRONZE / "_manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


if __name__ == "__main__":
    ingest()
