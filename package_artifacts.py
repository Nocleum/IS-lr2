from pathlib import Path
import zipfile

ROOTS = [
    Path("data/manifest.json"), Path("data/splits.json"),
    Path("index/vectors.npy"), Path("index/doc_map.jsonl"), Path("index/documents.jsonl"),
    Path("index/rankings.jsonl"), Path("index/passport.json"), Path("index/manifest.json"),
    Path("runs"), Path("mlflow.db"), Path("mlartifacts"), Path("mlruns"), Path("reports/generated"),
]


def main():
    output = Path("lr2_artifacts.zip")
    added = []
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for item in ROOTS:
            if not item.exists():
                continue
            if item.is_file():
                z.write(item, arcname=str(item))
                added.append(str(item))
            else:
                for p in sorted(item.rglob("*")):
                    if p.is_file():
                        z.write(p, arcname=str(p))
                        added.append(str(p))
    print(f"Created {output} ({output.stat().st_size:,} bytes), included {len(added)} files")
    for name in added: print(" -", name)

if __name__ == "__main__": main()
