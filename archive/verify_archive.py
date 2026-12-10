"""Verify the byte-for-byte preservation of relocated research artifacts."""
import hashlib
import json
from pathlib import Path

def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root/'archive/relocation_manifest.json').read_text())
    for item in manifest['files']:
        path = root/item['new']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f'Missing or changed archived file: {path}')
    print(f"Verified {len(manifest['files'])} relocated files; original content unchanged.")

if __name__ == '__main__':
    main()
