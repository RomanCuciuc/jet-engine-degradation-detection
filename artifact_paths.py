from pathlib import Path


def protect_archived_run(models_dir, name):
    from config import MODELS_DIR
    if Path(models_dir).resolve() == MODELS_DIR.resolve():
        existing, _, _ = run_paths(MODELS_DIR.parent, name)
        if existing != MODELS_DIR/name:
            raise ValueError(f'Run is archived at {existing}. Use a new run name.')


def run_paths(root, name):
    root = Path(root)
    candidates = [root/'models'/name, root/'archive/experiments'/name,
                  root/'archive/verification/models'/name]
    existing = [p for p in candidates if p.exists()]

    if len(existing) > 1:
        raise ValueError(f'Ambiguous run name: {name}')
    model = existing[0] if existing else candidates[0]
    results = root/'archive/verification' if model == candidates[2] else root/'results'
    return model, results/'evaluations'/name, results/'prepared'/name


def historical_path(root, relative):
    import json
    relative = str(relative).replace('\\', '/')
    manifest = Path(root)/'archive/relocation_manifest.json'
    if manifest.exists():
        mapping = json.loads(manifest.read_text(encoding='utf-8'))['directories']
        for old, new in sorted(mapping.items(), key=lambda item: -len(item[0])):
            if relative == old or relative.startswith(old+'/'):
                return Path(root)/(new+relative[len(old):])
    return Path(root)/relative
