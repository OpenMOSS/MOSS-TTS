from pathlib import Path


def resolve_pretrained_model_ref(model_ref):
    """Keep Hub identifiers as strings while resolving existing local paths."""
    model_id = str(model_ref)
    local_model_path = Path(model_id)
    return local_model_path if local_model_path.exists() else model_id
