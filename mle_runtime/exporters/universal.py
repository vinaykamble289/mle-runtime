"""Legacy 2.x ``UniversalExporter`` kept for backward compatibility."""

from typing import Any, Dict


class UniversalExporter:
    """Detects the framework of a model and exports it with the matching adapter."""

    def export(self, model: Any, output_path, input_shape=None, **kwargs) -> Dict[str, Any]:
        from ..api import export
        n = int(input_shape[-1]) if input_shape else None
        return export(model, output_path, n_features=n, **kwargs)

    @property
    def supported_frameworks(self):
        from .base import adapters
        return {name: a.detect for name, a in adapters().items()}
