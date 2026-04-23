try:
    from flash_attn_interface import (
        _flash_attn_backward,
        _flash_attn_forward,
        flash_attn_func,
        flash_attn_varlen_func,
        flash_attn_with_kvcache,
    )
except ImportError:
    from flash_attn_3 import (  # type: ignore[no-redef]
        _flash_attn_backward,
        _flash_attn_forward,
        flash_attn_func,
        flash_attn_varlen_func,
        flash_attn_with_kvcache,
    )

__all__ = [
    "flash_attn_func",
    "flash_attn_varlen_func",
    "flash_attn_with_kvcache",
    "_flash_attn_forward",
    "_flash_attn_backward",
]
