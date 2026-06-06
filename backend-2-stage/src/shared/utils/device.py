"""Tiện ích chọn device PyTorch — dùng chung cho analyze và benchmark."""

import torch


def pick_device() -> str:
    """Trả về "mps" nếu Metal GPU khả dụng, ngược lại "cpu"."""
    return "mps" if torch.backends.mps.is_available() else "cpu"
