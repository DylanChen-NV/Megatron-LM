# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Shared numerical merge/adjoint primitives; no runtime registration or hooks.

Adapted from the validated M implementation at kernelpi-recipes 1790e7da.
Actor and rollout integration is explicit and model-scoped. Importing this
package never changes a trainer, agent loop, or vLLM class.
"""
