"""Meridian subsystem: one shared graph + one sequence execution semantics
for both 功法 (inward, closed) and 秘法 (outward, open) sequences.

[v0.2] 功与秘共用序列结构 / 执行动作 / 经脉图；分类仅由首尾是否相同决定，
引擎逻辑中不存在任何"这是法术/这是功法"的标签判定。
"""
from .graph import Meridian  # noqa: F401
