"""End-to-end Real2Proc runner: stages A (geometry) through E (assembly).

Each stage reads the previous stage's outputs from disk (formats defined in
real2proc.io) and caches its own, so stages can run in different conda envs.
"""
