What's New in Qudas 0.3.20
==========================

Resource-Aware Reversible Oracle (local checkpoint, unpublished)
----------------------------------------------------------------

* Synthesis strategies: ``standard``, ``min_ancilla``, ``min_depth``, ``sdk_hls``
* Resource budget ``ResourceBudget`` (qubit / ancilla / depth / gate). Exceeding the budget fails safely.
* Semantic verification and strategy comparison via ``compare_synthesis_strategies``
* Grover / BBHT can select a synthesis strategy. Enumeration during synthesis remains 0.
