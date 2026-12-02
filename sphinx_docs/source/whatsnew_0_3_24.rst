What's New in Qudas 0.3.24
==========================

Reversible Constant Comparator (local checkpoint, unpublished)
--------------------------------------------------------------

* Direct constant comparison for ``at_most_k`` / ``at_least_k`` on the reversible binary counter
* ``comparator_strategy="direct"`` (default) or ``"or_of_equality"`` (legacy)
* Shared clean compare workspace (+1 ancilla); Boolean meaning and search space ``2^n`` unchanged
* Audit helper ``audit_comparator_strategies`` for gate / depth / ancilla comparison
* See ``docs/architecture/reversible-comparator.md``
