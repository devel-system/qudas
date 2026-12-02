What's New in Qudas 0.3.21
==========================

Business Constraint DSL / Application (local checkpoint, unpublished)
---------------------------------------------------------------------

* Declarative business constraints (required / forbid / implies / mutex / cardinality)
* ``BooleanFeasibilitySearch.from_business`` and ``items=`` avoid hand-written CNF
* Cardinality uses binomial encoding on search variables only (no auxiliary search qubits)
* Matplotlib visualization helpers ``visualize_oracle_resources`` / ``visualize_oracle_scaling``
