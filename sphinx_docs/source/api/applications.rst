実問題アプリケーションライブラリ (``qudas.applications``)
=========================================================

Quantum Kernel Clustering
-------------------------

.. autoclass:: qudas.application.clustering.QuantumKernelClustering
   :members:
   :undoc-members:

.. autoclass:: qudas.application.clustering.QuantumKernelClusteringAdapter
   :members:
   :show-inheritance:

Quantum Kernel Classification (SVM)
-----------------------------------

.. autoclass:: qudas.application.classification.QuantumKernelClassification
   :members:
   :undoc-members:

.. autoclass:: qudas.application.classification.QuantumKernelClassificationAdapter
   :members:
   :show-inheritance:

Probability & Risk Estimation
-----------------------------

Supports ``event_probability``, ``expected_loss``, ``threshold_exceedance``, and
``multi_threshold``. VaR / CVaR remain unimplemented (see ``unsupported_metrics``).

.. autoclass:: qudas.application.probability.ProbabilityEstimation
   :members:
   :undoc-members:

.. autoclass:: qudas.application.probability.ProbabilityEstimationAdapter
   :members:
   :show-inheritance:

Boolean Feasibility Search (Grover)
-----------------------------------

.. autoclass:: qudas.application.boolean_search.BooleanFeasibilitySearch
   :members:
   :undoc-members:

.. autoclass:: qudas.application.boolean_search.BooleanFeasibilitySearchAdapter
   :members:
   :show-inheritance:

VQE Ground State
----------------

.. autoclass:: qudas.application.vqe_app.VQEGroundState
   :members:
   :undoc-members:

.. autoclass:: qudas.application.vqe_app.VQEGroundStateAdapter
   :members:
   :show-inheritance:

Catalog API
-----------

.. autofunction:: qudas.api.catalog
