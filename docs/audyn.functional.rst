audyn.functional
================

``audyn.functional`` provides functional APIs.

Activation
----------

.. autofunction:: audyn.functional.scaled_dot_product_attention

.. autofunction:: audyn.functional.sliding_window_multihead_attention

Assignment
----------

.. autofunction:: audyn.functional.optimal_assignment

Bitnet
------

.. autofunction:: audyn.functional.bitlinear158

.. autofunction:: audyn.functional.bitlinear158_inference

.. autofunction:: audyn.functional.round_clip

.. autofunction:: audyn.functional.round_clamp

.. autofunction:: audyn.functional.quantize_weight

Clustering
----------

.. autofunction:: audyn.functional.kmeans_clustering

.. autofunction:: audyn.functional.online_kmeans_clustering

.. autofunction:: audyn.functional.initialize_centroids

Diarization
-----------

.. autofunction:: audyn.functional.powerset_to_multilabel

.. autofunction:: audyn.functional.multilabel_to_powerset

Hyperbolic
----------

.. autofunction:: audyn.functional.mobius_add

.. autofunction:: audyn.functional.mobius_sub

.. autofunction:: audyn.functional.mobius_scalar_mul

Loudness
--------

.. autofunction:: audyn.functional.compute_loudness

.. autofunction:: audyn.functional.normalize_by_loudness

Melspectrogram
--------------

.. autofunction:: audyn.functional.melscale_fbanks

Poincare
--------

.. autofunction:: audyn.functional.poincare_distance

Positional encoding
-------------------

.. autofunction:: audyn.functional.rotary_positional_embedding

.. autofunction:: audyn.functional.extrapolatable_rotary_positional_embedding

.. autofunction:: audyn.functional.partial_rotary_positional_embedding

Vector quantization
-------------------

.. autofunction:: audyn.functional.quantize_vector

.. autofunction:: audyn.functional.quantize_gumbel_vector

.. autofunction:: audyn.functional.quantize_residual_vector

Selective scan
--------------

.. autofunction:: audyn.functional.selective_scan

Submodules
----------

.. toctree::
   :maxdepth: 1

   audyn.functional.madmom
