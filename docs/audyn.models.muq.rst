audyn.models.muq
================

``audyn.models.muq`` provides MuQ models pretrained on the Million Song Dataset
(MSD). Use the matching Mel-spectrogram transform to prepare waveforms for a
pretrained model.

.. code-block:: python

    >>> from audyn.models import MuQ
    >>> from audyn.transforms import MuQMelSpectrogram
    >>> transform = MuQMelSpectrogram.build_from_pretrained(dataset="msd")
    >>> model = MuQ.build_from_pretrained("muq_msd")

See :doc:`pretrained` for the Torch Hub entry points.

Classes
-------

.. autoclass:: audyn.models.muq.MuQ
   :members: build_from_pretrained, forward

.. autoclass:: audyn.models.muq.MuQMaskedTokenModel
   :members: build_from_pretrained, forward

.. autoclass:: audyn.models.muq.MuQRVQ
   :members: forward

.. autoclass:: audyn.transforms.muq.MuQMelSpectrogram
   :members: build_from_pretrained, forward
