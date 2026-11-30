audyn.models.musicfm
====================

``audyn.models.musicfm`` provides MusicFM models pretrained on the Free Music
Archive (FMA) or Million Song Dataset (MSD). Use the matching Mel-spectrogram
transform to prepare waveforms for a pretrained model.

.. code-block:: python

    >>> from audyn.models import MusicFM
    >>> from audyn.transforms import MusicFMMelSpectrogram
    >>> dataset = "msd"
    >>> transform = MusicFMMelSpectrogram.build_from_pretrained(dataset=dataset)
    >>> model = MusicFM.build_from_pretrained("musicfm_msd")

See :doc:`pretrained` for the Torch Hub entry points.

Classes
-------

.. autoclass:: audyn.models.musicfm.MusicFM
   :members: build_from_pretrained, forward

.. autoclass:: audyn.models.musicfm.MusicFMMaskedTokenModel
   :members: build_from_pretrained, forward

.. autoclass:: audyn.transforms.musicfm.MusicFMMelSpectrogram
   :members: build_from_pretrained, forward
