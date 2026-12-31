audyn.modules.sincnet
=====================

SincNet-related convolutional modules. The convolution blocks combine
convolution, max pooling, instance normalization, and LeakyReLU activation.
``QuadratureSincConv1d`` returns the magnitude of the quadrature sinc
convolution output.

Classes
-------

.. autoclass:: audyn.modules.sincnet.QuadratureSincConvBlock1d
   :members: forward

.. autoclass:: audyn.modules.sincnet.ConvBlock1d
   :members: forward

.. autoclass:: audyn.modules.sincnet.QuadratureSincConv1d
   :members: forward
