"""Multiresolution hash encoding for neural graphics primitives, written from scratch.

Layout:
    encoding    identity, frequency and multiresolution hash encodings of coordinates
    field       an encoding followed by a small MLP
    tasks       three things to fit: a photo, a signed-distance shape, a radiance field
    scene       an analytic 3-D scene and cameras, the ground truth for the radiance field
    render      volume rendering along camera rays
    train       fitting a field to a task while recording quality against wall-clock time
"""
__version__ = "1.0.0"
