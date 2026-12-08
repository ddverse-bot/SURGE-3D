
# Mathematical Foundations of SURGE-3D

This directory provides the mathematical foundations and detailed derivations underlying **SURGE-3D**.

SURGE-3D studies the spatial organisation of predictive uncertainty around three-dimensional anatomical surfaces. Its central idea is to characterise how uncertainty is distributed across local surface neighbourhoods at multiple physical scales, and to regularise unusually concentrated uncertainty using an empirically estimated concentration envelope.

## Contents

The mathematical formulation is organised into five sections:

1. **Geometric Setup** — Definition of the volumetric domain, predicted anatomical regions, and their surfaces.
2. **Local Neighbourhoods** — Construction of physical-space neighbourhoods around sampled surface points.
3. **Uncertainty Geometry** — Definition and spatial smoothing of predictive uncertainty.
4. **Concentration Envelope** — Quantification of local uncertainty concentration relative to neighbourhood size.
5. **SURGE Regularization** — Derivation of the regularisation objective and its integration into the segmentation loss.

## Figures

The `figures/` directory contains geometric illustrations accompanying the mathematical explanations. These figures are intended to complement the formal notation and derivations, not replace them.

## Mathematical Scope

The document distinguishes between:

- **Mathematical definitions:** the geometric and probabilistic quantities used by the method.
- **Methodological derivations:** how local uncertainty concentration is quantified.
- **Implementation choices:** sampling, neighbourhood scales, envelope estimation, and optimisation details.

The equations and implementation-specific details should be consistent with the corresponding source code in `src/surge3d/`.

## Relationship to the Main Repository
The main README describes the method and its experimental workflow; this document develops its mathematical foundations in greater depth.
