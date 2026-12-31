# Changelog

## 1.3.0 · Unreleased

- Include the existing V7 and V7R research paths in the full source distribution. Use dedicated launchers and bind project checks to the packaged modules. The sidebar extension remains independent.
- Document how to choose a version, distinguish editable cages from runtime meshes and verify dimensions after edits. Include the limits of the regression, holdout and Tripo comparisons.
- Add a procedural box test covering input identity, generation, cross-version refusal, edits, reopen, undo and GLB geometry.

- Add an opt-in `rim_fit` mode. Drive a quad detail mesh from live level-2 cage triangles without retaining a live reference to the previous model.
- Check the actual evaluated surface on apply and reopen. Reject changes to the attachment, topology or cage attributes during manual adoption. Return ordered bevel loops for scripted editing.
- Include an independent in-memory loop edit and geometry check, plus coverage in the extension, CLI and background tests.

## 1.2.0 · Local build

- Add explicit circular shoulder and faceted band layouts to the workbench, file worker and sidebar. Use actual mesh tessellation and verify it again on write.
- Preserve exterior custom normal codes, interpolate each side of split UVs and return two ordered editable loops for the faceted band.
- Add a separate static level-2 rim shading workflow for fixed silhouettes. Report control surface error separately from subdivision.

## 1.1.0 · Local build

- Preview selected faces, a seed region or existing repair marks in the CLI and Blender panel. Apply one deterministic choice with version checks and undo.
- Split full bands by millimetres or rows and rebuild planar transitions with fixed rims. Rank distinct layouts by pole clearance, spacing and face shape. Reject excessive sampled surface drift.
- Expose mesh inventory and a suggested camera direction in the file workflow. Add agent examples, side-by-side cage and subdivision checks, and regression tests.

## 1.0.0 · 2026-12-28

First public release for Windows x64 and Blender 5.3.0.

- Installable Blender extension with static retopology and character fitting panels.
- Four CLI groups exposing 19 operations, local fixture generators, protected outputs and independent file verification.
- Queue cancellation, resume, external edit detection, automatic reduction and bounded local repair. The native libraries ship with their C++ sources.
- Read-only material signal and render UV inspection.
- Chinese agent skill with six example requests, five inspection scripts, a shared path helper and an illustrated repair guide.

The underlying command contracts retain their own identifiers for compatibility.

| Component | Contract |
|---|---|
| Static workbench | 0.4.0-dev |
| Queue | 0.5.1-dev |
| Appearance checks | 0.6.0-dev |
| Character fitting | 0.12.2-dev |
