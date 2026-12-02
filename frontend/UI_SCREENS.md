# GG-10 — React UI implementation, phase 2

Contributor role: Nayab Sajid, frontend and integration.
Base: `feature/frontend-nayab`, commit `f59f870`.

## Screen 3 — Feature Analysis

Covers the presentation of modules 8, 9, 10 and 11: color, contour and shape, object counting, and texture.

- Shapes/counting: synthetic sample canvas, minimum-area control, contour and region-label toggles, object count, region area/perimeter/circularity/aspect ratio table.
- Color: palette-size control, sample quantization preview, color distribution table and percentage strip.
- Texture: GLCM distance/direction controls, LBP configuration display, illustrative analysis windows and descriptor cards.
- Input validation for PNG/JPEG/WebP up to 15 MB. Uploaded-image analysis is disabled and clearly labelled as pending backend integration.
- JSON feature export includes provenance and mode.

The contour, counting, color, and texture backend modules remain owned by their assigned members. UI sample geometry is calculated from SVG primitives; it is not image segmentation.

## Screen 4 — Feature Selection & Classifier

Covers presentation of module 14.

- Feature candidates grouped as Shape, Color, and Texture, with individual checkboxes.
- Binary PSO configuration, SVM kernel setting, population, iterations and feature-count penalty.
- An empty candidate pool disables the run button.
- Rerunning or changing relevant settings clears stale output.
- Simulated fitness plot, retained-feature badges, feature-count reduction, comparison table and confusion matrix.
- Accuracy, precision, recall and F1 are derived consistently from the synthetic matrix.
- Clearly labelled JSON results export; no training or actual optimizer execution.

## Backend integration handoff

These are suggested data needs, not implemented or agreed endpoints:

- Features screen: processed preview/mask, region records, total count, palette colors and proportions, GLCM/LBP values, parameters, and runtime.
- Classifier screen: feature names, selected subset, optimizer history, predictions or confusion matrix, baseline metrics, feature penalty and runtime.
- Add a real-data mode only when actual API results are available. Retain an explicit demo mode. Do not relabel sample results as measured outputs.
- Backend ownership, paths and response contracts must be agreed with the module owners before connecting.

## Local validation

`npm test` checks geometry and metric correctness. `npm run build` checks TypeScript and bundles the four-screen UI. Browser checks exercise tabs, filtering, feature pool controls, run states and sample results.

## Review description

Adds Feature Analysis and Feature Selection & Classifier React screens to the existing SwarmVision frontend. Includes synthetic demo states, validated local previews, consistent metric calculations, responsive layouts, and JSON export. Backend algorithms and API integration remain pending.
