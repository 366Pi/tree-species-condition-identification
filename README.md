# Tree Species and Condition Identification Scenario

## Overview

Build a self-contained tree species and visible condition identification prototype using open, synthetic, or contributor-created tree imagery.

This scenario should classify tree images or tree crops into public-safe labels such as broad species group, visible condition, leaf state, season, and image quality. It should not depend on a separate detection project, internal Canopy system, private imagery, or proprietary taxonomy.

## What Problem It Solves

Canopy-style analytics require interpretable tree-level labels before insights can be reviewed or aggregated. This scenario explores a practical public-safe workflow for classifying tree images into useful labels while preserving uncertainty and reviewability.

The goal is not to create a certified arborist diagnosis system or exhaustive global species classifier. The goal is to create a limited-scope reference implementation for tree image classification, label taxonomy, confidence reporting, and human review.

## Scope

The implementation should include:

- local upload or folder-based ingestion of tree images or tree crops
- a public-safe label taxonomy
- classification for labels such as:
  - broad species group, where available
  - healthy / stressed / damaged / uncertain
  - leafy / leafless / partial foliage
  - season or visible environment
  - image quality flags
- confidence or uncertainty reporting
- lightweight review UI, static gallery, or notebook for correcting labels
- reviewed label export
- evaluation script using labeled examples where available
- documentation for setup, usage, assumptions, and limitations

## Non-Goals

This work packet is not intended to cover:

- private field imagery or customer datasets
- proprietary Canopy species taxonomy
- exhaustive global tree-species identification
- certified plant disease diagnosis
- tree detection or segmentation as a required dependency
- tree re-identification across visits
- carbon estimation or ESG reporting
- internal Canopy architecture or roadmap implementation

## Expected Deliverables

A complete contribution should include:

- working local classification or multimodal inference prototype
- public-safe label taxonomy in JSON, YAML, or Markdown
- sample open/synthetic/contributor-created images or download instructions
- prediction output schema
- generated sample predictions
- lightweight review UI, gallery, or notebook
- reviewed label export format
- evaluation script and sample evaluation output where labels exist
- setup and running documentation
- notes on assumptions, uncertainty handling, failure cases, and limitations

## Success Criteria

A submission will be considered successful if:

- it runs locally without private internal APIs
- it uses open, synthetic, or contributor-created imagery only
- it produces structured labels with confidence or uncertainty values
- it handles uncertainty instead of forcing labels in unclear cases
- outputs can be reviewed and corrected by a human
- reviewed or corrected labels can be exported
- evaluation metrics are reported when labeled data is available
- the taxonomy can be extended without major code changes

## Suggested Stack

Preferred stack:

- Python
- PyTorch / Hugging Face / timm
- OpenCLIP, DINOv2, ConvNeXt, ViT, YOLO classification, or similar open tooling
- Streamlit, Gradio, static HTML, or notebook-based review where useful
- JSON, JSONL, or CSV for prediction and review outputs

## Output Contract

The implementation should export prediction results in a documented format. A useful minimal shape is:

```json
{
  "image_id": "string",
  "source_file": "string",
  "method": "tree_species_condition_identification",
  "predictions": {
    "species_group": {
      "label": "string",
      "confidence": 0.0,
      "uncertainty_notes": "string"
    },
    "visible_condition": {
      "label": "healthy | stressed | damaged | uncertain",
      "confidence": 0.0,
      "uncertainty_notes": "string"
    },
    "leaf_state": {
      "label": "leafy | leafless | partial_foliage | uncertain",
      "confidence": 0.0
    },
    "image_quality": {
      "label": "good | blurry | occluded | low_light | uncertain",
      "confidence": 0.0
    }
  },
  "review": {
    "status": "pending | accepted | rejected | edited",
    "reviewer_notes": "string"
  },
  "run_metadata": {
    "model_name": "string",
    "model_version": "string",
    "runtime": "local | hosted",
    "latency_ms": 0
  }
}
```

## Design Notes

This packet should remain independent. It may optionally accept tree crops exported by another tool, but it must also be useful with ordinary image-folder input.

The intended flow is:

```text
Tree image or crop
-> local ingestion
-> classification or multimodal inference
-> structured labels with uncertainty
-> human review
-> reviewed label export
```

## Safety and Data Notes

Do not include private field imagery, private location data, customer imagery, restricted-license datasets, or internal Canopy data.

Avoid claims of botanical, clinical, regulatory, or scientific certainty. Outputs are candidate labels for review, not authoritative diagnosis.

## Submission Guidelines

- Fork the repository and create a feature branch for your contribution.
- Submit your work through a pull request against the main repository. Do not submit code, imagery, annotations, or datasets through email, chat, or shared drives.
- Open an issue first if your proposed approach changes the scope materially, introduces a major dependency, requires a hosted service by default, or needs a different runtime than the one described in this README.
- Include a short solution approach in the pull request that explains the model choice, taxonomy design, inference workflow, review workflow, design tradeoffs, and known limitations.
- Include architecture documentation that shows the main components, data flow, configuration files, local storage, label taxonomy, and output artifacts. A simple diagram is preferred where useful.
- Include setup and running instructions that allow a reviewer to run the project from a clean checkout.
- Include deployment notes, even if the project only runs locally. State the expected runtime, environment variables, model setup, storage paths, and optional services.
- Include scaling notes that explain what would need to change for larger image sets, batch inference, GPU execution, model serving, cloud storage, queues, or managed compute.
- Include integration notes describing how prediction outputs could later feed dashboards, review workbenches, or other tree analytics workflows without depending on hidden internal APIs.
- Include code documentation for public functions, configuration options, CLI commands, model inputs, label taxonomy, data formats, review states, and export formats.
- Include sample inputs and outputs using open, synthetic, or contributor-created imagery only.
- Include tests or validation checks for core behavior, such as taxonomy validation, image loading, prediction export, review state handling, and error handling.
- Include a short quality report or evidence section showing sample runs, known failure cases, and how reviewers should inspect outputs.
- Keep secrets, credentials, API keys, generated caches, local model files, large generated outputs, and local environment files out of the repository.
- Add or update `.gitignore` where needed to prevent accidental submission of local data, model artifacts, generated files, or credentials.
- Use clear commit messages and keep unrelated refactors out of the pull request.
- The pull request should be reviewable as a standalone contribution: reviewers should not need access to internal roadmaps, private datasets, or proprietary platform details to understand or run it.

