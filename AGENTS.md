# VISORA Engineering Instructions

Before beginning any task:

1. Read docs/PROJECT_STATUS.md.
2. Inspect the existing repository.
3. Check Git status and existing changes.
4. Inspect relevant implementation files.
5. Verify actual progress before continuing.

## Core Rules

- Preserve existing working functionality.
- Never restart the project from scratch.
- Never fabricate results, predictions or metrics.
- Never overwrite trained models without authorization.
- Never interrupt active ML processes unnecessarily.
- Never delete datasets or embeddings without approval.
- Never commit or push without authorization.
- Keep all implementation compatible with the local
  Apple Silicon development environment.
- Update docs/PROJECT_STATUS.md after verified milestones.

## Machine Learning Rules

- Prevent data leakage.
- Use reproducible random seeds.
- Remove exact duplicate leakage across splits.
- Quarantine conflicting duplicate labels.
- Fit preprocessing on training data only.
- Tune hyperparameters on validation data only.
- Keep the test partition untouched until final evaluation.
- Report actual metrics and limitations.
- Distinguish pretrained components from custom training.
- Evaluate retrieval separately from scene classification.
- Use memory-efficient processing for 16 GB RAM.
- Preserve checkpoint and resume functionality.

## Project Continuity

Every session must leave sufficient documentation for
another AI agent to continue without previous chat history.

Document:
- Changes made
- Commands executed
- Tests passed or failed
- Current progress
- Known issues
- Next actionable milestone

Respond in English.
