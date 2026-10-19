# data

Files that are downloaded or fetched go here and are never committed:

- `release/`: the experts' trained parts, the release files listed in `CHECKPOINTS.md`;
- `base/<expert>/`: the public base weights, if you want to reassemble a model (`CHECKPOINTS.md` names each file);
- `checkpoint-min_val_loss.pth`: the upstream FSFM checkpoint, if you want to rebuild the FSFM head.

The per-frame features that a re-fit of the feature probe would need are not released.
Everything else in `data/` is ignored by git, so only this README is tracked.
Nothing in `data/` is needed to run the tests or to regenerate the tables and figures from `results/`.
