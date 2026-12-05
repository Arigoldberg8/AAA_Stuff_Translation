# Data

Nothing in this folder is tracked by git.

```
raw/<source>/<YYYY-MM-DD>/   Untouched pulls, one folder per pull date. Never overwritten.
interim/                     Cleaned and joined tables
processed/                   Model-ready features and outcomes
```

Every processed file records which raw snapshot date it was built from.
