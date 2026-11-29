# Scripts

| Script | Purpose |
|--------|---------|
| `build-api-docs.mjs` | `npm run docs:api`: TypeDoc (`typedoc.json`) to `docs/api/`, with Jekyll front matter |
| `typedoc-plugin-ds.mjs` | TypeDoc plugin used by the above: drops `_`-prefixed and inherited members |
| `convert-notebooks.py`, `convert-notebooks.sh` | `npm run docs:convert`: user-guide notebooks to `docs/_tutorials/` (needs `jupyter nbconvert`) |
| `sync-version.mjs` | Run by `npm version`: copies the version into `deno.json` (see `RELEASING.md`) |
| `compare-gp.js`, `compare-gp-vs-sklearn.js`, `debug-sklearn.py`, `rda_penguins.js` | Ad hoc checks: GP against scikit-learn, RDA on penguins |

`generate-docs.js`, `bump-version.js`, `sync-version.js` and `release.sh`
predate the current release and docs flow; do not use them.
