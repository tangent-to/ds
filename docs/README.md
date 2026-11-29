# Documentation site

Jekyll site with the [just-the-docs](https://just-the-docs.com/) theme,
published at <https://tangent-to.github.io/ds/>.

- Hand-written pages: `index.md`, `getting-started.md`, `tutorials.md`,
  `examples.md`, `api-reference.md`.
- `api/` is generated from JSDoc by `npm run docs:api`
  (`scripts/build-api-docs.mjs`, TypeDoc config in `typedoc.json`). Do not edit it by hand.

Run locally (Ruby and Bundler required):

```bash
npm run docs:api
cd docs && bundle install && bundle exec jekyll serve   # http://localhost:4000/ds/
```

Deploy: run the `Deploy Site` workflow (`.github/workflows/deploy-site.yml`)
from the Actions tab. It regenerates `api/`, converts the user-guide
notebooks, and pushes `docs/` to `gh-pages`.
