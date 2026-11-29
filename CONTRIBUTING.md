# Contributing

Be respectful and inclusive in code, docs and discussion. Report conduct
problems to the maintainer privately (see `CITATION.cff` for contact).

## Workflow

1. Fork, clone, `npm install`, and create a branch.
2. Make focused commits; say why as well as what.
3. Add tests for fixes and features. Where a reference exists, compare against
   R or Python (see `tests/r-comparison.test.js`, `tests/python-comparison.test.js`).
4. Run `npm run test:run` before opening a pull request.
5. Document public functions with JSDoc; the API reference is generated from
   it with `npm run docs:api`.
6. Discuss large changes in an issue first.

Do not commit secrets or personal data. Releases are described in `RELEASING.md`.
