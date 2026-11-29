/**
 * R-style Formula Parser
 *
 * Supports:
 * - Basic formulas: 'y ~ x1 + x2'
 * - Interactions: 'y ~ x1 * x2' (expands to x1 + x2 + x1:x2)
 * - Transformations: 'y ~ log(x1) + sqrt(x2)'
 * - I() for inline expressions: 'y ~ I(x^2)'
 * - Polynomials: 'y ~ poly(x, 3)'
 * - Mixed effects, as lme4: '(1 | g)', '(x | g)' (correlated intercept and
 *   slope), '(0 + x | g)', '(x || g)' (uncorrelated), several terms, and
 *   groupings 'a:b' and 'a/b' (= a + a:b); random-effect terms are numeric
 *   columns
 */

import { normalize, normalizeNaOmit } from './table.js';

const isMissing = (v) =>
  v === null || v === undefined || (typeof v === 'number' && Number.isNaN(v));

/**
 * Parse an R-style formula string
 * @param {string} formula - Formula string like 'y ~ x1 + x2'
 * @param {Array<Object>|Object} data - Data array or table
 * @returns {Object} Parsed formula specification
 */
export function parseFormula(formula, _data = null) {
  // Split on ~ to get response and predictors
  const parts = formula.split('~').map(s => s.trim());

  if (parts.length !== 2) {
    throw new Error(`Invalid formula: ${formula}. Expected format 'y ~ x1 + x2'`);
  }

  const [responsePart, predictorsPart] = parts;

  // Parse response (left side)
  const response = parseResponse(responsePart);

  // Parse predictors (right side), including random effects
  const { fixed, random } = parsePredictors(predictorsPart);

  return {
    response,
    fixed,
    random,
    original: formula
  };
}

/**
 * Parse response variable (left side of ~)
 */
function parseResponse(part) {
  const trimmed = part.trim();

  // Handle backtick-quoted response variable
  if (trimmed.startsWith('`') && trimmed.endsWith('`')) {
    return {
      variable: trimmed.slice(1, -1),
      transform: null
    };
  }

  // Check for transformation on backtick-quoted variable: log(`col name`)
  const backtickTransformMatch = trimmed.match(/^(\w+)\(`([^`]+)`\)$/);
  if (backtickTransformMatch) {
    return {
      variable: backtickTransformMatch[2],
      transform: backtickTransformMatch[1]
    };
  }

  // Check for transformation
  if (trimmed.includes('(')) {
    const match = trimmed.match(/^(\w+)\((.*)\)$/);
    if (match) {
      return {
        variable: match[2],
        transform: match[1]
      };
    }
  }

  return {
    variable: trimmed,
    transform: null
  };
}

/**
 * Parse predictor side (right side of ~)
 */
function parsePredictors(part) {
  // Extract random effects first (anything in parentheses with |)
  const randomEffects = [];
  let fixedPart = part;

  // Match random effects: (terms | grouping) or (terms || grouping)
  const randomRegex = /\(([^|()]+)(\|\|?)([^|()]+)\)/g;
  let match;

  while ((match = randomRegex.exec(part)) !== null) {
    const terms = match[1].trim();
    const grouping = match[3].trim();
    randomEffects.push({ terms, grouping, correlated: match[2] === '|' });

    // Remove this random effect from the fixed part
    fixedPart = fixedPart.replace(match[0], '');
  }

  if (fixedPart.includes('|')) {
    throw new Error(
      `Random-effects term in '${part.trim()}' is not supported: its terms must be numeric column names, as in (x | g)`,
    );
  }

  // Parse fixed effects
  const fixedTerms = parseFixedTerms(fixedPart);

  // Parse random effects structure
  const random = randomEffects.length > 0
    ? parseRandomEffects(randomEffects)
    : null;

  return {
    fixed: fixedTerms,
    random
  };
}

/**
 * Parse fixed effects terms
 */
function parseFixedTerms(part) {
  const tokens = tokenize(part);

  // Split the token stream into top-level groups separated by '+'
  const groups = [];
  let current = [];
  for (const token of tokens) {
    if (token === '+') {
      if (current.length) groups.push(current);
      current = [];
    } else if (token === '-') {
      throw new Error(
        "Formula term removal with '-' is not supported; list the desired terms with '+' " +
          '(use the intercept option to drop the intercept)',
      );
    } else {
      current.push(token);
    }
  }
  if (current.length) groups.push(current);

  const expanded = [];
  for (const group of groups) {
    // A bare '1' is the intercept, which the fitter adds itself
    if (group.length === 1 && group[0] === '1') continue;
    for (const term of expandGroup(group)) {
      expanded.push(term);
    }
  }

  return dedupeTerms(expanded);
}

/**
 * Expand one '+'-separated group of tokens into terms.
 *
 * ':' binds tighter than '*'. A group like `a * b:c` is split on '*' into
 * factor chains ([a] and [b, c]); each chain alone is one term (an
 * interaction if it has several factors), and '*' crosses chains R-style:
 * a * b * c -> a + b + c + a:b + a:c + b:c + a:b:c.
 */
function expandGroup(group) {
  // Split on '*' into chains, each chain a list of ':'-joined factor tokens
  const chains = [[]];
  for (const token of group) {
    if (token === '*') {
      chains.push([]);
    } else if (token === ':') {
      continue;
    } else {
      chains[chains.length - 1].push(parseTerm(token));
    }
  }

  if (chains.some((chain) => chain.length === 0)) {
    throw new Error(`Invalid formula term: ${group.join(' ')}`);
  }

  const asTerm = (factors) =>
    factors.length === 1 ? factors[0] : { type: 'interaction', terms: factors };

  if (chains.length === 1) {
    return [asTerm(chains[0])];
  }

  // Cross the chains: every non-empty subset, main effects first
  const terms = [];
  const n = chains.length;
  const subsets = [];
  for (let mask = 1; mask < (1 << n); mask++) {
    subsets.push(mask);
  }
  const popcount = (m) => {
    let c = 0;
    while (m) {
      c += m & 1;
      m >>= 1;
    }
    return c;
  };
  subsets.sort((a, b) => popcount(a) - popcount(b) || a - b);

  for (const mask of subsets) {
    const factors = [];
    for (let i = 0; i < n; i++) {
      if (mask & (1 << i)) factors.push(...chains[i]);
    }
    terms.push(asTerm(factors));
  }

  return terms;
}

/**
 * Remove duplicate terms (e.g. from `a + a` or overlapping expansions),
 * keeping first occurrence order
 */
function dedupeTerms(terms) {
  const seen = new Set();
  const result = [];
  for (const term of terms) {
    const key = termKey(term);
    if (!seen.has(key)) {
      seen.add(key);
      result.push(term);
    }
  }
  return result;
}

function termKey(term) {
  if (term.type === 'interaction') {
    return term.terms.map(termKey).sort().join(':');
  }
  return JSON.stringify(term);
}

/**
 * Tokenize formula string
 * Supports backtick-quoted identifiers for column names with spaces/special chars
 */
function tokenize(str) {
  const tokens = [];
  let current = '';
  let parenDepth = 0;
  let inBacktick = false;

  for (let i = 0; i < str.length; i++) {
    const char = str[i];

    if (char === '`') {
      inBacktick = !inBacktick;
      current += char;
    } else if (inBacktick) {
      current += char;
    } else if (char === '(') {
      parenDepth++;
      current += char;
    } else if (char === ')') {
      parenDepth--;
      current += char;
    } else if ((char === '+' || char === '-' || char === '*' || char === ':') && parenDepth === 0) {
      if (current.trim()) {
        tokens.push(current.trim());
      }
      tokens.push(char);
      current = '';
    } else if (char === ' ' && parenDepth === 0) {
      // Skip whitespace outside parentheses and backticks
      continue;
    } else {
      current += char;
    }
  }

  if (current.trim()) {
    tokens.push(current.trim());
  }

  return tokens;
}

/**
 * Strip backticks from a quoted identifier
 */
function stripBackticks(name) {
  if (name.startsWith('`') && name.endsWith('`')) {
    return name.slice(1, -1);
  }
  return name;
}

/**
 * Parse a single term
 */
function parseTerm(token) {
  // Handle backtick-quoted identifiers
  if (token.startsWith('`') && token.endsWith('`')) {
    return {
      type: 'variable',
      name: token.slice(1, -1)
    };
  }

  // Check for function calls on backtick-quoted variables: log(`col name`)
  const backtickFuncMatch = token.match(/^(\w+)\(`([^`]+)`(?:,\s*(.*))?\)$/);
  if (backtickFuncMatch) {
    const func = backtickFuncMatch[1];
    const quotedArg = backtickFuncMatch[2];
    const extraArgs = backtickFuncMatch[3];

    if (func === 'poly' && extraArgs) {
      return {
        type: 'polynomial',
        variable: quotedArg,
        degree: parseInt(extraArgs.trim())
      };
    } else {
      return {
        type: 'transform',
        transform: func,
        variable: quotedArg
      };
    }
  }

  // Check for function calls
  const funcMatch = token.match(/^(\w+)\((.*)\)$/);
  if (funcMatch) {
    const func = funcMatch[1];
    const args = funcMatch[2];

    // Handle special functions
    if (func === 'I') {
      // Inline expression: I(x^2)
      return {
        type: 'expression',
        expression: args,
        variables: extractVariables(args)
      };
    } else if (func === 'poly') {
      // Polynomial: poly(x, 3)
      const [variable, degree] = args.split(',').map(s => s.trim());
      return {
        type: 'polynomial',
        variable: stripBackticks(variable),
        degree: parseInt(degree)
      };
    } else {
      // Transform: log(x), sqrt(x), etc.
      return {
        type: 'transform',
        transform: func,
        variable: stripBackticks(args.trim())
      };
    }
  }

  // Simple variable
  return {
    type: 'variable',
    name: token
  };
}

/**
 * Extract variable names from an expression
 */
function extractVariables(expr) {
  // Simple extraction - just find word characters
  const matches = expr.match(/\b[a-zA-Z_]\w*\b/g);
  return matches ? [...new Set(matches)] : [];
}

/**
 * Parse random effects structure
 */
function parseRandomEffects(randomEffects) {
  const structure = {
    intercept: null,
    slopes: {},
    // One entry per lme4 term: { grouping, factors, names }
    bars: []
  };

  for (const { terms, grouping, correlated } of randomEffects) {
    const cleanGrouping = stripBackticks(grouping);
    const termsList = terms.split('+').map(t => t.trim());
    structure.bars.push(...parseBar(termsList, cleanGrouping, correlated));

    for (const term of termsList) {
      if (term === '1') {
        // Random intercept
        structure.intercept = cleanGrouping;
      } else if (term === '0') {
        // Suppress intercept (rare)
        continue;
      } else {
        // Random slope
        const cleanTerm = stripBackticks(term);
        if (!structure.slopes[cleanTerm]) {
          structure.slopes[cleanTerm] = cleanGrouping;
        }
      }
    }
  }

  return structure;
}

/**
 * lme4 terms of one `(terms | grouping)`: an intercept unless `0` or `-1`,
 * the named numeric variables, one term per grouping of `a/b`, and one term
 * per column for `||`.
 */
function parseBar(termsList, grouping, correlated) {
  let intercept = true;
  const variables = [];
  for (const raw of termsList) {
    const term = raw.replace(/\s+/g, '');
    if (term === '1') intercept = true;
    else if (term === '0' || term === '-1') intercept = false;
    else if (/^-1/.test(term) || /^0/.test(term)) {
      intercept = false;
      const rest = term.replace(/^(-1|0)/, '');
      if (rest) variables.push(...rest.split('+').filter(Boolean).map(stripBackticks));
    } else {
      const name = stripBackticks(raw.trim());
      if (!/^`.*`$/.test(raw.trim()) && !/^[A-Za-z_.][\w.]*$/.test(name)) {
        throw new Error(
          `Random-effect term '${raw}' is not supported: name a numeric column (as in (x | g))`,
        );
      }
      variables.push(name);
    }
  }
  const names = [...(intercept ? ['(Intercept)'] : []), ...variables];
  if (names.length === 0) throw new Error(`Random-effects term (${termsList.join(' + ')} | ${grouping}) has no terms`);

  const parts = grouping.split('/').map((g) => g.trim());
  const groupings = parts.map((_, i) => parts.slice(0, i + 1).join(':'));
  const bars = [];
  for (const g of groupings) {
    const factors = g.split(':').map((f) => stripBackticks(f.trim()));
    if (factors.some((f) => !f)) throw new Error(`Grouping '${grouping}' is not supported`);
    if (correlated) bars.push({ grouping: factors.join(':'), factors, names });
    else for (const name of names) bars.push({ grouping: factors.join(':'), factors, names: [name] });
  }
  return bars;
}

/**
 * Apply formula to data to extract design matrix and response
 *
 * Like R's default `na.action = na.omit`, rows with a missing value (null,
 * undefined or NaN) in any variable the formula uses, or whose model-frame
 * value comes out NaN (e.g. `log(-1)`), are dropped before the design matrix
 * is built. `rowIndices` lists the original rows that were kept and `omitted`
 * the ones that were dropped.
 *
 * @param {string} formula - Formula string
 * @param {Array<Object>} data - Data array (or Arquero-like table)
 * @param {Object} options - Additional options
 * @param {boolean} [options.intercept=true] - Add an "(Intercept)" column
 * @param {boolean} [options.naOmit=true] - Drop incomplete rows (alias: omit_missing)
 * @param {boolean} [options.response=true] - Extract the response; false builds
 *   the predictor side only (e.g. for prediction on new data)
 * @param {boolean} [options.random=true] - Use the random-effect terms
 * @param {string[]} [options.naVariables] - Further columns that must be
 *   complete for a row to be kept (e.g. a weights column)
 * @returns {Object} {X, y, groups, randomEffects, columnNames, parsed, rows, rowIndices, omitted}
 */
export function applyFormula(formula, data, options = {}) {
  const parsed = parseFormula(formula, data);
  const { response: withResponse = true, random: withRandom = true } = options;
  const random = withRandom ? parsed.random : null;
  const allRows = normalize(data);

  let rows = allRows;
  let rowIndices = allRows.map((_, i) => i);
  const omitted = [];

  if (normalizeNaOmit(options)) {
    const variables = [
      ...formulaVariables(parsed, allRows, { withResponse, random }),
      ...(options.naVariables || []),
    ];
    const keptRows = [];
    const keptIndices = [];
    allRows.forEach((row, i) => {
      if (variables.every((v) => !isMissing(row[v]))) {
        keptRows.push(row);
        keptIndices.push(i);
      } else {
        omitted.push(i);
      }
    });

    // A complete row can still give NaN in the model frame (log(-1), sqrt(-1)
    // or an I() expression); R's na.omit drops those rows too.
    const yKept = withResponse ? extractResponse(parsed.response, keptRows) : null;
    const { X: XKept } = buildDesignMatrix(parsed.fixed, keptRows, { intercept: false });
    rows = [];
    rowIndices = [];
    keptRows.forEach((row, j) => {
      const bad = (yKept && Number.isNaN(yKept[j])) || XKept[j].some((v) => Number.isNaN(v));
      if (bad) {
        omitted.push(keptIndices[j]);
      } else {
        rows.push(row);
        rowIndices.push(keptIndices[j]);
      }
    });
    omitted.sort((a, b) => a - b);
  }

  // Extract response variable
  const y = withResponse ? extractResponse(parsed.response, rows) : null;

  // Build design matrix from fixed effects
  const { X, columnNames } = buildDesignMatrix(parsed.fixed, rows, options);

  // Extract grouping variables for random effects
  let groups = null;
  let randomEffectsData = null;

  if (random) {
    randomEffectsData = extractRandomEffects(random, rows, X);

    // For backward compatibility, also provide simple groups array
    if (random.intercept) {
      groups = rows.map(row => row[random.intercept]);
    }
  }

  return {
    X,
    y,
    groups,
    randomEffects: randomEffectsData,
    columnNames,
    parsed,
    rows,
    rowIndices,
    omitted
  };
}

/**
 * Names of the data columns a parsed formula reads
 */
function formulaVariables(parsed, rows, { withResponse = true, random = parsed.random } = {}) {
  const names = new Set();
  if (withResponse) names.add(parsed.response.variable);

  const present = (name) => rows.some((row) => row && name in row);
  const addTerm = (term) => {
    if (term.type === 'variable') names.add(term.name);
    else if (term.type === 'transform' || term.type === 'polynomial') names.add(term.variable);
    else if (term.type === 'interaction') term.terms.forEach(addTerm);
    else if (term.type === 'expression') {
      // Identifiers in I() may be function or constant names (Math, PI); only
      // those that are columns of the data count as variables.
      for (const v of term.variables) if (present(v)) names.add(v);
    }
  };
  parsed.fixed.forEach(addTerm);

  if (random) {
    for (const bar of random.bars || []) {
      bar.factors.forEach((f) => names.add(f));
      bar.names.forEach((v) => v !== '(Intercept)' && names.add(v));
    }
  }

  return [...names];
}

/**
 * Extract response variable with optional transformation
 */
function extractResponse(response, data) {
  const values = data.map(row => row[response.variable]);

  if (response.transform) {
    return applyTransform(values, response.transform);
  }

  return values;
}

/**
 * Build design matrix from fixed effects terms
 */
function buildDesignMatrix(terms, data, options = {}) {
  const { intercept = true } = options;

  const allColumns = [];
  const columnNames = [];

  if (intercept) {
    columnNames.push('(Intercept)');
    allColumns.push(Array(data.length).fill(1));
  }

  // Process each term and collect columns
  for (const term of terms) {
    const { columns, names } = processTerm(term, data);

    allColumns.push(...columns);
    columnNames.push(...names);
  }

  // Build design matrix: transpose columns to rows
  const X = data.map((_, i) =>
    allColumns.map(col => col[i])
  );

  return { X, columnNames };
}

/**
 * Process a single term to extract column(s)
 */
function processTerm(term, data) {
  if (term.type === 'variable') {
    return {
      columns: [data.map(row => row[term.name])],
      names: [term.name]
    };
  }

  if (term.type === 'transform') {
    const values = data.map(row => row[term.variable]);
    const transformed = applyTransform(values, term.transform);
    return {
      columns: [transformed],
      names: [`${term.transform}(${term.variable})`]
    };
  }

  if (term.type === 'expression') {
    // Evaluate expression for each row
    const values = data.map(row => evaluateExpression(term.expression, row));
    return {
      columns: [values],
      names: [`I(${term.expression})`]
    };
  }

  if (term.type === 'polynomial') {
    // Generate polynomial terms
    const baseValues = data.map(row => row[term.variable]);
    const columns = [];
    const names = [];

    for (let d = 1; d <= term.degree; d++) {
      columns.push(baseValues.map(v => Math.pow(v, d)));
      names.push(d === 1 ? term.variable : `${term.variable}^${d}`);
    }

    return { columns, names };
  }

  if (term.type === 'interaction') {
    // Compute interaction (element-wise product across all factors)
    const factorData = term.terms.map((t) => processTerm(t, data));

    const interaction = factorData[0].columns[0].map((v, i) =>
      factorData.slice(1).reduce((prod, fd) => prod * fd.columns[0][i], v)
    );

    return {
      columns: [interaction],
      names: [factorData.map((fd) => fd.names[0]).join(':')]
    };
  }

  return { columns: [[]], names: [] };
}

/**
 * Apply a transformation function
 */
function applyTransform(values, transform) {
  const transformFuncs = {
    log: Math.log,
    log10: Math.log10,
    log2: Math.log2,
    sqrt: Math.sqrt,
    exp: Math.exp,
    abs: Math.abs,
    sin: Math.sin,
    cos: Math.cos,
    tan: Math.tan
  };

  const func = transformFuncs[transform];
  if (!func) {
    throw new Error(`Unknown transformation: ${transform}`);
  }

  return values.map(func);
}

/**
 * Evaluate an expression for a given row
 */
function evaluateExpression(expr, row) {
  // Replace variables with their values
  let evalExpr = expr;

  for (const [key, value] of Object.entries(row)) {
    // Use word boundaries to avoid partial replacements
    const regex = new RegExp(`\\b${key}\\b`, 'g');
    evalExpr = evalExpr.replace(regex, value);
  }

  // Replace ^ with **
  evalExpr = evalExpr.replace(/\^/g, '**');

  // Evaluate safely (note: eval is generally unsafe, but we're in a controlled context)
  try {
    return Function('"use strict"; return (' + evalExpr + ')')();
  } catch (_e) {
    throw new Error(`Failed to evaluate expression: ${expr}`);
  }
}

/**
 * Extract random effects grouping variables
 */
function extractRandomEffects(random, data, _X) {
  const result = {};

  // lme4 terms: per-row grouping level and term values
  result.bars = (random.bars || []).map((bar) => ({
    group: bar.grouping,
    names: [...bar.names],
    groups: data.map((row) => bar.factors.length === 1
      ? row[bar.factors[0]]
      : bar.factors.some((f) => isMissing(row[f])) ? null : bar.factors.map((f) => row[f]).join(':')),
    columns: bar.names.map((name) =>
      data.map((row) => (name === '(Intercept)' ? 1 : row[name]))
    ),
  }));

  if (random.intercept) {
    result.intercept = data.map(row => row[random.intercept]);
  }

  if (Object.keys(random.slopes).length > 0) {
    result.slopes = {};

    for (const [variable, grouping] of Object.entries(random.slopes)) {
      result.slopes[variable] = {
        groups: data.map(row => row[grouping]),
        values: data.map(row => row[variable])
      };
    }
  }

  return result;
}
