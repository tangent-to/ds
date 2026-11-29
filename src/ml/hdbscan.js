/**
 * HDBSCAN (Hierarchical Density-Based Spatial Clustering of Applications with
 * Noise), following scikit-learn 1.3's `sklearn.cluster.HDBSCAN` step by step:
 *
 *  1. core distance of each point: distance to its `minSamples`-th nearest
 *     neighbour, the point itself counted as the first;
 *  2. mutual reachability distance max(core(a), core(b), d(a, b) / alpha);
 *  3. minimum spanning tree of the mutual reachability graph (Prim, dense);
 *  4. single-linkage tree from the MST edges sorted by weight (the same
 *     introsort NumPy's `argsort` uses, so tied edges come out in the same order);
 *  5. condensed tree: splits leaving fewer than `minClusterSize` points are
 *     points falling out of their cluster, at lambda = 1 / distance;
 *  6. cluster stability, then excess-of-mass ('eom') or 'leaf' selection,
 *     optionally merged up to `clusterSelectionEpsilon`;
 *  7. labels (-1 for noise; clusters numbered in condensed-tree order) and
 *     membership probabilities (lambda at which a point leaves, over its
 *     cluster's largest lambda).
 *
 * Everything is float64 and O(n²) in memory and time.
 */

import { toMatrix } from '../core/linalg.js';
import { prepareX } from '../core/table.js';

const METRICS = {
  euclidean(a, b) {
    let sum = 0;
    for (let k = 0; k < a.length; k++) {
      const d = a[k] - b[k];
      sum += d * d;
    }
    return Math.sqrt(sum);
  },
  manhattan(a, b) {
    let sum = 0;
    for (let k = 0; k < a.length; k++) sum += Math.abs(a[k] - b[k]);
    return sum;
  },
  chebyshev(a, b) {
    let max = 0;
    for (let k = 0; k < a.length; k++) max = Math.max(max, Math.abs(a[k] - b[k]));
    return max;
  },
};

/**
 * Distance metrics HDBSCAN accepts.
 * @internal
 */
export const HDBSCAN_METRICS = Object.keys(METRICS);

const DEFAULTS = {
  minClusterSize: 5,
  minSamples: null,
  metric: 'euclidean',
  alpha: 1.0,
  clusterSelectionMethod: 'eom',
  clusterSelectionEpsilon: 0.0,
  allowSingleCluster: false,
  maxClusterSize: null,
};

/**
 * Check HDBSCAN options and fill in defaults.
 * @param {Object} options - HDBSCAN options (see `fit`).
 * @returns {Object} The complete, validated options.
 * @internal
 */
export function resolveOptions(options = {}) {
  const o = { ...DEFAULTS };
  for (const key of Object.keys(DEFAULTS)) {
    if (options[key] !== undefined) o[key] = options[key];
  }
  if (!Number.isInteger(o.minClusterSize) || o.minClusterSize < 2) {
    throw new Error(`HDBSCAN: minClusterSize must be an integer >= 2, got ${o.minClusterSize}`);
  }
  if (o.minSamples !== null && (!Number.isInteger(o.minSamples) || o.minSamples < 1)) {
    throw new Error(`HDBSCAN: minSamples must be an integer >= 1 or null, got ${o.minSamples}`);
  }
  if (!METRICS[o.metric]) {
    throw new Error(`HDBSCAN: unknown metric '${o.metric}'. Available: ${HDBSCAN_METRICS.join(', ')}`);
  }
  if (!(o.alpha > 0) || !Number.isFinite(o.alpha)) {
    throw new Error(`HDBSCAN: alpha must be a positive number, got ${o.alpha}`);
  }
  if (o.clusterSelectionMethod !== 'eom' && o.clusterSelectionMethod !== 'leaf') {
    throw new Error(`HDBSCAN: clusterSelectionMethod must be 'eom' or 'leaf', got '${o.clusterSelectionMethod}'`);
  }
  if (!(o.clusterSelectionEpsilon >= 0) || !Number.isFinite(o.clusterSelectionEpsilon)) {
    throw new Error(`HDBSCAN: clusterSelectionEpsilon must be >= 0, got ${o.clusterSelectionEpsilon}`);
  }
  if (o.maxClusterSize !== null && (!Number.isInteger(o.maxClusterSize) || o.maxClusterSize < 1)) {
    throw new Error(`HDBSCAN: maxClusterSize must be a positive integer or null, got ${o.maxClusterSize}`);
  }
  o.allowSingleCluster = !!o.allowSingleCluster;
  return o;
}

/**
 * Turn the accepted inputs into an array of numeric rows.
 * @param {Array|Object} X - Rows, a Matrix, an array of records, or { data, columns }.
 * @returns {Array<ArrayLike<number>>} Numeric rows.
 * @internal
 */
export function toRows(X) {
  if (X && typeof X === 'object' && !Array.isArray(X) && (X.data || X.columns)) {
    return prepareX({
      columns: X.columns,
      data: X.data,
      omit_missing: X.omit_missing !== undefined ? X.omit_missing : true,
    }).X;
  }
  if (Array.isArray(X)) {
    if (X.length > 0 && X[0] && typeof X[0] === 'object' && !Array.isArray(X[0]) && !ArrayBuffer.isView(X[0])) {
      return prepareX({ data: X }).X;
    }
    return X.map((row) => (Array.isArray(row) || ArrayBuffer.isView(row) ? row : [row]));
  }
  const mat = toMatrix(X);
  const rows = [];
  for (let i = 0; i < mat.rows; i++) {
    const row = new Float64Array(mat.columns);
    for (let j = 0; j < mat.columns; j++) row[j] = mat.get(i, j);
    rows.push(row);
  }
  return rows;
}

function minOf(values) {
  let m = Infinity;
  for (const v of values) if (v < m) m = v;
  return m;
}

function maxOf(values) {
  let m = -Infinity;
  for (const v of values) if (v > m) m = v;
  return m;
}

// --- 1-3. core distances, mutual reachability, Prim's MST -------------------

function pairwiseDistances(rows, metric) {
  const n = rows.length;
  const dist = METRICS[metric];
  const D = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const d = dist(rows[i], rows[j]);
      D[i * n + j] = d;
      D[j * n + i] = d;
    }
  }
  return D;
}

function coreDistancesFrom(D, n, minSamples) {
  const core = new Float64Array(n);
  const row = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    row.set(D.subarray(i * n, (i + 1) * n));
    row.sort();
    core[i] = row[minSamples - 1];
  }
  return core;
}

// sklearn's mst_from_data_matrix: Prim's algorithm that keeps, for each point
// outside the tree, its best reachability so far and the tree point it came
// from. Ties keep the earlier source.
function primMST(D, n, core, alpha) {
  const inTree = new Uint8Array(n);
  const minReach = new Float64Array(n).fill(Infinity);
  const sources = new Int32Array(n).fill(1);
  const from = new Int32Array(n - 1);
  const to = new Int32Array(n - 1);
  const weight = new Float64Array(n - 1);
  let current = 0;
  for (let i = 0; i < n - 1; i++) {
    inTree[current] = 1;
    const currentCore = core[current];
    let newReach = Number.MAX_VALUE;
    let source = 0;
    let newNode = 0;
    for (let j = 0; j < n; j++) {
      if (inTree[j]) continue;
      const nextMin = minReach[j];
      const nextSource = sources[j];
      const pair = D[current * n + j] / alpha;
      const mrd = Math.max(currentCore, core[j], pair);
      if (mrd > nextMin) {
        if (nextMin < newReach) {
          newReach = nextMin;
          source = nextSource;
          newNode = j;
        }
        continue;
      }
      if (mrd < nextMin) {
        minReach[j] = mrd;
        sources[j] = current;
        if (mrd < newReach) {
          newReach = mrd;
          source = current;
          newNode = j;
        }
      } else if (nextMin < newReach) {
        newReach = nextMin;
        source = nextSource;
        newNode = j;
      }
    }
    from[i] = source;
    to[i] = newNode;
    weight[i] = newReach;
    current = newNode;
  }
  return { from, to, weight };
}

// --- 4. single-linkage tree -------------------------------------------------

function msb(n) {
  let depth = 0;
  while ((n >>= 1)) depth++;
  return depth;
}

function heapArgsort(v, idx, start, count) {
  // 1-based heap over idx[start .. start + count - 1], as NumPy's aheapsort.
  const a = (k) => idx[start + k - 1];
  const set = (k, value) => { idx[start + k - 1] = value; };
  let n = count;
  for (let l = n >> 1; l > 0; --l) {
    const tmp = a(l);
    let i = l;
    for (let j = l << 1; j <= n;) {
      if (j < n && v[a(j)] < v[a(j + 1)]) j += 1;
      if (v[tmp] < v[a(j)]) {
        set(i, a(j));
        i = j;
        j += j;
      } else break;
    }
    set(i, tmp);
  }
  for (; n > 1;) {
    const tmp = a(n);
    set(n, a(1));
    n -= 1;
    let i = 1;
    for (let j = 2; j <= n;) {
      if (j < n && v[a(j)] < v[a(j + 1)]) j++;
      if (v[tmp] < v[a(j)]) {
        set(i, a(j));
        i = j;
        j += j;
      } else break;
    }
    set(i, tmp);
  }
}

/**
 * Indices that sort `v` ascending, in the order NumPy's default
 * `np.argsort` (introsort, kind='quicksort') gives, ties included.
 * @param {ArrayLike<number>} v - Values (no NaN).
 * @returns {Int32Array} Sorting permutation.
 * @internal
 */
export function argsortLikeNumpy(v) {
  const num = v.length;
  const idx = new Int32Array(num);
  for (let i = 0; i < num; i++) idx[i] = i;
  if (num < 2) return idx;
  const swap = (p, q) => { const t = idx[p]; idx[p] = idx[q]; idx[q] = t; };
  const stack = [];
  const depths = [];
  let pl = 0;
  let pr = num - 1;
  let cdepth = msb(num) * 2;
  for (;;) {
    if (cdepth < 0) {
      heapArgsort(v, idx, pl, pr - pl + 1);
    } else {
      while (pr - pl > 15) {
        const pm = pl + ((pr - pl) >> 1);
        if (v[idx[pm]] < v[idx[pl]]) swap(pm, pl);
        if (v[idx[pr]] < v[idx[pm]]) swap(pr, pm);
        if (v[idx[pm]] < v[idx[pl]]) swap(pm, pl);
        const vp = v[idx[pm]];
        let pi = pl;
        let pj = pr - 1;
        swap(pm, pj);
        for (;;) {
          do ++pi; while (v[idx[pi]] < vp);
          do --pj; while (vp < v[idx[pj]]);
          if (pi >= pj) break;
          swap(pi, pj);
        }
        swap(pi, pr - 1);
        if (pi - pl < pr - pi) {
          stack.push(pi + 1, pr);
          pr = pi - 1;
        } else {
          stack.push(pl, pi - 1);
          pl = pi + 1;
        }
        depths.push(--cdepth);
      }
      for (let pi = pl + 1; pi <= pr; ++pi) {
        const vi = idx[pi];
        const vp = v[vi];
        let pj = pi;
        while (pj > pl && vp < v[idx[pj - 1]]) {
          idx[pj] = idx[pj - 1];
          pj--;
        }
        idx[pj] = vi;
      }
    }
    if (stack.length === 0) break;
    pr = stack.pop();
    pl = stack.pop();
    cdepth = depths.pop();
  }
  return idx;
}

function singleLinkage(mst, n) {
  const order = argsortLikeNumpy(mst.weight);
  const parent = new Int32Array(2 * n - 1).fill(-1);
  const size = new Int32Array(2 * n - 1);
  size.fill(1, 0, n);
  let nextLabel = n;
  const find = (x) => {
    let root = x;
    while (parent[root] !== -1) root = parent[root];
    while (x !== root && parent[x] !== root) {
      const up = parent[x];
      parent[x] = root;
      x = up;
    }
    return root;
  };
  const left = new Int32Array(n - 1);
  const right = new Int32Array(n - 1);
  const value = new Float64Array(n - 1);
  const count = new Int32Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    const e = order[i];
    const a = find(mst.from[e]);
    const b = find(mst.to[e]);
    left[i] = a;
    right[i] = b;
    value[i] = mst.weight[e];
    count[i] = size[a] + size[b];
    parent[a] = nextLabel;
    parent[b] = nextLabel;
    size[nextLabel] = size[a] + size[b];
    nextLabel++;
  }
  return { left, right, value, count };
}

// --- 5. condensed tree ------------------------------------------------------

function bfsHierarchy(h, n, root) {
  const result = [];
  let queue = [root];
  while (queue.length) {
    for (const x of queue) result.push(x);
    const next = [];
    for (const x of queue) {
      if (x >= n) next.push(h.left[x - n], h.right[x - n]);
    }
    queue = next;
  }
  return result;
}

function condenseTree(h, n, minClusterSize) {
  const root = 2 * (n - 1);
  const relabel = new Int32Array(root + 1);
  relabel[root] = n;
  let nextLabel = n + 1;
  const ignore = new Uint8Array(root + 1);
  const parent = [];
  const child = [];
  const lambda = [];
  const childSize = [];
  const push = (p, c, l, s) => { parent.push(p); child.push(c); lambda.push(l); childSize.push(s); };
  const dropOut = (p, sub, l) => {
    for (const node of bfsHierarchy(h, n, sub)) {
      if (node < n) push(p, node, l, 1);
      ignore[node] = 1;
    }
  };
  for (const node of bfsHierarchy(h, n, root)) {
    if (ignore[node] || node < n) continue;
    const k = node - n;
    const left = h.left[k];
    const right = h.right[k];
    const distance = h.value[k];
    const l = distance > 0 ? 1 / distance : Infinity;
    const leftCount = left >= n ? h.count[left - n] : 1;
    const rightCount = right >= n ? h.count[right - n] : 1;
    const p = relabel[node];
    if (leftCount >= minClusterSize && rightCount >= minClusterSize) {
      relabel[left] = nextLabel++;
      push(p, relabel[left], l, leftCount);
      relabel[right] = nextLabel++;
      push(p, relabel[right], l, rightCount);
    } else if (leftCount < minClusterSize && rightCount < minClusterSize) {
      dropOut(p, left, l);
      dropOut(p, right, l);
    } else if (leftCount < minClusterSize) {
      relabel[right] = p;
      dropOut(p, left, l);
    } else {
      relabel[left] = p;
      dropOut(p, right, l);
    }
  }
  return { parent, child, lambda, childSize };
}

// --- 6. stability and cluster selection -------------------------------------

function computeStability(ct) {
  const rows = ct.parent.length;
  let largestChild = -Infinity;
  let smallest = Infinity;
  let largest = -Infinity;
  for (let r = 0; r < rows; r++) {
    largestChild = Math.max(largestChild, ct.child[r]);
    smallest = Math.min(smallest, ct.parent[r]);
    largest = Math.max(largest, ct.parent[r]);
  }
  largestChild = Math.max(largestChild, smallest);
  const births = new Float64Array(largestChild + 1).fill(NaN);
  for (let r = 0; r < rows; r++) births[ct.child[r]] = ct.lambda[r];
  births[smallest] = 0;
  const result = new Float64Array(largest - smallest + 1);
  for (let r = 0; r < rows; r++) {
    const p = ct.parent[r];
    result[p - smallest] += (ct.lambda[r] - births[p]) * ct.childSize[r];
  }
  const stability = new Map();
  for (let k = 0; k < result.length; k++) stability.set(k + smallest, result[k]);
  return stability;
}

function clusterTreeOf(ct) {
  const tree = [];
  for (let r = 0; r < ct.parent.length; r++) {
    if (ct.childSize[r] > 1) {
      tree.push({ parent: ct.parent[r], child: ct.child[r], lambda: ct.lambda[r], size: ct.childSize[r] });
    }
  }
  return tree;
}

function bfsClusterTree(tree, root) {
  const result = [];
  let queue = [root];
  while (queue.length) {
    result.push(...queue);
    const inQueue = new Set(queue);
    queue = tree.filter((e) => inQueue.has(e.parent)).map((e) => e.child);
  }
  return result;
}

function clusterTreeLeaves(tree) {
  if (tree.length === 0) return [];
  const leavesUnder = (node) => {
    const children = tree.filter((e) => e.parent === node).map((e) => e.child);
    return children.length === 0 ? [node] : children.flatMap(leavesUnder);
  };
  return leavesUnder(minOf(tree.map((e) => e.parent)));
}

function traverseUpwards(tree, epsilon, leaf, allowSingleCluster) {
  const root = minOf(tree.map((e) => e.parent));
  const parent = tree.find((e) => e.child === leaf).parent;
  if (parent === root) return allowSingleCluster ? parent : leaf;
  const parentEps = 1 / tree.find((e) => e.child === parent).lambda;
  if (parentEps > epsilon) return parent;
  return traverseUpwards(tree, epsilon, parent, allowSingleCluster);
}

function epsilonSearch(leaves, tree, epsilon, allowSingleCluster) {
  const selected = new Set();
  const processed = new Set();
  for (const leaf of leaves) {
    const eps = 1 / tree.find((e) => e.child === leaf).lambda;
    if (eps < epsilon) {
      if (!processed.has(leaf)) {
        const epsilonChild = traverseUpwards(tree, epsilon, leaf, allowSingleCluster);
        selected.add(epsilonChild);
        for (const sub of bfsClusterTree(tree, epsilonChild)) {
          if (sub !== epsilonChild) processed.add(sub);
        }
      }
    } else {
      selected.add(leaf);
    }
  }
  return selected;
}

function selectClusters(ct, stabilityIn, o, n) {
  const stability = new Map(stabilityIn);
  const ids = [...stability.keys()].sort((a, b) => b - a);
  const nodeList = o.allowSingleCluster ? ids : ids.slice(0, -1);
  const tree = clusterTreeOf(ct);
  const isCluster = new Map(nodeList.map((c) => [c, true]));
  const maxClusterSize = o.maxClusterSize ?? n + 1;
  const sizes = new Map(tree.map((e) => [e.child, e.size]));
  if (o.allowSingleCluster) {
    const root = nodeList[nodeList.length - 1];
    sizes.set(root, tree.filter((e) => e.parent === root).reduce((s, e) => s + e.size, 0));
  }
  const keep = (selected) => {
    for (const c of isCluster.keys()) isCluster.set(c, selected.has(c));
  };

  if (o.clusterSelectionMethod === 'eom') {
    for (const node of nodeList) {
      let subtree = 0;
      for (const e of tree) if (e.parent === node) subtree += stability.get(e.child);
      if (subtree > stability.get(node) || sizes.get(node) > maxClusterSize) {
        isCluster.set(node, false);
        stability.set(node, subtree);
      } else {
        for (const sub of bfsClusterTree(tree, node)) if (sub !== node) isCluster.set(sub, false);
      }
    }
    if (o.clusterSelectionEpsilon !== 0 && tree.length > 0) {
      const eom = [...isCluster.keys()].filter((c) => isCluster.get(c));
      let selected = new Set();
      if (eom.length === 1 && eom[0] === minOf(tree.map((e) => e.parent))) {
        if (o.allowSingleCluster) selected = new Set(eom);
      } else {
        selected = epsilonSearch(eom, tree, o.clusterSelectionEpsilon, o.allowSingleCluster);
      }
      keep(selected);
    }
  } else {
    const leaves = clusterTreeLeaves(tree);
    if (leaves.length === 0) {
      for (const c of isCluster.keys()) isCluster.set(c, false);
      isCluster.set(minOf(ct.parent), true);
    }
    keep(o.clusterSelectionEpsilon !== 0
      ? epsilonSearch(leaves, tree, o.clusterSelectionEpsilon, o.allowSingleCluster)
      : new Set(leaves));
  }
  return [...isCluster.keys()].filter((c) => isCluster.get(c)).sort((a, b) => a - b);
}

// --- 7. labels and probabilities --------------------------------------------

// sklearn's TreeUnionFind: union by rank, path compression on find.
function treeUnionFind(size) {
  const up = new Int32Array(size);
  const rank = new Int32Array(size);
  for (let i = 0; i < size; i++) up[i] = i;
  const find = (x) => {
    let root = x;
    while (up[root] !== root) root = up[root];
    while (up[x] !== root) {
      const next = up[x];
      up[x] = root;
      x = next;
    }
    return root;
  };
  const union = (x, y) => {
    const xr = find(x);
    const yr = find(y);
    if (rank[xr] < rank[yr]) up[xr] = yr;
    else if (rank[xr] > rank[yr]) up[yr] = xr;
    else {
      up[yr] = xr;
      rank[xr] += 1;
    }
  };
  return { find, union };
}

function labelPoints(ct, clusters, o) {
  const rows = ct.parent.length;
  const root = minOf(ct.parent);
  const selected = new Set(clusters);
  const labelOf = new Map(clusters.map((c, i) => [c, i]));
  const uf = treeUnionFind(maxOf(ct.parent) + 1);
  const pointLambda = new Float64Array(root);
  let rootMaxLambda = -Infinity;
  for (let r = 0; r < rows; r++) {
    if (!selected.has(ct.child[r])) uf.union(ct.parent[r], ct.child[r]);
    if (ct.child[r] < root) pointLambda[ct.child[r]] = ct.lambda[r];
    if (ct.parent[r] === root) rootMaxLambda = Math.max(rootMaxLambda, ct.lambda[r]);
  }
  const lookup = (cluster) => {
    if (!labelOf.has(cluster)) {
      throw new Error(`HDBSCAN: internal error, cluster ${cluster} has no label`);
    }
    return labelOf.get(cluster);
  };
  const labels = new Array(root);
  for (let i = 0; i < root; i++) {
    const cluster = uf.find(i);
    let label = -1;
    if (cluster !== root) {
      label = lookup(cluster);
    } else if (clusters.length === 1 && o.allowSingleCluster) {
      const threshold = o.clusterSelectionEpsilon !== 0 ? 1 / o.clusterSelectionEpsilon : rootMaxLambda;
      if (pointLambda[i] >= threshold) label = lookup(cluster);
    }
    labels[i] = label;
  }
  return labels;
}

// sklearn's max_lambdas: the largest lambda over each run of consecutive rows
// sharing a parent, the last run winning. Lambdas grow down the tree, so the
// last run of a cluster's rows holds its largest lambda.
function maxLambdas(ct) {
  const rows = ct.parent.length;
  const deaths = new Float64Array(maxOf(ct.parent) + 1);
  let currentParent = ct.parent[0];
  let maxLambda = ct.lambda[0];
  for (let r = 1; r < rows; r++) {
    if (ct.parent[r] === currentParent) {
      maxLambda = Math.max(maxLambda, ct.lambda[r]);
    } else {
      deaths[currentParent] = maxLambda;
      currentParent = ct.parent[r];
      maxLambda = ct.lambda[r];
    }
  }
  deaths[currentParent] = maxLambda;
  return deaths;
}

function membershipProbabilities(ct, clusters, labels) {
  const probabilities = new Array(labels.length).fill(0);
  const deaths = maxLambdas(ct);
  const root = minOf(ct.parent);
  for (let r = 0; r < ct.parent.length; r++) {
    const point = ct.child[r];
    if (point >= root || labels[point] === -1) continue;
    const maxLambda = deaths[clusters[labels[point]]];
    const l = ct.lambda[r];
    probabilities[point] = maxLambda === 0 || l === Infinity ? 1 : Math.min(l, maxLambda) / maxLambda;
  }
  return probabilities;
}

/**
 * Fit HDBSCAN.
 * @param {Array<Array<number>>|Object} X - Numeric rows (n samples × p features), a Matrix,
 *   an array of records, or a declarative `{ data, columns, omit_missing }` object.
 * @param {Object} [options] - HDBSCAN options.
 * @param {number} [options.minClusterSize=5] - Smallest group counted as a cluster.
 * @param {number|null} [options.minSamples=null] - Neighbours (the point included) defining the
 *   core distance; null means `minClusterSize`.
 * @param {string} [options.metric='euclidean'] - 'euclidean', 'manhattan' or 'chebyshev'.
 * @param {number} [options.alpha=1] - Distances are divided by alpha in the mutual reachability.
 * @param {string} [options.clusterSelectionMethod='eom'] - 'eom' (excess of mass) or 'leaf'.
 * @param {number} [options.clusterSelectionEpsilon=0] - Clusters split below this distance are merged.
 * @param {boolean} [options.allowSingleCluster=false] - Whether the root may be the only cluster.
 * @param {number|null} [options.maxClusterSize=null] - Largest cluster 'eom' may select (null: no limit).
 * @returns {Object} `{ labels, probabilities, nClusters, nNoise, coreDistances, singleLinkageTree,
 *   condensedTree, stabilities, selectedClusters }`.
 */
export function fit(X, options = {}) {
  const o = resolveOptions(options);
  const rows = toRows(X);
  const n = rows.length;
  if (n < 2) throw new Error('HDBSCAN: needs at least 2 samples');
  const p = rows[0].length;
  for (const row of rows) {
    if (row.length !== p) throw new Error('HDBSCAN: all rows must have the same length');
    for (let k = 0; k < p; k++) {
      if (typeof row[k] !== 'number' || !Number.isFinite(row[k])) {
        throw new Error('HDBSCAN: data must be finite numbers');
      }
    }
  }
  const minSamples = o.minSamples ?? o.minClusterSize;
  if (minSamples > n) {
    throw new Error(`HDBSCAN: minSamples (${minSamples}) must be at most the number of samples (${n})`);
  }

  const D = pairwiseDistances(rows, o.metric);
  const core = coreDistancesFrom(D, n, minSamples);
  const mst = primMST(D, n, core, o.alpha);
  const slt = singleLinkage(mst, n);
  const ct = condenseTree(slt, n, o.minClusterSize);
  const stability = computeStability(ct);
  const clusters = selectClusters(ct, stability, o, n);
  const labels = labelPoints(ct, clusters, o);
  const probabilities = membershipProbabilities(ct, clusters, labels);

  const singleLinkageTree = Array.from(slt.left, (left, i) => ({
    left,
    right: slt.right[i],
    distance: slt.value[i],
    size: slt.count[i],
  }));
  const condensedTree = ct.parent.map((parent, r) => ({
    parent,
    child: ct.child[r],
    lambdaVal: ct.lambda[r],
    childSize: ct.childSize[r],
  }));
  return {
    labels,
    probabilities,
    nClusters: clusters.length,
    nNoise: labels.filter((l) => l === -1).length,
    minSamples,
    coreDistances: Array.from(core),
    singleLinkageTree,
    condensedTree,
    selectedClusters: clusters,
    stabilities: clusters.map((node, clusterId) => ({ clusterId, node, stability: stability.get(node) })),
  };
}

/**
 * Fit HDBSCAN and return the labels only.
 * @param {Array<Array<number>>|Object} X - Data, as for `fit`.
 * @param {Object} [options] - HDBSCAN options, as for `fit`.
 * @returns {Array<number>} Cluster labels, -1 for noise.
 */
export function fitPredict(X, options = {}) {
  return fit(X, options).labels;
}
