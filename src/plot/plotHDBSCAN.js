/**
 * HDBSCAN visualization helpers: condensed tree, single-linkage dendrogram,
 * membership probabilities and cluster stability. Each takes a fitted
 * `ml.HDBSCAN` estimator (or the object returned by `ml.hdbscan.fit`).
 */

import { attachShow, attachTreeShow } from './show.js';

function requireFitted(model, fields, caller) {
  for (const field of fields) {
    if (!model || !Array.isArray(model[field])) {
      throw new Error(`${caller} requires a fitted HDBSCAN model (missing ${field})`);
    }
  }
}

/**
 * Lay out the condensed tree: one box per cluster, from the lambda at which it
 * appears to the largest lambda at which one of its points leaves, as wide as
 * the cluster is large; children sit side by side under their parent.
 * @param {Object} model - Fitted HDBSCAN model.
 * @returns {{ clusters: Array<Object>, splits: Array<Object> }} Boxes and split lines.
 */
function condensedTreeLayout(model) {
  const rows = model.condensedTree;
  const nSamples = model.labels.length;
  const root = rows.reduce((m, r) => Math.min(m, r.parent), Infinity);
  const info = new Map();
  const node = (id) => {
    if (!info.has(id)) info.set(id, { id, birth: 0, death: 0, size: 0, children: [] });
    return info.get(id);
  };
  node(root).size = nSamples;
  for (const r of rows) {
    const parent = node(r.parent);
    if (r.lambdaVal > parent.death) parent.death = r.lambdaVal;
    if (r.childSize > 1) {
      const child = node(r.child);
      child.birth = r.lambdaVal;
      child.size = r.childSize;
      parent.children.push(r.child);
    }
  }
  // Lambda is infinite where points coincide; draw those at the largest finite lambda.
  let finiteMax = 0;
  for (const c of info.values()) {
    for (const v of [c.birth, c.death]) if (Number.isFinite(v) && v > finiteMax) finiteMax = v;
  }
  const cap = finiteMax > 0 ? finiteMax * 1.05 : 1;
  const clip = (v) => (Number.isFinite(v) ? v : cap);

  const selected = new Map((model.stabilities || []).map((s) => [s.node, s]));
  const clusters = [];
  const splits = [];
  const place = (id, x0) => {
    const c = info.get(id);
    const center = x0 + c.size / 2;
    const childWidth = c.children.reduce((s, k) => s + info.get(k).size, 0);
    let cursor = center - childWidth / 2;
    const centers = [];
    for (const k of c.children) {
      centers.push(place(k, cursor));
      cursor += info.get(k).size;
    }
    if (centers.length > 1) {
      const y = clip(info.get(c.children[0]).birth);
      splits.push({ parent: id, x1: Math.min(...centers), x2: Math.max(...centers), y1: y, y2: y });
    }
    const s = selected.get(id);
    clusters.push({
      node: id,
      x1: center - c.size / 2,
      x2: center + c.size / 2,
      x: center,
      y1: clip(c.birth),
      y2: clip(c.death),
      birth: c.birth,
      death: c.death,
      size: c.size,
      selected: s ? 'selected' : 'not selected',
      cluster: s ? String(s.clusterId) : null,
      stability: s ? s.stability : null,
      label: s ? `cluster ${s.clusterId}` : `node ${id}`,
    });
    return center;
  };
  place(root, 0);
  return { clusters, splits };
}

/**
 * Condensed cluster tree as an Observable Plot specification: a box per
 * cluster spanning the lambda (1 / distance) range over which it exists, as
 * wide as its size at birth, with the selected clusters highlighted.
 * @param {Object} model - Fitted HDBSCAN model (or result of `ml.hdbscan.fit`).
 * @param {Object} [options] - Visualization options.
 * @param {number} [options.width=800] - Plot width.
 * @param {number} [options.height=600] - Plot height.
 * @param {boolean} [options.showStability=true] - Label the selected clusters with their stability.
 * @returns {Object} Plot specification; `.show(Plot)` renders it.
 */
export function plotCondensedTree(model, {
  width = 800,
  height = 600,
  showStability = true
} = {}) {
  requireFitted(model, ['condensedTree', 'labels'], 'plotCondensedTree');
  const { clusters, splits } = condensedTreeLayout(model);
  const marks = [
    {
      type: 'rect',
      data: 'clusters',
      x1: 'x1',
      x2: 'x2',
      y1: 'y1',
      y2: 'y2',
      fill: 'selected',
      stroke: 'white',
      tip: true
    },
    { type: 'link', data: 'splits', x1: 'x1', x2: 'x2', y1: 'y1', y2: 'y2', stroke: 'currentColor' }
  ];
  if (showStability) {
    marks.push({
      type: 'text',
      data: 'selectedClusters',
      x: 'x',
      y: 'y1',
      text: 'text',
      dy: -6
    });
  }
  return attachShow({
    type: 'condensedTree',
    width,
    height,
    data: {
      clusters,
      splits,
      selectedClusters: clusters
        .filter((c) => c.cluster !== null)
        .map((c) => ({ ...c, text: `${c.cluster}: ${formatStability(c.stability)}` })),
      condensedTree: model.condensedTree
    },
    axes: {
      x: { label: 'points', axis: null },
      y: { label: 'λ = 1 / distance', reverse: true, grid: true }
    },
    legend: {
      color: { label: 'Cluster', domain: ['selected', 'not selected'] }
    },
    marks
  });
}

function formatStability(value) {
  return Number.isFinite(value) ? value.toPrecision(3) : String(value);
}

/**
 * Single-linkage tree of the mutual reachability distances, as a dendrogram
 * specification for the dendrogram renderers (same shape as `plotHCA`).
 * @param {Object} model - Fitted HDBSCAN model (or result of `ml.hdbscan.fit`).
 * @param {Object} [options] - Visualization options.
 * @param {number} [options.width=640] - Plot width.
 * @param {number} [options.height=400] - Plot height.
 * @param {string} [options.orientation='vertical'] - 'vertical' or 'horizontal'.
 * @returns {Object} Dendrogram specification; `.show(renderer)` renders it.
 */
export function plotHDBSCANDendrogram(model, {
  width = 640,
  height = 400,
  orientation = 'vertical'
} = {}) {
  requireFitted(model, ['singleLinkageTree'], 'plotHDBSCANDendrogram');
  const linkage = model.singleLinkageTree;
  const n = linkage.length + 1;
  const nodes = Array.from({ length: n }, (_, i) => ({
    id: i,
    height: 0,
    isLeaf: true,
    children: null,
    size: 1
  }));
  const members = (id) => (id < n ? [id] : merged[id - n]);
  const merged = [];
  const merges = linkage.map((row, i) => {
    const cluster1 = members(row.left).slice();
    const cluster2 = members(row.right).slice();
    merged.push([...cluster1, ...cluster2]);
    return {
      id: n + i,
      cluster1,
      cluster2,
      height: row.distance,
      size: row.size,
      children: [row.left, row.right]
    };
  });

  return attachTreeShow({
    type: 'dendrogram',
    data: { nodes, merges },
    config: {
      width,
      height,
      linkage: 'hdbscan',
      orientation
    }
  });
}

/**
 * Cluster membership: a scatter of the first two coordinates coloured by
 * cluster, opacity the membership probability; without data, a bar per point.
 * @param {Object} model - Fitted HDBSCAN model (or result of `ml.hdbscan.fit`).
 * @param {Array<Array<number>>|Array<Object>} [data] - Data the model was fitted on (rows or records).
 * @param {Object} [options] - Visualization options.
 * @param {number} [options.width=720] - Plot width.
 * @param {number} [options.height=480] - Plot height.
 * @param {boolean} [options.showNoise=true] - Show noise points.
 * @param {Array<string>} [options.columns=['x', 'y']] - Record fields to plot.
 * @returns {Object} Plot specification; `.show(Plot)` renders it.
 */
export function plotClusterMembership(model, data = null, {
  width = 720,
  height = 480,
  showNoise = true,
  columns = ['x', 'y']
} = {}) {
  requireFitted(model, ['labels', 'probabilities'], 'plotClusterMembership');
  const { labels, probabilities } = model;

  const values = labels.map((label, idx) => {
    const row = {
      index: idx,
      cluster: label === -1 ? 'noise' : String(label),
      probability: probabilities[idx],
      isNoise: label === -1
    };
    const point = data ? data[idx] : null;
    if (point && (Array.isArray(point) || ArrayBuffer.isView(point))) {
      row.x = point[0];
      row.y = point[1];
    } else if (point && typeof point === 'object') {
      row.x = point[columns[0]] ?? point.x;
      row.y = point[columns[1]] ?? point.y;
    }
    return row;
  });

  const filteredValues = showNoise ? values : values.filter(v => !v.isNoise);
  const hasCoordinates = filteredValues.length > 0 && filteredValues[0].x !== undefined;
  const marks = [hasCoordinates
    ? { type: 'dot', data: 'values', x: 'x', y: 'y', fill: 'cluster', fillOpacity: 'probability', r: 4, tip: true }
    : { type: 'barX', data: 'values', x: 'probability', y: 'index', fill: 'cluster', tip: true }];

  return attachShow({
    type: 'clusterMembership',
    width,
    height,
    data: {
      values: filteredValues
    },
    axes: hasCoordinates
      ? { x: { label: columns[0] || 'x', grid: true }, y: { label: columns[1] || 'y', grid: true } }
      : { x: { label: 'probability', grid: true }, y: { label: 'point' } },
    legend: {
      color: {
        label: 'Cluster',
        domain: [...new Set(filteredValues.map(v => v.cluster))]
      }
    },
    marks
  });
}

/**
 * Stability of each selected cluster, as bars.
 * @param {Object} model - Fitted HDBSCAN model (or result of `ml.hdbscan.fit`).
 * @param {Object} [options] - Visualization options.
 * @param {number} [options.width=600] - Plot width.
 * @param {number} [options.height=400] - Plot height.
 * @returns {Object} Plot specification; `.show(Plot)` renders it.
 */
export function plotClusterStability(model, {
  width = 600,
  height = 400
} = {}) {
  requireFitted(model, ['stabilities', 'labels'], 'plotClusterStability');
  const clusterSizes = {};
  model.labels.forEach(label => {
    if (label !== -1) {
      clusterSizes[label] = (clusterSizes[label] || 0) + 1;
    }
  });

  const values = model.stabilities.map(s => ({
    cluster: String(s.clusterId),
    stability: s.stability,
    size: clusterSizes[s.clusterId] || 0
  }));

  return attachShow({
    type: 'clusterStability',
    width,
    height,
    data: {
      values
    },
    axes: {
      x: { label: 'Cluster' },
      y: { label: 'Stability', grid: true }
    },
    marks: [
      {
        type: 'barY',
        data: 'values',
        x: 'cluster',
        y: 'stability',
        fill: 'steelblue',
        tip: true
      }
    ]
  });
}

/**
 * Membership, condensed tree and stability plots of one model together.
 * @param {Object} model - Fitted HDBSCAN model.
 * @param {Array<Array<number>>|Array<Object>} [data] - Data the model was fitted on.
 * @param {Object} [options] - Options passed to each plot.
 * @returns {Object} `{ type: 'hdbscanDashboard', plots: { membership, condensedTree, stability } }`.
 */
export function plotHDBSCANDashboard(model, data, options = {}) {
  return {
    type: 'hdbscanDashboard',
    plots: {
      membership: plotClusterMembership(model, data, options),
      condensedTree: plotCondensedTree(model, options),
      stability: plotClusterStability(model, options)
    }
  };
}

/**
 * HDBSCAN's default plot: the condensed tree (see `plotCondensedTree`).
 * @param {Object} model - Fitted HDBSCAN model.
 * @param {Object} [options] - Options for `plotCondensedTree`.
 * @returns {Object} Plot specification; `.show(Plot)` renders it.
 */
export function plotHDBSCAN(model, options = {}) {
  return plotCondensedTree(model, options);
}

export default plotHDBSCAN;
