import { describe, it, expect } from 'vitest';
import { cancor, CanCor } from '../src/mva/index.js';

function generateData() {
  const X = [];
  const Y = [];

  for (let i = 0; i < 12; i++) {
    const x1 = i;
    const x2 = Math.sin(i / 2) + i * 0.1;
    const x3 = Math.cos(i / 3);

    const y1 = 0.6 * x1 + 0.2 * x2 + 0.1 * x3;
    const y2 = -0.3 * x1 + 0.8 * x2 + 0.05 * x3;

    X.push([x1, x2, x3]);
    Y.push([y1, y2]);
  }

  return { X, Y };
}

describe('CanCor - functional API', () => {
  it('should compute canonical correlations for numeric matrices', () => {
    const { X, Y } = generateData();
    const model = cancor.fit(X, Y);

    expect(model.type).toBe('cancor');
    expect(model.correlations.length).toBe(2);
    expect(model.correlations[0]).toBeGreaterThan(0.99);
    expect(model.xScores.length).toBe(X.length);
    expect(model.yScores.length).toBe(Y.length);
  });

  it('should support declarative input with table data', () => {
    const rows = [];
    for (let i = 0; i < 10; i++) {
      const x1 = i * 0.5;
      const x2 = i - 1;
      const y1 = x1 * 0.8 + x2 * 0.2;
      const y2 = x1 * -0.2 + x2 * 0.9;
      rows.push({
        x1,
        x2,
        y1,
        y2
      });
    }

    const model = cancor.fit({
      data: rows,
      X: ['x1', 'x2'],
      Y: ['y1', 'y2']
    });

    expect(model.correlations[0]).toBeGreaterThan(0.99);
    expect(model.columnsX).toEqual(['x1', 'x2']);
    expect(model.columnsY).toEqual(['y1', 'y2']);
  });

  it('transform should reproduce fitted scores on training data', () => {
    const { X, Y } = generateData();
    const model = cancor.fit(X, Y);

    const transformed = cancor.transform(model, X, Y);

    expect(transformed.xScores[0].cc1).toBeCloseTo(model.xScores[0].cc1, 6);
    expect(transformed.yScores[5].cc1).toBeCloseTo(model.yScores[5].cc1, 6);
  });
});

describe('CanCor - estimator class', () => {
  it('should fit and provide summary', () => {
    const { X, Y } = generateData();
    const estimator = new CanCor();
    estimator.fit(X, Y);

    const summary = estimator.summary();
    expect(summary.nComponents).toBe(2);
    expect(summary.correlations[0]).toBeGreaterThan(0.99);
  });

  it('should transform X and Y using estimator methods', () => {
    const { X, Y } = generateData();
    const estimator = new CanCor();
    estimator.fit(X, Y);

    const xScores = estimator.transformX(X);
    const yScores = estimator.transformY(Y);

    expect(xScores.length).toBe(X.length);
    expect(yScores.length).toBe(Y.length);
    expect(xScores[0].cc1).toBeCloseTo(estimator.model.xScores[0].cc1, 6);
  });
});

describe('CanCor input forms', () => {
  const rows = Array.from({ length: 14 }, (_, i) => ({
    a: (i % 7) + Math.sin(i), b: ((i * 3) % 5) + Math.cos(i), c: Math.cos(2 * i), d: Math.sin(3 * i) + i / 7, g: 'xyz'[i % 3],
  }));

  it('transform takes the { data, X, Y } table fit takes, and transformY its Y columns', () => {
    const model = new CanCor().fit({ data: rows, X: ['a', 'b'], Y: ['c', 'd'] });
    const expected = model.transform(rows.map((r) => [r.a, r.b]), rows.map((r) => [r.c, r.d]));
    expect(model.transform({ data: rows, X: ['a', 'b'], Y: ['c', 'd'] })).toEqual(expected);
    expect(model.transformY({ data: rows, Y: ['c', 'd'] })).toEqual(expected.yScores);
    // Y columns given in another order are read by name
    const swapped = rows.map((r) => ({ ...r, c: r.d, d: r.c }));
    expect(model.transformY({ data: swapped, Y: ['d', 'c'] })).toEqual(expected.yScores);
  });
});

describe('CanCor restores a model saved as CCA by ds 0.18', () => {
  it('renames the cca1.. axes and predicts as the current model', () => {
    const X = [[1, 2], [2, 1], [3, 4], [4, 3], [5, 6], [6, 5]];
    const Y = [[1], [2], [2], [4], [5], [5]];
    const current = new CanCor().fit(X, Y);
    const saved = JSON.parse(JSON.stringify(current.toJSON()));
    const old = {
      ...saved,
      __class__: 'CCA',
      model: JSON.parse(JSON.stringify(saved.model)
        .replace(/"cc(\d)"/g, '"cca$1"').replace('"cancor"', '"cca"')),
    };
    const restored = CanCor.fromJSON(old);
    expect(restored.transformX(X)).toEqual(current.transformX(X));
  });
});
