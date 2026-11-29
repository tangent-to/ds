import { describe, expect, it } from 'vitest';
import {
  filter,
  getColumns,
  LabelEncoder,
  normalize,
  OneHotEncoder,
  prepareXY,
  sortedLabels,
  select,
  toColumns,
  toMatrix,
  toVector,
} from '../src/core/table.js';

describe('table', () => {
  const sampleData = [
    { x: 1, y: 2, group: 'A' },
    { x: 2, y: 4, group: 'B' },
    { x: 3, y: 6, group: 'A' },
  ];

  describe('LabelEncoder (prepareXY\'s): classes in sorted order, as scikit-learn\'s classes_', () => {
    it('sorts numbers by value, booleans false first, strings by code point; drops missing values', () => {
      expect(sortedLabels([10, 2, 1, 2, NaN])).toEqual([1, 2, 10]);
      expect(sortedLabels([true, false, null])).toEqual([false, true]);
      // Code points: 'Z' (90) < 'a' (97) < 'é' (233) < '😀' (U+1F600) and 'ﬀ' (U+FB00) < '😀'
      expect(sortedLabels(['é', 'a', '😀', 'ﬀ', 'Z', undefined])).toEqual(['Z', 'a', 'é', 'ﬀ', '😀']);
    });

    it('codes each label by its index in that order, whatever the order of the rows', () => {
      const le = new LabelEncoder().fit(['Gentoo', 'Adelie', 'Chinstrap', 'Adelie']);
      expect(le.classes_).toEqual(['Adelie', 'Chinstrap', 'Gentoo']);
      expect(le.transform(['Gentoo', 'Adelie'])).toEqual([2, 0]);
      const prepared = prepareXY({
        X: ['x'], y: 'g', data: [{ x: 1, g: 'b' }, { x: 2, g: 'c' }, { x: 3, g: 'a' }],
      });
      expect(prepared.encoders.y.classes_).toEqual(['a', 'b', 'c']);
      expect(prepared.y).toEqual([1, 2, 0]);
      // A JSON round trip keeps the codes
      expect(LabelEncoder.fromJSON(JSON.parse(JSON.stringify(le))).transform(['Gentoo'])).toEqual([2]);
    });
  });

  describe('normalize', () => {
    it('should pass through array of objects', () => {
      const result = normalize(sampleData);
      expect(result).toBe(sampleData);
    });

    it('should throw for invalid input', () => {
      expect(() => normalize(null)).toThrow();
      expect(() => normalize(42)).toThrow();
    });
  });

  describe('toMatrix', () => {
    it('should convert specified columns to matrix', () => {
      const mat = toMatrix(sampleData, ['x', 'y']);
      expect(mat.rows).toBe(3);
      expect(mat.columns).toBe(2);
      expect(mat.get(0, 0)).toBe(1);
      expect(mat.get(2, 1)).toBe(6);
    });

    it('should auto-select numeric columns if none specified', () => {
      const mat = toMatrix(sampleData);
      expect(mat.columns).toBe(2); // x and y
    });

    it('should throw for non-numeric columns', () => {
      expect(() => toMatrix(sampleData, ['group'])).toThrow();
    });
  });

  describe('toVector', () => {
    it('should extract column as array', () => {
      const vec = toVector(sampleData, 'x');
      expect(vec).toEqual([1, 2, 3]);
    });

    it('should throw for non-numeric column', () => {
      expect(() => toVector(sampleData, 'group')).toThrow();
    });
  });

  describe('toColumns', () => {
    it('should extract multiple columns', () => {
      const cols = toColumns(sampleData, ['x', 'y']);
      expect(cols.x).toEqual([1, 2, 3]);
      expect(cols.y).toEqual([2, 4, 6]);
    });
  });

  describe('getColumns', () => {
    it('should return column names', () => {
      const names = getColumns(sampleData);
      expect(names).toEqual(['x', 'y', 'group']);
    });
  });

  describe('filter', () => {
    it('should filter rows', () => {
      const filtered = filter(sampleData, (row) => row.group === 'A');
      expect(filtered.length).toBe(2);
      expect(filtered[0].x).toBe(1);
    });
  });

  describe('select', () => {
    it('should select specific columns', () => {
      const selected = select(sampleData, ['x', 'group']);
      expect(Object.keys(selected[0])).toEqual(['x', 'group']);
      expect(selected[0].x).toBe(1);
    });
  });

  describe('OneHotEncoder (declarative API)', () => {
    it('should support dropFirst option', () => {
      const encoder = new OneHotEncoder();
      const data = [
        { species: 'Adelie' },
        { species: 'Chinstrap' },
        { species: 'Gentoo' },
      ];

      const encoded = encoder.fitTransform({
        data,
        columns: ['species'],
        dropFirst: true,
      });

      expect(encoded[0]).not.toHaveProperty('species_Adelie');
      expect(encoded[1].species_Chinstrap).toBe(1);
      expect(encoded[2].species_Gentoo).toBe(1);
      expect(encoder.getFeatureNames()).toEqual(['species_Chinstrap', 'species_Gentoo']);
    });
  });
});
