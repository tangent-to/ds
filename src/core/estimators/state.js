/**
 * JSON for the state of fitted estimators.
 *
 * `encodeState(value)` turns an estimator's fields into JSON-safe data and
 * `decodeState(data)` rebuilds them: numbers JSON cannot hold (NaN, ±Infinity,
 * -0), undefined, Maps, Sets, typed arrays, Dates, and instances of the
 * classes registered with `registerSerializable` (an estimator nested in
 * another, a KD-tree, a label encoder). Functions are left out: the
 * constructor makes them again, or the class's `_afterRestore()` does.
 * Instances of classes not registered are an error, as are cycles.
 */

// Tagged values are objects with this key
const TAG = '$ds';

/** Registered classes by name, and their names by class */
const classes = new Map();
const names = new Map();

/**
 * Register classes whose instances may be saved: `{ name: Class }`. A class
 * with `toJSON()` and a static `fromJSON()` is saved through them; another
 * is rebuilt from its fields on its prototype, then `_afterRestore()` runs if
 * the class has it.
 * @param {Object<string, Function>} entries
 */
export function registerSerializable(entries) {
  for (const [name, Class] of Object.entries(entries)) {
    const known = classes.get(name);
    if (known && known !== Class) {
      throw new Error(`registerSerializable: another class is registered as '${name}'`);
    }
    classes.set(name, Class);
    names.set(Class, name);
  }
}

/**
 * The name a class is registered under, or null
 * @param {Function} Class
 * @returns {string|null}
 */
export function serializableName(Class) {
  return names.get(Class) ?? null;
}

/**
 * The class registered under a name, or null
 * @param {string} name
 * @returns {Function|null}
 */
export function serializableClass(name) {
  return classes.get(name) ?? null;
}

const SKIP = Symbol('skip');

const TYPED_ARRAYS = [
  'Float64Array', 'Float32Array', 'Int8Array', 'Uint8Array', 'Uint8ClampedArray',
  'Int16Array', 'Uint16Array', 'Int32Array', 'Uint32Array',
];

function isPlain(value) {
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function encode(value, path, ancestors) {
  if (value === undefined) return { [TAG]: 'undefined' };
  if (value === null || typeof value === 'string' || typeof value === 'boolean') return value;
  if (typeof value === 'number') {
    if (Number.isNaN(value)) return { [TAG]: 'number', value: 'NaN' };
    if (value === Infinity) return { [TAG]: 'number', value: 'Infinity' };
    if (value === -Infinity) return { [TAG]: 'number', value: '-Infinity' };
    if (Object.is(value, -0)) return { [TAG]: 'number', value: '-0' };
    return value;
  }
  if (typeof value === 'function' || typeof value === 'symbol') return SKIP;
  if (typeof value === 'bigint') throw new Error(`Cannot save ${path}: a BigInt`);

  if (ancestors.has(value)) throw new Error(`Cannot save ${path}: it refers back to itself`);
  ancestors.add(value);
  try {
    if (Array.isArray(value)) {
      return value.map((v, i) => {
        const e = encode(v, `${path}[${i}]`, ancestors);
        return e === SKIP ? { [TAG]: 'undefined' } : e;
      });
    }
    if (ArrayBuffer.isView(value) && !(value instanceof DataView)) {
      return {
        [TAG]: 'typed',
        type: value.constructor.name,
        values: Array.from(value, (v, i) => encode(v, `${path}[${i}]`, ancestors)),
      };
    }
    if (value instanceof Map) {
      return {
        [TAG]: 'map',
        entries: [...value.entries()].map(([k, v], i) => [
          encode(k, `${path} key ${i}`, ancestors),
          encode(v, `${path} value ${i}`, ancestors),
        ]),
      };
    }
    if (value instanceof Set) {
      return { [TAG]: 'set', values: [...value].map((v, i) => encode(v, `${path} value ${i}`, ancestors)) };
    }
    if (value instanceof Date) return { [TAG]: 'date', value: value.toISOString() };
    if (isPlain(value)) {
      const fields = encodeFields(value, path, ancestors);
      return TAG in value ? { [TAG]: 'object', fields } : fields;
    }
    const name = names.get(value.constructor);
    if (!name) {
      throw new Error(
        `Cannot save ${path}: an instance of ${value.constructor?.name ?? 'an unknown class'}, which ds does not know how to restore`,
      );
    }
    const Class = classes.get(name);
    if (typeof value.toJSON === 'function' && typeof Class.fromJSON === 'function') {
      return { [TAG]: 'json', class: name, value: encode(value.toJSON(), path, ancestors) };
    }
    return { [TAG]: 'instance', class: name, fields: encodeFields(value, path, ancestors) };
  } finally {
    ancestors.delete(value);
  }
}

function encodeFields(object, path, ancestors) {
  const entries = [];
  for (const key of Object.keys(object)) {
    const e = encode(object[key], `${path}.${key}`, ancestors);
    if (e !== SKIP) entries.push([key, e]);
  }
  return Object.fromEntries(entries);
}

/**
 * An estimator's state as JSON-safe data (functions left out)
 * @param {any} value
 * @param {string} [path='value'] - Name of the value, for error messages
 * @returns {any}
 */
export function encodeState(value, path = 'value') {
  const e = encode(value, path, new Set());
  return e === SKIP ? { [TAG]: 'undefined' } : e;
}

/**
 * Data from `encodeState`, rebuilt. Plain JSON (no tags) comes back as is.
 * @param {any} data
 * @returns {any}
 */
export function decodeState(data) {
  if (data === null || typeof data !== 'object') return data;
  if (Array.isArray(data)) return data.map(decodeState);
  if (!(TAG in data)) return decodeFields(data);
  switch (data[TAG]) {
    case 'undefined':
      return undefined;
    case 'number':
      return data.value === '-0' ? -0 : Number(data.value);
    case 'typed': {
      if (!TYPED_ARRAYS.includes(data.type)) throw new Error(`Cannot restore a typed array of type ${data.type}`);
      return globalThis[data.type].from(data.values.map(decodeState));
    }
    case 'map':
      return new Map(data.entries.map(([k, v]) => [decodeState(k), decodeState(v)]));
    case 'set':
      return new Set(data.values.map(decodeState));
    case 'date':
      return new Date(data.value);
    case 'object':
      return decodeFields(data.fields);
    case 'json':
      return registered(data.class).fromJSON(decodeState(data.value));
    case 'instance': {
      const instance = Object.create(registered(data.class).prototype);
      restoreFields(instance, data.fields);
      if (typeof instance._afterRestore === 'function') instance._afterRestore();
      return instance;
    }
    default:
      throw new Error(`Cannot restore a value tagged '${data[TAG]}'`);
  }
}

function registered(name) {
  const Class = classes.get(name);
  if (!Class) throw new Error(`Cannot restore an instance of ${name}: no such class is registered`);
  return Class;
}

function decodeFields(fields) {
  return Object.fromEntries(Object.entries(fields).map(([key, value]) => [key, decodeState(value)]));
}

/**
 * Set each field of `encodeState`'s object on `target`, rebuilt; the fields
 * not saved (functions) keep the target's values.
 * @param {Object} target
 * @param {Object} fields
 * @returns {Object} target
 */
export function restoreFields(target, fields) {
  for (const [key, value] of Object.entries(fields)) {
    const decoded = decodeState(value);
    if (key === '__proto__') {
      Object.defineProperty(target, key, { value: decoded, enumerable: true, writable: true, configurable: true });
    } else {
      target[key] = decoded;
    }
  }
  return target;
}
