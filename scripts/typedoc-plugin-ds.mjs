// TypeDoc plugin: keep the API reference to what a user calls.
//
// - drops members named `_x` (private by convention; JS has no `private` here)
// - drops members inherited from a base class, and lists their names in one
//   line on the subclass instead of repeating each signature per class
import { Comment, Converter, ReflectionKind } from 'typedoc';

export function load(app) {
  app.converter.on(
    Converter.EVENT_RESOLVE_END,
    (context) => {
      const project = context.project;
      const containers = project.getReflectionsByKind(
        ReflectionKind.Class | ReflectionKind.Interface,
      );
      for (const refl of containers) {
        const inherited = new Map(); // base name -> member names
        for (const child of [...(refl.children ?? [])]) {
          if (child.name.startsWith('_')) {
            project.removeReflection(child);
            continue;
          }
          if (child.inheritedFrom) {
            const base = child.inheritedFrom.reflection?.parent?.name
              ?? String(child.inheritedFrom.name).split('.')[0];
            if (child.kindOf(ReflectionKind.Method)) {
              if (!inherited.has(base)) inherited.set(base, []);
              inherited.get(base).push(child.name);
            }
            project.removeReflection(child);
          }
        }
        if (inherited.size === 0) continue;
        const text = [...inherited]
          .map(([base, names]) => `Inherited from \`${base}\`: ${names.map((n) => `\`${n}()\``).join(', ')}.`)
          .join(' ');
        refl.comment ??= new Comment();
        refl.comment.summary.push({ kind: 'text', text: (refl.comment.summary.length ? '\n\n' : '') + text });
      }
    },
    -50, // after ImplementsPlugin (0) marks inheritedFrom, before GroupPlugin (-100) groups members
  );
}
