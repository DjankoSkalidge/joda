import type { TrainRequest } from "./api/client";

// The Class map the Train dialog builds (ADR 0051): each Label trained as itself, by one Attribute
// (a class per Choice, as train --classes), or with classes of its own, a row each.

export type ClassMap = NonNullable<TrainRequest["class_map"]>;
export type LabelAttribute = { name: string; choices: string[] };
/** A custom class: its name, and the Choices it takes per Attribute; an Attribute left out, or none ticked, is any. */
export type ClassRow = { name: string; values: Record<string, string[]> };

/** The `by` value of a Label with classes of its own; never an Attribute's name, which has no NUL. */
export const CUSTOM = "\u0000custom";

/** The rows a Label starts with when its classes are made custom: those of `from`, else of its first Attribute. */
export function seedRows(label: string, attributes: LabelAttribute[], from?: string): ClassRow[] {
  const attribute = attributes.find((a) => a.name === from) ?? attributes[0];
  if (!attribute) return [{ name: label, values: {} }];
  return attribute.choices.map((choice) => ({ name: `${label}_${choice}`, values: { [attribute.name]: [choice] } }));
}

/** A row for Boxes with these values, named after them: hand with left and adult is hand_left_adult. */
export function rowFor(label: string, values: Record<string, string>): ClassRow {
  return {
    name: [label, ...Object.values(values)].join("_"),
    values: Object.fromEntries(Object.entries(values).map(([a, choice]) => [a, [choice]])),
  };
}

type Entry = [string, ClassMap[string]];

/** A row's values as the map holds them: a lone Choice as itself, several as a list, none (any) left out. */
function mapValues(values: Record<string, string[]>): Record<string, string | string[]> {
  return Object.fromEntries(
    Object.entries(values).filter(([, choices]) => choices.length > 0)
      .map(([a, choices]) => [a, choices.length === 1 ? choices[0]! : choices]),
  );
}

function entries(
  trained: string[], by: Record<string, string>, rows: Record<string, ClassRow[]>,
  attributes: Record<string, LabelAttribute[]>,
): Entry[] {
  return trained.flatMap((label): Entry[] => {
    const how = by[label] ?? "";
    if (how === CUSTOM) {
      return (rows[label] ?? []).map((row) => [
        row.name.trim(), { label, values: mapValues(row.values) },
      ]);
    }
    if (how) {
      const choices = attributes[label]?.find((a) => a.name === how)?.choices ?? [];
      return choices.map((choice) => [`${label}_${choice}`, { label, values: { [how]: choice } }]);
    }
    return [[label, { label, values: {} }]];
  });
}

/**
 * The Class map of the Labels trained on, in their order; or why it cannot be sent: a class without a
 * name, or two of one name, which a JSON object cannot hold apart.
 */
export function buildClassMap(
  trained: string[], by: Record<string, string>, rows: Record<string, ClassRow[]>,
  attributes: Record<string, LabelAttribute[]>,
): { map: ClassMap; problem: string | null } {
  const all = entries(trained, by, rows, attributes);
  const names = all.map(([name]) => name);
  const twice = names.find((name, i) => names.indexOf(name) !== i);
  const problem = names.some((name) => !name)
    ? "Every class needs a name"
    : twice !== undefined ? `Two classes are named ${twice}` : null;
  return { map: Object.fromEntries(all), problem };
}
