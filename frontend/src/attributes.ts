// Attributes (ADR 0050), apart from React: checking names and Choices as jdas attribute does, and
// what Sort Boxes can sort.
import type { PoolSummary } from "./api/client";

/** The names as typed: trimmed, the empty fields left out. */
export function namesOf(fields: string[]): string[] {
  return fields.map((field) => field.trim()).filter((field) => field !== "");
}

/** Why `name` cannot name an Attribute or a Choice, or null (as jdas attribute checks). */
export function nameProblem(name: string, what: string): string | null {
  if (!name) return `Name the ${what}`;
  if (name.includes(",")) return `${what} names have no commas`;
  return null;
}

/** Why these Choices cannot be an Attribute's, or null. */
export function choicesProblem(choices: string[], min: number, max: number): string | null {
  if (choices.length < min) return `Give at least ${min} Choices`;
  if (choices.length > max) return `At most ${max} Choices`;
  for (const choice of choices) {
    const wrong = nameProblem(choice, "Choice");
    if (wrong) return wrong;
  }
  const twice = choices.filter((choice, i) => choices.indexOf(choice) !== i);
  if (twice.length > 0) return `The same Choice twice: ${twice[0]}`;
  return null;
}

/** Why `label` cannot get an Attribute `name` with these Choices, or null. */
export function attributeProblem(
  label: string, name: string, choices: string[], existing: string[], min: number, max: number,
): string | null {
  if (!label) return "Choose a Label";
  const wrong = nameProblem(name, "Attribute");
  if (wrong) return wrong;
  if (existing.includes(name)) return `${label} has an Attribute ${name} already`;
  return choicesProblem(choices, min, max);
}

/** What Sort Boxes can sort: each Label and Attribute with Boxes unset, in Label set order. */
export function toSort(pool?: PoolSummary): { label: string; attribute: string; unset: number }[] {
  return (pool?.label_counts ?? []).flatMap((labelCount) =>
    labelCount.attributes.filter((a) => a.unset > 0).map((a) => ({ label: labelCount.label, attribute: a.name, unset: a.unset })));
}
