// Which Label a new Box gets.

/** On a new image: the first Label it still has to be checked for that the session checks; else the one in use. */
export function labelFor(current: string | null, checking: string[], stillToCheck: string[], suggested: string): string {
  const due = stillToCheck.find((label) => checking.includes(label));
  if (due) return due;
  if (current && checking.includes(current)) return current;
  return checking.includes(suggested) ? suggested : (checking[0] ?? suggested);
}
