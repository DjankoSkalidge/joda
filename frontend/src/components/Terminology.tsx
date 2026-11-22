import { useState } from "react";
import { TERM_GROUPS } from "../terms";

/** The Terminology panel's body: every term by group, with a filter on term and text. */
export function Terminology() {
  const [filter, setFilter] = useState("");
  const words = filter.trim().toLowerCase();
  const groups = TERM_GROUPS.map((group) => ({
    ...group,
    terms: group.terms.filter((t) => !words || `${t.term} ${t.also ?? ""} ${t.text}`.toLowerCase().includes(words)),
  })).filter((group) => group.terms.length > 0);

  return (
    <>
      <input
        type="search"
        className="terms-filter"
        value={filter}
        onChange={(e) => setFilter(e.target.value)}
        placeholder="Find a term, e.g. F1"
        aria-label="Find a term"
        spellCheck={false}
      />
      {groups.length === 0 && <p className="muted">No term matches "{filter}".</p>}
      {groups.map((group) => (
        <section key={group.title} className="terms-group">
          <h3>{group.title}</h3>
          <dl className="terms">
            {group.terms.map((t) => (
              <div key={t.term} className="term">
                <dt>
                  {t.term}
                  {t.also && <span className="muted"> · {t.also}</span>}
                </dt>
                <dd>{t.text}</dd>
              </div>
            ))}
          </dl>
        </section>
      ))}
      <p className="muted small">Project words such as Pool, Box, Label and Test reserve are defined in GLOSSARY.md.</p>
    </>
  );
}
