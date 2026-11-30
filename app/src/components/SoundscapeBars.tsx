import { SOUNDSCAPE, SOUNDSCAPE_LABEL } from "../lib/constants";

/** What the soundscape head hears: birds, mechanical noise, geophony, other wildlife. */
export function SoundscapeBars({ values }: { values: number[] }) {
  return (
    <div className="soundscape">
      {SOUNDSCAPE.map((k, i) => (
        <div key={k} className={`sc-row sc-${k}`}>
          <span className="sc-label">{SOUNDSCAPE_LABEL[k]}</span>
          <span className="sc-track">
            <span className="sc-fill" style={{ width: `${Math.round((values[i] ?? 0) * 100)}%` }} />
          </span>
          <span className="sc-val">{Math.round((values[i] ?? 0) * 100)}%</span>
        </div>
      ))}
    </div>
  );
}
