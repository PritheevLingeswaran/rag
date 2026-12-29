/** The smart-rag mark: citation brackets around the passage an answer points to. */
const L = "M46 14H18v92h28V92H32V28h14z";
const R = "M74 14h28v92H74V92h14V28H74z";

export function Mark({ size = 20 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 120 120" fill="currentColor" aria-hidden>
      <path d={L} />
      <path d={R} />
      <rect x="46" y="53" width="28" height="14" rx="3" />
    </svg>
  );
}
