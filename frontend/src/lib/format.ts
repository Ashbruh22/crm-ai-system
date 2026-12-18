/** Display formatting. Pure functions, unit-tested in format.test.ts. */

/** 0.5891 -> "59%". Probabilities are never shown to more precision than the
 *  model deserves; two decimals would imply the demo model is that calibrated. */
export function pct(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

/** Signed points, for a change in probability: 0.0815 -> "+8 pts". */
export function points(delta: number | null | undefined): string {
  if (delta === null || delta === undefined || Number.isNaN(delta)) return "—";
  const pts = delta * 100;
  const sign = pts > 0 ? "+" : pts < 0 ? "−" : "";
  return `${sign}${Math.abs(pts).toFixed(0)} pts`;
}

/** 128000 -> "$128k", 4200000 -> "$4.2M". Deal sizes are scanned, not audited. */
export function money(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  const abs = Math.abs(value);
  if (abs >= 1_000_000) return `$${(value / 1_000_000).toFixed(1)}M`;
  if (abs >= 1_000) return `$${Math.round(value / 1_000)}k`;
  return `$${Math.round(value)}`;
}

export function days(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${Math.round(value)}d`;
}

export function ms(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return value < 10 ? `${value.toFixed(1)} ms` : `${Math.round(value)} ms`;
}

/** "3s ago", "4 min ago", "2 days ago". Future stamps read as "just now". */
export function ago(iso: string | null | undefined, now = Date.now()): string {
  if (!iso) return "—";
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return "—";
  const seconds = Math.floor((now - then) / 1000);
  if (seconds < 5) return "just now";
  if (seconds < 60) return `${seconds}s ago`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  const d = Math.floor(hours / 24);
  return d === 1 ? "yesterday" : `${d} days ago`;
}

/** "email_replied" -> "Prospect replied". Activity names come from the model's
 *  vocabulary; users should read what happened, not the enum. */
const ACTIVITY_LABELS: Record<string, string> = {
  email_sent: "Email sent",
  email_replied: "Prospect replied",
  meeting_held: "Meeting held",
  demo_done: "Demo delivered",
  proposal_sent: "Proposal sent",
  champion_identified: "Champion identified",
  discount_requested: "Discount requested",
  stakeholder_added: "Stakeholder added",
  no_activity_7d: "A week of silence",
};

export function activityLabel(type: string): string {
  return ACTIVITY_LABELS[type] ?? type.replace(/_/g, " ");
}

/** "schedule_check_in" -> "Schedule check in" */
export function actionLabel(type: string): string {
  const words = type.replace(/_/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/** Where a probability sits, for text that reads like a person wrote it. */
export function confidenceBand(p: number): string {
  if (p >= 0.75) return "strong";
  if (p >= 0.55) return "likely";
  if (p >= 0.4) return "uncertain";
  return "at risk";
}
