import { describe, expect, it } from "vitest";

import {
  actionLabel,
  activityLabel,
  ago,
  confidenceBand,
  days,
  money,
  ms,
  pct,
  points,
} from "./format";

describe("pct", () => {
  it("renders a probability as whole percent", () => {
    expect(pct(0.5891)).toBe("59%");
    expect(pct(0)).toBe("0%");
    expect(pct(1)).toBe("100%");
  });

  it("honours a digit count", () => {
    expect(pct(0.5891, 1)).toBe("58.9%");
  });

  it("renders missing values as an em dash rather than NaN%", () => {
    expect(pct(null)).toBe("—");
    expect(pct(undefined)).toBe("—");
    expect(pct(Number.NaN)).toBe("—");
  });
});

describe("points", () => {
  it("signs a probability change and uses a real minus sign", () => {
    expect(points(0.0815)).toBe("+8 pts");
    expect(points(-0.18)).toBe("−18 pts");
  });

  it("drops the sign when nothing moved", () => {
    expect(points(0)).toBe("0 pts");
  });
});

describe("money", () => {
  it("scales to k and M", () => {
    expect(money(128_000)).toBe("$128k");
    expect(money(4_200_000)).toBe("$4.2M");
    expect(money(850)).toBe("$850");
  });

  it("handles missing values", () => {
    expect(money(undefined)).toBe("—");
  });
});

describe("days and ms", () => {
  it("rounds days", () => {
    expect(days(22.4)).toBe("22d");
    expect(days(null)).toBe("—");
  });

  it("keeps sub-10ms precision, rounds above", () => {
    expect(ms(3.62)).toBe("3.6 ms");
    expect(ms(51.794)).toBe("52 ms");
  });
});

describe("ago", () => {
  const now = new Date("2026-09-28T12:00:00Z").getTime();
  const at = (iso: string) => ago(iso, now);

  it("describes recent times in the smallest useful unit", () => {
    expect(at("2026-09-28T11:59:58Z")).toBe("just now");
    expect(at("2026-09-28T11:59:30Z")).toBe("30s ago");
    expect(at("2026-09-28T11:45:00Z")).toBe("15 min ago");
    expect(at("2026-09-28T09:00:00Z")).toBe("3h ago");
    expect(at("2026-09-27T12:00:00Z")).toBe("yesterday");
    expect(at("2026-09-24T12:00:00Z")).toBe("4 days ago");
  });

  it("does not render a future timestamp as a negative age", () => {
    expect(at("2026-09-28T12:00:30Z")).toBe("just now");
  });

  it("handles missing and unparseable input", () => {
    expect(at("")).toBe("—");
    expect(at("not-a-date")).toBe("—");
  });
});

describe("labels", () => {
  it("names activities the way a rep would say them", () => {
    expect(activityLabel("email_replied")).toBe("Prospect replied");
    expect(activityLabel("no_activity_7d")).toBe("A week of silence");
  });

  it("falls back to readable text for an unknown type", () => {
    expect(activityLabel("carrier_pigeon_sent")).toBe("carrier pigeon sent");
  });

  it("sentence-cases action types", () => {
    expect(actionLabel("schedule_check_in")).toBe("Schedule check in");
  });
});

describe("confidenceBand", () => {
  it("bands probabilities without gaps", () => {
    expect(confidenceBand(0.9)).toBe("strong");
    expect(confidenceBand(0.6)).toBe("likely");
    expect(confidenceBand(0.45)).toBe("uncertain");
    expect(confidenceBand(0.2)).toBe("at risk");
  });
});
