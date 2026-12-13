/** Pure functions behind the viewer. No DOM, so they run under Node for testing. */
import type { Snapshot, ViewerData } from "./types.js";

export const LABELS: Record<string, string> = {
  identity: "Raw coordinates",
  frequency: "Frequency encoding",
  frequency_big: "Frequency encoding, large MLP",
  hash: "Hash encoding",
};

/** The latest snapshot taken at or before `seconds` of training, or null if none exists yet. */
export function snapshotAt(snapshots: Snapshot[], seconds: number): Snapshot | null {
  let latest: Snapshot | null = null;
  for (const s of snapshots) {
    if (s.seconds <= seconds + 1e-9) latest = s;
    else break;
  }
  return latest;
}

/** Earliest first snapshot and latest last snapshot over all methods: the range of the time slider. */
export function timeRange(methods: Record<string, Snapshot[]>): [number, number] {
  const lists = Object.values(methods).filter((l) => l.length > 0);
  if (lists.length === 0) throw new Error("no snapshots");
  return [Math.min(...lists.map((l) => l[0].seconds)), Math.max(...lists.map((l) => l[l.length - 1].seconds))];
}

/** Slider position 0..1 -> seconds, logarithmically, so the fast early progress is not squeezed into a sliver. */
export function sliderToSeconds(position: number, range: [number, number]): number {
  const p = Math.max(0, Math.min(1, position));
  return range[0] * Math.pow(range[1] / range[0], p);
}

export function secondsToSlider(seconds: number, range: [number, number]): number {
  return Math.max(0, Math.min(1, Math.log(seconds / range[0]) / Math.log(range[1] / range[0])));
}

/** Where a snapshot's picture lives, relative to the page. */
export function picturePath(group: string, method: string, step: number): string {
  return `pictures/${group}/${method}_${step}.${group === "nerf" ? "png" : "jpg"}`;
}

export function truthPath(group: string): string {
  return `pictures/${group}/truth.${group === "nerf" ? "png" : "jpg"}`;
}

export function caption(method: string, snapshot: Snapshot | null): string {
  const name = LABELS[method] ?? method;
  return snapshot === null ? `${name}: no snapshot yet` : `${name}: ${snapshot.psnr.toFixed(1)} dB (step ${snapshot.step})`;
}

/** The method that is furthest ahead at `seconds`, or null if nothing has a snapshot yet. */
export function leader(methods: Record<string, Snapshot[]>, seconds: number): string | null {
  let best: string | null = null;
  let bestPsnr = -Infinity;
  for (const [name, list] of Object.entries(methods)) {
    const s = snapshotAt(list, seconds);
    if (s !== null && s.psnr > bestPsnr) [best, bestPsnr] = [name, s.psnr];
  }
  return best;
}

export function formatSeconds(seconds: number): string {
  return seconds < 10 ? `${seconds.toFixed(1)} s` : `${Math.round(seconds)} s`;
}

/** Check a data file before drawing, so a stale export fails loudly. */
export function validate(data: ViewerData): string[] {
  const problems: string[] = [];
  if (!data.photo) problems.push("no photo name");
  for (const [group, methods] of [["methods", data.methods], ["nerf", data.nerf]] as const) {
    if (Object.keys(methods).length === 0) problems.push(`${group}: no methods`);
    for (const [name, list] of Object.entries(methods)) {
      if (list.length === 0) problems.push(`${group}/${name}: no snapshots`);
      for (let i = 1; i < list.length; i++) {
        if (list[i].step <= list[i - 1].step || list[i].seconds < list[i - 1].seconds) problems.push(`${group}/${name}: snapshots out of order at ${i}`);
      }
      if (list.some((s) => !(s.seconds > 0) || !Number.isFinite(s.psnr))) problems.push(`${group}/${name}: a snapshot has a bad time or score`);
    }
  }
  return problems;
}
