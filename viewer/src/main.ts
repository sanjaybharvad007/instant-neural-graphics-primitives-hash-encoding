/** Draws the viewer: one slider of training time, every method's latest picture at that time. */
import { caption, formatSeconds, leader, picturePath, secondsToSlider, sliderToSeconds, snapshotAt, timeRange, truthPath, validate, LABELS } from "./logic.js";
import type { Snapshot, ViewerData } from "./types.js";

function byId<T extends Element>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`missing #${id}`);
  return node as unknown as T;
}

function card(title: string, src: string | null, isLeader: boolean): HTMLElement {
  const figure = document.createElement("figure");
  if (isLeader) figure.className = "leader";
  if (src === null) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "still training";
    figure.append(empty);
  } else {
    const img = document.createElement("img");
    img.src = src;
    img.alt = title;
    figure.append(img);
  }
  const text = document.createElement("figcaption");
  text.textContent = title;
  figure.append(text);
  return figure;
}

async function start(): Promise<void> {
  const data = (await (await fetch("data.json")).json()) as ViewerData;
  const problems = validate(data);
  if (problems.length) throw new Error(`data.json is not usable: ${problems.join("; ")}`);
  const picker = byId<HTMLSelectElement>("group");
  const slider = byId<HTMLInputElement>("slider");
  picker.append(new Option("Photo (2-D)", "photo"), new Option("Radiance field (3-D, held-out view)", "nerf"));
  const show = (): void => {
    const nerf = picker.value === "nerf";
    const methods: Record<string, Snapshot[]> = nerf ? data.nerf : data.methods;
    const group = nerf ? "nerf" : data.photo;
    const range = timeRange(methods);
    const seconds = sliderToSeconds(Number(slider.value) / 1000, range);
    const ahead = leader(methods, seconds);
    const stage = byId<HTMLElement>("stage");
    stage.className = nerf ? "grid small" : "grid";
    stage.replaceChildren(card("Ground truth", truthPath(group), false));
    for (const [name, list] of Object.entries(methods)) {
      const s = snapshotAt(list, seconds);
      stage.append(card(caption(name, s), s === null ? null : picturePath(group, name, s.step), name === ahead));
    }
    byId<HTMLElement>("status").textContent =
      `After ${formatSeconds(seconds)} of training on one CPU thread` + (ahead === null ? "." : `, ${(LABELS[ahead] ?? ahead).toLowerCase()} is ahead.`);
  };
  picker.addEventListener("change", () => { slider.value = String(Math.round(1000 * secondsToSlider(timeRange(picker.value === "nerf" ? data.nerf : data.methods)[0] * 4, timeRange(picker.value === "nerf" ? data.nerf : data.methods)))); show(); });
  slider.addEventListener("input", show);
  slider.value = "350";
  show();
}

start().catch((error: unknown) => {
  byId<HTMLElement>("status").textContent = `Could not load the viewer: ${error instanceof Error ? error.message : String(error)}`;
});
