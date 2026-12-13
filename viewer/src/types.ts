/** Shape of results/viewer_data.json, written by ingp/report/__init__.py. */
export interface Snapshot {
  /** Training step at which the picture was taken. */
  step: number;
  /** Training time up to that step, in seconds on one CPU thread. */
  seconds: number;
  /** Quality against the ground truth, in dB. */
  psnr: number;
}

export interface ViewerData {
  /** Name of the photo, also its folder under pictures/. */
  photo: string;
  /** Photo fit: method name -> snapshots in training order. */
  methods: Record<string, Snapshot[]>;
  /** Radiance field: method name -> snapshots of one held-out view. */
  nerf: Record<string, Snapshot[]>;
}
