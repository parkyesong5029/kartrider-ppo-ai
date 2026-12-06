// Read-only spatial raycast grid mirroring StaticTrackSurface's 4-unit XZ grid.
// Zero allocations per raycast; never mutates StaticTrackSurface physics state.

const f32 = Math.fround;
const CELL_FACTOR = 67108864;
const PARALLEL_EPS = f32(0.0001);
const FLOOR_NORMAL_Y = 0.6499999761581421;
const HEIGHT_EPS = 0.05;

function cellCoord(v: number): number {
  return Math.trunc(f32(v * f32(0.25)));
}

export class WallRayGrid {
  private readonly tri: Float32Array;
  private readonly triMinY: Float32Array;
  private readonly triMaxY: Float32Array;
  private readonly stamp: Uint32Array;
  private readonly wallStart: Int32Array;
  private readonly wallItems: Int32Array;
  private readonly floorStart: Int32Array;
  private readonly floorItems: Int32Array;
  private readonly cellMinY: Float32Array;
  private readonly cellMaxY: Float32Array;
  private readonly x0: number;
  private readonly y0: number;
  private readonly width: number;
  private readonly height: number;
  private mark = 0;

  constructor(surface: { triangles: readonly any[]; cells: Map<number, number[]> }) {
    const triangles = surface.triangles;
    const n = triangles.length;
    this.tri = new Float32Array(n * 9);
    this.triMinY = new Float32Array(n);
    this.triMaxY = new Float32Array(n);
    const isWall = new Uint8Array(n);
    const isReset = new Uint8Array(n);
    this.stamp = new Uint32Array(n);

    for (let i = 0; i < n; i++) {
      const t = triangles[i]!;
      const o = i * 9;
      this.tri[o] = t.a.x;
      this.tri[o + 1] = t.a.y;
      this.tri[o + 2] = t.a.z;
      this.tri[o + 3] = f32(t.b.x - t.a.x);
      this.tri[o + 4] = f32(t.b.y - t.a.y);
      this.tri[o + 5] = f32(t.b.z - t.a.z);
      this.tri[o + 6] = f32(t.c.x - t.a.x);
      this.tri[o + 7] = f32(t.c.y - t.a.y);
      this.tri[o + 8] = f32(t.c.z - t.a.z);
      isWall[i] = Math.abs(t.normal.y) < FLOOR_NORMAL_Y ? 1 : 0;
      const surf = t.roadDescriptor?.road?.attributes?.find((a: any) => a.name === "surface")?.value;
      isReset[i] = surf === "리셋" || surf === "reset" ? 1 : 0;
      this.triMinY[i] = Math.min(t.a.y, t.b.y, t.c.y);
      this.triMaxY[i] = Math.max(t.a.y, t.b.y, t.c.y);
    }

    const decoded: Array<[number, number, number[]]> = [];
    let x0 = Infinity;
    let y0 = Infinity;
    let x1 = -Infinity;
    let y1 = -Infinity;
    for (const [key, occupants] of surface.cells) {
      const x = Math.round(key / CELL_FACTOR);
      const y = key - x * CELL_FACTOR;
      decoded.push([x, y, occupants]);
      if (x < x0) x0 = x;
      if (y < y0) y0 = y;
      if (x > x1) x1 = x;
      if (y > y1) y1 = y;
    }

    this.x0 = x0;
    this.y0 = y0;
    this.width = x1 - x0 + 1;
    this.height = y1 - y0 + 1;
    const numCells = this.width * this.height;
    const start = new Int32Array(numCells + 1);
    const fStart = new Int32Array(numCells + 1);

    for (const [x, y, occupants] of decoded) {
      let wc = 0;
      let fc = 0;
      for (let k = 0; k < occupants.length; k++) {
        const idx = occupants[k]!;
        if (isReset[idx]) continue;
        if (isWall[idx]) wc++;
        else fc++;
      }
      const nextCell = (y - y0) * this.width + (x - x0) + 1;
      start[nextCell] = wc;
      fStart[nextCell] = fc;
    }
    for (let i = 1; i < start.length; i++) {
      start[i] = start[i]! + start[i - 1]!;
      fStart[i] = fStart[i]! + fStart[i - 1]!;
    }
    this.wallStart = start;
    this.wallItems = new Int32Array(start[numCells]!);
    this.floorStart = fStart;
    this.floorItems = new Int32Array(fStart[numCells]!);
    this.cellMinY = new Float32Array(numCells).fill(Infinity);
    this.cellMaxY = new Float32Array(numCells).fill(-Infinity);

    for (const [x, y, occupants] of decoded) {
      const cell = (y - y0) * this.width + (x - x0);
      let cursor = start[cell]!;
      let fCursor = fStart[cell]!;
      let minY = Infinity;
      let maxY = -Infinity;
      for (let k = 0; k < occupants.length; k++) {
        const idx = occupants[k]!;
        if (isReset[idx]) continue;
        if (isWall[idx]) {
          this.wallItems[cursor++] = idx;
          if (this.triMinY[idx]! < minY) minY = this.triMinY[idx]!;
          if (this.triMaxY[idx]! > maxY) maxY = this.triMaxY[idx]!;
        } else {
          this.floorItems[fCursor++] = idx;
        }
      }
      this.cellMinY[cell] = minY;
      this.cellMaxY[cell] = maxY;
    }
  }

  /** Fast single-cell vertical floor check: returns true if drivable floor exists within [yMin, yMax] at (px, pz). */
  hasFloorAt(px: number, py: number, pz: number, upMargin = 3.5, downMargin = 8.5): boolean {
    const lx = cellCoord(px) - this.x0;
    const ly = cellCoord(-pz) - this.y0;
    if (lx < 0 || lx >= this.width || ly < 0 || ly >= this.height) return false;
    const cell = ly * this.width + lx;
    const start = this.floorStart[cell]!;
    const end = this.floorStart[cell + 1]!;
    if (start === end) return false;

    const oy = py + upMargin;
    const my = -(upMargin + downMargin);
    const minY = py - downMargin;
    const maxY = oy;
    const tri = this.tri;
    const triMinY = this.triMinY;
    const triMaxY = this.triMaxY;
    const floorItems = this.floorItems;

    for (let j = start; j < end; j++) {
      const idx = floorItems[j]!;
      if (triMaxY[idx]! < minY || maxY < triMinY[idx]!) continue;
      const o = idx * 9;
      const e1x = tri[o + 3]!;
      const e1y = tri[o + 4]!;
      const e1z = tri[o + 5]!;
      const e2x = tri[o + 6]!;
      const e2y = tri[o + 7]!;
      const e2z = tri[o + 8]!;

      // Vertical ray (mx=0, my<0, mz=0) simplifies Möller–Trumbore: P = (my*e2z, 0, -my*e2x)
      const pxv = my * e2z;
      const pzv = -my * e2x;
      const det = e1x * pxv + e1z * pzv;
      if (det > -PARALLEL_EPS && det < PARALLEL_EPS) continue;
      const invDet = 1.0 / det;

      const tvx = px - tri[o]!;
      const tvy = oy - tri[o + 1]!;
      const tvz = pz - tri[o + 2]!;
      const u = (tvx * pxv + tvz * pzv) * invDet;
      if (u < 0 || u > 1) continue;

      const qx = tvy * e1z - tvz * e1y;
      const qy = tvz * e1x - tvx * e1z;
      const qz = tvx * e1y - tvy * e1x;
      const v = (my * qy) * invDet;
      if (v < 0 || u + v > 1) continue;

      const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
      if (t >= 0 && t <= 1) return true;
    }
    return false;
  }

  /**
   * Estimate distance to nearest cliff / road dropoff along horizontal unit direction (dx, dz).
   * Returns normalized fraction in [0, 1] over maxDist (52 m).
   */
  castCliffFraction(ox: number, oy: number, oz: number, dx: number, dySlope: number, dz: number): number {
    const probes = [2.5, 5.0, 8.0, 12.0, 17.0, 23.0, 30.0, 40.0, 52.0];
    for (let i = 0; i < probes.length; i++) {
      const d = probes[i]!;
      if (!this.hasFloorAt(ox + dx * d, oy + dySlope * d, oz + dz * d)) {
        return (i === 0 ? 0.0 : probes[i - 1]!) / 52.0;
      }
    }
    return 1.0;
  }

  /**
   * Cast a ray from (ox, oy, oz) along (mx, my, mz) against wall triangles.
   * Uses 2D grid DDA traversal so long rays only visit cells along the ray line
   * rather than the entire bounding rectangle.
   * Returns hit fraction in [0, 1], or 1.0 if no wall hit.
   */
  castWallFraction(
    ox: number,
    oy: number,
    oz: number,
    mx: number,
    my: number,
    mz: number,
  ): number {
    const endX = ox + mx;
    const endY = oy + my;
    const endZ = oz + mz;
    const rayMinY = (oy < endY ? oy : endY) - HEIGHT_EPS;
    const rayMaxY = (oy > endY ? oy : endY) + HEIGHT_EPS;

    // Grid coordinates match StaticTrackSurface: gx = trunc(x * 0.25), gy = trunc(-z * 0.25)
    const sx = ox * 0.25;
    const sy = -oz * 0.25;
    const ex = endX * 0.25;
    const ey = -endZ * 0.25;
    let cx = Math.trunc(sx);
    let cy = Math.trunc(sy);
    const tx = Math.trunc(ex);
    const ty = Math.trunc(ey);

    const dx = ex - sx;
    const dy = ey - sy;
    const stepX = dx > 0 ? 1 : dx < 0 ? -1 : 0;
    const stepY = dy > 0 ? 1 : dy < 0 ? -1 : 0;
    const invDx = stepX !== 0 ? 1 / dx : 0;
    const invDy = stepY !== 0 ? 1 / dy : 0;

    const nextTMaxX = (cellX: number): number => {
      if (stepX > 0) return ((cellX >= 0 ? cellX + 1 : cellX) - sx) * invDx;
      if (stepX < 0) return ((cellX <= 0 ? cellX - 1 : cellX) - sx) * invDx;
      return Infinity;
    };
    const nextTMaxY = (cellY: number): number => {
      if (stepY > 0) return ((cellY >= 0 ? cellY + 1 : cellY) - sy) * invDy;
      if (stepY < 0) return ((cellY <= 0 ? cellY - 1 : cellY) - sy) * invDy;
      return Infinity;
    };

    let tMaxX = Math.max(0, nextTMaxX(cx));
    let tMaxY = Math.max(0, nextTMaxY(cy));

    if (++this.mark === 0xffffffff) {
      this.stamp.fill(0);
      this.mark = 1;
    }
    const mark = this.mark;
    const tri = this.tri;
    const stamp = this.stamp;
    const wallStart = this.wallStart;
    const wallItems = this.wallItems;
    const triMinY = this.triMinY;
    const triMaxY = this.triMaxY;
    const cellMinY = this.cellMinY;
    const cellMaxY = this.cellMaxY;
    const x0 = this.x0;
    const y0 = this.y0;
    const width = this.width;
    const height = this.height;

    let best = 1.0;
    const maxSteps = Math.abs(tx - cx) + Math.abs(ty - cy) + 2;

    for (let s = 0; s <= maxSteps; s++) {
      // Check cell (cx, cy) and its 1-cell margin when crossing zero to match trunc() grid
      const lx = cx - x0;
      const ly = cy - y0;
      if (lx >= 0 && lx < width && ly >= 0 && ly < height) {
        const cell = ly * width + lx;
        if (cellMaxY[cell]! >= rayMinY && rayMaxY >= cellMinY[cell]!) {
          for (let j = wallStart[cell]!, end = wallStart[cell + 1]!; j < end; j++) {
            const idx = wallItems[j]!;
            if (stamp[idx] === mark) continue;
            stamp[idx] = mark;
            if (triMaxY[idx]! < rayMinY || rayMaxY < triMinY[idx]!) continue;

            const o = idx * 9;
            const e1x = tri[o + 3]!;
            const e1y = tri[o + 4]!;
            const e1z = tri[o + 5]!;
            const e2x = tri[o + 6]!;
            const e2y = tri[o + 7]!;
            const e2z = tri[o + 8]!;

            // Möller–Trumbore ray-triangle intersection
            const px = my * e2z - mz * e2y;
            const py = mz * e2x - mx * e2z;
            const pz = mx * e2y - my * e2x;
            const det = e1x * px + e1y * py + e1z * pz;
            if (det > -PARALLEL_EPS && det < PARALLEL_EPS) continue;
            const invDet = 1.0 / det;

            const tvx = ox - tri[o]!;
            const tvy = oy - tri[o + 1]!;
            const tvz = oz - tri[o + 2]!;
            const u = (tvx * px + tvy * py + tvz * pz) * invDet;
            if (u < 0 || u > 1) continue;

            const qx = tvy * e1z - tvz * e1y;
            const qy = tvz * e1x - tvx * e1z;
            const qz = tvx * e1y - tvy * e1x;
            const v = (mx * qx + my * qy + mz * qz) * invDet;
            if (v < 0 || u + v > 1) continue;

            const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
            if (t >= 0 && t < best) {
              best = t;
            }
          }
        }
      }

      if (cx === tx && cy === ty) break;
      const nextT = tMaxX < tMaxY ? tMaxX : tMaxY;
      if (nextT > best) break;

      if (tMaxX < tMaxY) {
        cx += stepX;
        tMaxX = nextTMaxX(cx);
      } else {
        cy += stepY;
        tMaxY = nextTMaxY(cy);
      }
    }

    return best;
  }
}
