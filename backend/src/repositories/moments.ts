type Frame = {
  video_id: string; title: string; scene_id: string; scene_number: number;
  start_ms: number; end_ms: number; timestamp_ms: number; similarity: number;
  class_name: string | null; confidence: number | null
}

// Rows are chronological within a scene. Never bridge a rejected frame.
export function moments(rows: Frame[], limit: number, floor: number) {
  const out: Frame[] = [];
  let current: Frame | undefined;
  for (let i = 0; i < rows.length; i++) {
    const f = rows[i]!;
    const t = Number(f.timestamp_ms);
    const score = Number(f.similarity);
    if (!Number.isFinite(score) || score < floor || t < f.start_ms || t >= f.end_ms) {
      current = undefined;
      continue;
    }
    const before = rows[i-1], after = rows[i+1];
    const left = before?.scene_id === f.scene_id ? Number(before.timestamp_ms) : -Infinity;
    const right = after?.scene_id === f.scene_id ? Number(after.timestamp_ms) : Infinity;
    const start = Math.max(Number(f.start_ms), t-1000, Math.ceil((left+t)/2));
    const end = Math.min(Number(f.end_ms), t+1000, Math.ceil((right+t)/2));
    if (!current || current.scene_id !== f.scene_id || t-left > 2000) {
      current = {...f, start_ms:start, end_ms:end, timestamp_ms:t, similarity:score};
      out.push(current);
    } else {
      current.end_ms = end;
      if (score > current.similarity) {
        current.similarity = score;
        current.timestamp_ms = t;
      }
    }
  }
  return out.sort((a,b) => b.similarity-a.similarity || a.start_ms-b.start_ms).slice(0,limit);
}
