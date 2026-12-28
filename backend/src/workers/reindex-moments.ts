import path from "node:path";
import { pool } from "../database/pool.js";
import { env } from "../config/env.js";
import { mlWorker } from "./ml.worker.js";

// Append only missing search frames. Preserve original predictions, keys and bookmarks.
async function run() {
  const write = process.argv[2] === "--apply";
  const db = await pool.connect();
  try {
    if (!(await db.query("SELECT pg_try_advisory_lock(87654321) AS ok")).rows[0].ok)
      throw new Error("Stop the processing queue first");
    const enc = await db.query(`SELECT id FROM model_versions WHERE name='clip-vit-base-patch32'
      AND version='1.0.0' AND is_active AND embedding_dimension=512`);
    if (enc.rowCount !== 1) throw new Error("CLIP encoder unavailable");
    const videos = await db.query("SELECT id,storage_path FROM videos WHERE status='completed' ORDER BY id");
    console.log(write ? "Apply" : "Dry run", videos.rows.length, "videos");
    if (!videos.rows.length) return;
    await mlWorker.start();
    for (const v of videos.rows) {
      if (!/^[a-f0-9-]{36}\.(mp4|mov|avi|mkv|webm)$/i.test(v.storage_path))
        throw new Error("Unexpected stored video filename");
      const result = await mlWorker.analyze(path.resolve(env.VIDEO_STORAGE_PATH,v.storage_path));
      await db.query("BEGIN");
      try {
        const saved = await db.query("SELECT * FROM scenes WHERE video_id=$1 ORDER BY scene_number FOR UPDATE",[v.id]);
        if (saved.rows.length !== result.scenes.length) throw new Error("Scene count changed");
        let added = 0;
        for (const scene of result.scenes) {
          const s = saved.rows[scene.scene_number];
          if (!s || Number(s.start_ms)!==scene.start_ms || Number(s.end_ms)!==scene.end_ms)
            throw new Error("Scene boundaries changed");
          for (const f of scene.frames) {
            const norm = Math.hypot(...f.embedding);
            if (f.embedding.length!==512 || !Number.isFinite(norm) || Math.abs(norm-1)>0.001)
              throw new Error("Invalid CLIP embedding");
            const args = [s.id, f.timestamp_ms];
            await db.query(`INSERT INTO frames(scene_id,timestamp_ms,is_keyframe)
              VALUES ($1,$2,false) ON CONFLICT (scene_id,timestamp_ms) DO NOTHING`,args);
            const ins = await db.query(`INSERT INTO embeddings(frame_id,model_id,dimension,embedding)
              SELECT id,$3,512,$4::vector FROM frames WHERE scene_id=$1 AND timestamp_ms=$2
              ON CONFLICT (frame_id,model_id) DO NOTHING`,[...args,enc.rows[0].id,JSON.stringify(f.embedding)]);
            added += ins.rowCount ?? 0;
          }
        }
        await db.query(write ? "COMMIT" : "ROLLBACK");
        console.log(v.id, added, write ? "embeddings added" : "potential additions (rolled back)");
      } catch (error) { await db.query("ROLLBACK"); throw error; }
    }
  } finally { db.release(true); }
}
run().catch(err=>{console.error(err);process.exitCode=1;}).finally(async()=>{
  try { await mlWorker.shutdown(); } finally { await pool.end(); }
});
