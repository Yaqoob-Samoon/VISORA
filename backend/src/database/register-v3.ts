import { readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import path from "node:path";
import { pool } from "./pool.js";
import { env } from "../config/env.js";

const root = path.resolve(env.ML_ARTIFACTS_PATH);
const base = "models/checkpoints/visora_v3/fusion/mlp";
const folder = "metrics/v3_final_test";
const load = async (file: string) => JSON.parse(await readFile(path.join(root, file), "utf8"));
const check = (ok: boolean, msg: string) => { if (!ok) throw new Error(msg); };

async function main() {
  const mode = process.argv[2] ?? "--check";
  check(["--check","--activate","--restore-v2"].includes(mode), "Invalid mode");
  const restore = mode === "--restore-v2";
  const version = restore ? "2.0.0" : "3.0.0";
  const client = await pool.connect();
  try {
    await client.query("BEGIN");
    const lock = await client.query("SELECT pg_try_advisory_xact_lock(87654321) AS ok");
    check(lock.rows[0].ok, "Stop the queue worker first");
    const encoder = await client.query(`
      SELECT id FROM model_versions WHERE name='clip-vit-base-patch32'
      AND version='1.0.0' AND is_active AND embedding_dimension=512 FOR SHARE`);
    check(encoder.rowCount === 1, "Active CLIP encoder missing");
    const encoderId = encoder.rows[0].id;
    if (!restore) {
      const h = await load(base + "/history.json");
      const id = await load(folder + "/evaluation_identity.json");
      const t = await load(folder + "/test_metrics.json");
      const hash = createHash("sha256").update(await readFile(path.join(root,base,"best.pt"))).digest("hex");
      const cfg = h.identity.config;
      check(h.done === true && !h.identity.smoke && h.identity.encoder === "fusion"
        && h.identity.engine_version === 3 && cfg.input_dim === 1280 && cfg.num_classes === 365
        && h.identity.dataset === id.dataset_fingerprint && hash === id.checkpoint_sha256
        && h.best_epoch === 20 && id.best_epoch === 20 && t.best_epoch === 20,
        "Checkpoint, history or evaluation identity mismatch");
      check(t.split === "test" && t.samples === 178010 && t.classes === 365
        && t.correct_predictions === 102075 && t.incorrect_predictions === 75935
        && Math.abs(t.accuracy - 102075 / 178010) < 1e-9
        && t.accuracy <= t.top3 && t.top3 <= t.top5 && t.top5 <= 1,
        "Unexpected held-out results");
      const val = h.history[h.best_epoch - 1].validation;
      check(Math.abs(val.macro_f1 - 0.565808893911127) < 1e-8, "Unexpected validation F1");
      let seconds = 0;
      for (const row of h.history) {
        check(Number.isFinite(row.seconds) && row.seconds >= 0, "Invalid training time");
        seconds += row.seconds;
      }
      const config = {...cfg, checkpoint_sha256: hash, search_dimension: 512,
        encoders: ["openai/clip-vit-base-patch32","facebook/dinov2-base"],
        dino_revision: "f9e44c814b77203eaa57a6bdbbd535f21ede1415"};
      await client.query(`
        INSERT INTO model_versions(name,version,model_type,architecture,encoder_id,
          artifact_path,configuration,is_active)
        VALUES ('visora-scene-mlp','3.0.0','classifier','Fusion MLP',$1,$2,$3::jsonb,false)
        ON CONFLICT (name,version) DO NOTHING`, [encoderId,base+"/best.pt",JSON.stringify(config)]);
      const m = await client.query(`
        SELECT id FROM model_versions WHERE name='visora-scene-mlp' AND version='3.0.0'
        AND encoder_id=$1 AND configuration=$2::jsonb AND artifact_path=$3 FOR UPDATE`,
        [encoderId,JSON.stringify(config),base+"/best.pt"]);
      check(m.rowCount === 1, "Conflicting V3 registry entry");
      const modelId = m.rows[0].id;
      await client.query(`
        INSERT INTO experiments(model_id,experiment_name,dataset,training_samples,validation_samples,
          test_samples,epochs,best_epoch,hyperparameters,validation_metrics,test_metrics,
          training_history,training_seconds)
        VALUES ($1,'visora_v3_fusion','Places365',1424072,178009,178010,$2,20,
          $3::jsonb,$4::jsonb,$5::jsonb,$6::jsonb,$7)
        ON CONFLICT (model_id,experiment_name) DO NOTHING`,
        [modelId,h.history.length,JSON.stringify(cfg),JSON.stringify(val),
         JSON.stringify(t),JSON.stringify(h.history),seconds]);
      const saved = await client.query(`
        SELECT id FROM experiments WHERE model_id=$1 AND experiment_name='visora_v3_fusion'
        AND test_metrics=$2::jsonb AND validation_metrics=$3::jsonb AND training_history=$4::jsonb`,
        [modelId,JSON.stringify(t),JSON.stringify(val),JSON.stringify(h.history)]);
      check(saved.rowCount === 1, "Conflicting experiment record");
    }
    const update = await client.query(`
      UPDATE model_versions SET is_active=(version=$1)
      WHERE name='visora-scene-mlp' AND version IN ('2.0.0','3.0.0')
      AND encoder_id=$2 RETURNING version,is_active`,[version,encoderId]);
    check(update.rows.some(row => row.version === version && row.is_active), "Model missing");
    if (mode === "--check") {
      await client.query("ROLLBACK");
      console.log("PASS: V3 registration verified and rolled back");
    } else {
      await client.query("COMMIT");
      console.log("Active classifier:",version);
    }
  } catch (err) {
    await client.query("ROLLBACK");
    throw err;
  } finally { client.release(); }
}
main().catch(err => {console.error(err); process.exitCode = 1;}).finally(() => pool.end());
