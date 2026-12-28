import type { PoolClient } from "pg";
import type { AnalysisResult } from "../workers/ml.worker.js";

export interface ProcessingJob {
  id: string;
  video_id: string;
  storage_path: string;
}

export async function claimJob(
  client: PoolClient
): Promise<ProcessingJob | null> {
  await client.query("BEGIN");

  try {
    const result = await client.query<ProcessingJob>(`
      SELECT
        j.id,
        j.video_id,
        v.storage_path
      FROM processing_jobs j
      JOIN videos v ON v.id = j.video_id
      WHERE j.status = 'queued'
      ORDER BY j.created_at
      LIMIT 1
      FOR UPDATE OF j SKIP LOCKED
    `);

    const job = result.rows[0];

    if (!job) {
      await client.query("COMMIT");
      return null;
    }

    await client.query(`
      UPDATE processing_jobs
      SET status = 'running',
          stage = 'initializing',
          progress = 1,
          attempts = attempts + 1,
          started_at = NOW(),
          completed_at = NULL,
          error_message = NULL
      WHERE id = $1
    `, [job.id]);

    await client.query(`
      UPDATE videos
      SET status = 'processing',
          error_message = NULL
      WHERE id = $1
    `, [job.video_id]);

    await client.query("COMMIT");

    return job;

  } catch (error) {
    await client.query("ROLLBACK");
    throw error;
  }
}

export async function updateProgress(
  client: PoolClient,
  jobId: string,
  stage: string,
  progress: number
) {
  await client.query(`
    UPDATE processing_jobs
    SET stage = $2,
        progress = GREATEST(progress, $3)
    WHERE id = $1
    AND status = 'running'
  `, [jobId, stage, progress]);
}

export async function saveAnalysis(
  client: PoolClient,
  job: ProcessingJob,
  result: AnalysisResult
) {
  await client.query("BEGIN");

  try {
    const activeJob = await client.query(`
      SELECT id
      FROM processing_jobs
      WHERE id = $1
      AND status = 'running'
      FOR UPDATE
    `, [job.id]);

    if (activeJob.rowCount !== 1) {
      throw new Error("Job is no longer active");
    }

    if (result.classifier_version !== "3.0.0") {
      throw new Error("Refusing to save unverified classifier results");
    }
    const models = await client.query(`
      SELECT
        c.id AS classifier_id,
        e.id AS encoder_id
      FROM model_versions c
      JOIN model_versions e ON c.encoder_id = e.id
      WHERE c.name = 'visora-scene-mlp'
      AND c.version = '3.0.0'
      AND c.is_active = TRUE
      AND e.name = 'clip-vit-base-patch32'
      AND e.version = '1.0.0'
      AND e.is_active = TRUE
      AND e.embedding_dimension = 512
    `);

    if (models.rowCount !== 1) {
      throw new Error("Active ML models unavailable");
    }

    const classifierId = models.rows[0].classifier_id;
    const encoderId = models.rows[0].encoder_id;

    if (
      !Array.isArray(result.scenes) ||
      result.scenes.length === 0 ||
      result.scenes.length !== result.total_scenes
    ) {
      throw new Error("Invalid scene results");
    }

    let totalFrames = 0;
    let previousEnd = 0;

    for (const scene of result.scenes) {
      if (
        scene.start_ms < previousEnd ||
        scene.end_ms <= scene.start_ms ||
        scene.predictions.length !== 5 ||
        scene.frames.length === 0
      ) {
        throw new Error("Invalid scene structure");
      }

      previousEnd = scene.end_ms;

      const sceneResult = await client.query(`
        INSERT INTO scenes (
          video_id,
          scene_number,
          start_ms,
          end_ms
        )
        VALUES ($1, $2, $3, $4)
        RETURNING id
      `, [
        job.video_id,
        scene.scene_number,
        scene.start_ms,
        scene.end_ms
      ]);

      const sceneId = sceneResult.rows[0].id;

      for (const frame of scene.frames) {
        if (
          frame.embedding.length !== 512 ||
          !frame.embedding.every(Number.isFinite)
        ) {
          throw new Error("Invalid embedding");
        }

        const norm = Math.sqrt(
          frame.embedding.reduce(
            (sum, value) => sum + value * value,
            0
          )
        );

        if (Math.abs(norm - 1) > 0.001) {
          throw new Error("Embedding is not normalized");
        }

        const frameResult = await client.query(`
          INSERT INTO frames (
            scene_id,
            timestamp_ms,
            is_keyframe
          )
          VALUES ($1, $2, $3)
          RETURNING id
        `, [
          sceneId,
          frame.timestamp_ms,
          frame.is_keyframe
        ]);

        await client.query(`
          INSERT INTO embeddings (
            frame_id,
            model_id,
            dimension,
            embedding
          )
          VALUES ($1, $2, 512, $3::vector)
        `, [
          frameResult.rows[0].id,
          encoderId,
          JSON.stringify(frame.embedding)
        ]);

        totalFrames++;
      }

      for (const prediction of scene.predictions) {
        if (
          !Number.isInteger(prediction.class_id) ||
          prediction.class_id < 0 ||
          prediction.class_id >= 365 ||
          !Number.isFinite(prediction.confidence) ||
          prediction.confidence < 0 ||
          prediction.confidence > 1
        ) {
          throw new Error("Invalid classification result");
        }

        await client.query(`
          INSERT INTO scene_predictions (
            scene_id,
            model_id,
            class_id,
            class_name,
            confidence,
            prediction_rank
          )
          VALUES ($1, $2, $3, $4, $5, $6)
        `, [
          sceneId,
          classifierId,
          prediction.class_id,
          prediction.class_name,
          prediction.confidence,
          prediction.rank
        ]);
      }
    }

    if (totalFrames !== result.total_frames_analyzed) {
      throw new Error("Frame count mismatch");
    }

    await client.query(`
      UPDATE processing_jobs
      SET status = 'completed',
          stage = 'completed',
          progress = 100,
          completed_at = NOW(),
          error_message = NULL
      WHERE id = $1
    `, [job.id]);

    await client.query(`
      UPDATE videos
      SET status = 'completed',
          error_message = NULL
      WHERE id = $1
    `, [job.video_id]);

    await client.query("COMMIT");

  } catch (error) {
    await client.query("ROLLBACK");
    throw error;
  }
}

export async function failJob(
  client: PoolClient,
  job: ProcessingJob,
  message: string
) {
  await client.query("BEGIN");

  try {
    const updated = await client.query(`
      UPDATE processing_jobs
      SET status = 'failed',
          stage = 'failed',
          error_message = $2,
          completed_at = NOW()
      WHERE id = $1
      AND status = 'running'
    `, [job.id, message.slice(0, 1000)]);

    if (updated.rowCount === 1) {
      await client.query(`
        UPDATE videos
        SET status = 'failed',
            error_message = $2
        WHERE id = $1
      `, [job.video_id, message.slice(0, 1000)]);
    }

    await client.query("COMMIT");

  } catch (error) {
    await client.query("ROLLBACK");
    throw error;
  }
}
