import { moments } from "./moments.js";
import { pool } from "../database/pool.js";

export async function searchScenes(
  embedding: number[],
  limit: number,
  videoId?: string
) {
  const result = await pool.query(`
    WITH ranked_frames AS (
      SELECT
        v.id AS video_id,
        v.title,
        s.id AS scene_id,
        s.scene_number,
        s.start_ms,
        s.end_ms,
        f.timestamp_ms,
        1 - (e.embedding <=> $1::vector) AS similarity

      FROM embeddings e

      JOIN model_versions m
        ON m.id = e.model_id

      JOIN frames f
        ON f.id = e.frame_id

      JOIN scenes s
        ON s.id = f.scene_id

      JOIN videos v
        ON v.id = s.video_id

      WHERE m.name = 'clip-vit-base-patch32'
        AND m.version = '1.0.0'
        AND m.is_active = TRUE
        AND e.dimension = 512
        AND v.status = 'completed'
        AND ($2::uuid IS NULL OR v.id = $2::uuid)
    )

    SELECT
      r.video_id,
      r.title,
      r.scene_id,
      r.scene_number,
      r.start_ms,
      r.end_ms,
      r.timestamp_ms,
      r.similarity,
      prediction.class_name,
      prediction.confidence

    FROM ranked_frames r

    LEFT JOIN LATERAL (
      SELECT
        p.class_name,
        p.confidence

      FROM scene_predictions p

      JOIN model_versions classifier
        ON classifier.id = p.model_id

      WHERE p.scene_id = r.scene_id
        AND p.prediction_rank = 1
        AND classifier.name = 'visora-scene-mlp'
        AND classifier.version IN ('2.0.0','3.0.0')
      ORDER BY (classifier.version = '3.0.0') DESC

      LIMIT 1
    ) prediction ON TRUE

    ORDER BY r.scene_id, r.timestamp_ms
  `, [JSON.stringify(embedding), videoId ?? null]);

  // Provisional CLIP cosine cutoff. Tune on labeled search queries.
  const floor = Number(process.env.VISORA_MIN_SIMILARITY ?? "0.23");
  if (!Number.isFinite(floor) || floor <= 0 || floor > 1) {
    throw new Error("VISORA_MIN_SIMILARITY must be in (0,1]");
  }
  return moments(result.rows, limit, floor).map((row, index) => ({
    rank: index + 1,
    video_id: row.video_id,
    title: row.title,
    scene_id: row.scene_id,
    scene_number: row.scene_number,
    start_ms: Number(row.start_ms),
    end_ms: Number(row.end_ms),
    timestamp_ms: Number(row.timestamp_ms),
    similarity: Number(row.similarity),
    classification: row.class_name
      ? {
          class_name: row.class_name,
          confidence: Number(row.confidence)
        }
      : null,
    thumbnail_url:
      `/api/v1/videos/${row.video_id}/thumbnail`,
    stream_url:
      `/api/v1/videos/${row.video_id}/stream`
  }));
}

export async function saveSearchHistory(
  query: string,
  resultCount: number,
  executionMs: number,
  videoId?: string
) {
  await pool.query(`
    INSERT INTO search_history (
      query_text,
      model_id,
      video_id,
      result_count,
      execution_ms
    )
    SELECT
      $1,
      id,
      $2,
      $3,
      $4
    FROM model_versions
    WHERE name = 'clip-vit-base-patch32'
      AND version = '1.0.0'
      AND is_active = TRUE
  `, [
    query,
    videoId ?? null,
    resultCount,
    Math.round(executionMs)
  ]);
}
