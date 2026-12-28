import { pool } from "../database/pool.js";

export async function getVideoAnalysis(videoId: string) {
  const result = await pool.query(`
    SELECT
      v.id,
      v.title,
      v.duration_ms,
      v.width,
      v.height,
      v.fps,
      v.file_size,
      v.status,
      v.created_at,

      (
        SELECT COUNT(*)::int
        FROM scenes s
        WHERE s.video_id = v.id
      ) AS total_scenes,

      (
        SELECT COUNT(*)::int
        FROM frames f
        JOIN scenes s ON s.id = f.scene_id
        WHERE s.video_id = v.id
      ) AS total_frames,

      (
        SELECT COUNT(*)::int
        FROM embeddings e
        JOIN frames f ON f.id = e.frame_id
        JOIN scenes s ON s.id = f.scene_id
        WHERE s.video_id = v.id
      ) AS total_embeddings,

      (
        SELECT jsonb_build_object(
          'status', j.status,
          'stage', j.stage,
          'progress', j.progress,
          'attempts', j.attempts,
          'started_at', j.started_at,
          'completed_at', j.completed_at,
          'processing_seconds',
          EXTRACT(EPOCH FROM (j.completed_at - j.started_at))
        )
        FROM processing_jobs j
        WHERE j.video_id = v.id
        ORDER BY j.created_at DESC
        LIMIT 1
      ) AS processing

    FROM videos v
    WHERE v.id = $1
  `, [videoId]);

  const video = result.rows[0];

  if (!video) return null;

  const scenes = await pool.query(`
    SELECT
      s.id,
      s.scene_number,
      s.start_ms,
      s.end_ms,
      s.end_ms - s.start_ms AS duration_ms,

      (
        SELECT COUNT(*)::int
        FROM frames f
        WHERE f.scene_id = s.id
      ) AS frame_count,

      COALESCE((
        SELECT jsonb_agg(
          jsonb_build_object(
            'class_id', p.class_id,
            'class_name', p.class_name,
            'confidence', p.confidence,
            'rank', p.prediction_rank,
            'model', m.name,
            'version', m.version
          )
          ORDER BY p.prediction_rank
        )
        FROM scene_predictions p
        JOIN model_versions m ON m.id = p.model_id
        WHERE p.scene_id = s.id
        AND m.name = 'visora-scene-mlp'
        AND m.version IN ('2.0.0','3.0.0')
        AND (m.version = '3.0.0' OR NOT EXISTS (
          SELECT 1 FROM scene_predictions newer
          JOIN model_versions mv ON mv.id = newer.model_id
          WHERE newer.scene_id = s.id AND mv.name = m.name AND mv.version = '3.0.0'
        ))
      ), '[]'::jsonb) AS predictions,

      COALESCE((
        SELECT jsonb_agg(
          jsonb_build_object(
            'id', f.id,
            'timestamp_ms', f.timestamp_ms,
            'is_keyframe', f.is_keyframe
          )
          ORDER BY f.timestamp_ms
        )
        FROM frames f
        WHERE f.scene_id = s.id
      ), '[]'::jsonb) AS frames

    FROM scenes s

    WHERE s.video_id = $1

    ORDER BY s.scene_number
  `, [videoId]);

  return {
    ...video,
    duration_ms: video.duration_ms === null
      ? null
      : Number(video.duration_ms),
    file_size: Number(video.file_size),
    stream_url: `/api/v1/videos/${video.id}/stream`,
    thumbnail_url: `/api/v1/videos/${video.id}/thumbnail`,

    scenes: scenes.rows.map(scene => ({
      ...scene,
      start_ms: Number(scene.start_ms),
      end_ms: Number(scene.end_ms),
      duration_ms: Number(scene.duration_ms)
    }))
  };
}
