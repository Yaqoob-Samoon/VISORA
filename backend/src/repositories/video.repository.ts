import { pool } from "../database/pool.js";
import type { VideoMetadata } from "../types/video.js";

interface CreateVideoInput {
  title: string;
  originalFilename: string;
  storagePath: string;
  thumbnailPath: string;
  mimeType: string;
  metadata: VideoMetadata;
}

export async function createVideoWithJob(input: CreateVideoInput) {
  const client = await pool.connect();

  try {
    await client.query("BEGIN");

    const videoResult = await client.query(`
      INSERT INTO videos (
        title,
        original_filename,
        storage_path,
        thumbnail_path,
        mime_type,
        file_size,
        duration_ms,
        width,
        height,
        fps,
        status
      )
      VALUES (
        $1, $2, $3, $4, $5,
        $6, $7, $8, $9, $10,
        'queued'
      )
      RETURNING
        id,
        title,
        original_filename,
        mime_type,
        file_size,
        duration_ms,
        width,
        height,
        fps,
        status,
        created_at
    `, [
      input.title,
      input.originalFilename,
      input.storagePath,
      input.thumbnailPath,
      input.mimeType,
      input.metadata.fileSize,
      input.metadata.durationMs,
      input.metadata.width,
      input.metadata.height,
      input.metadata.fps
    ]);

    const video = videoResult.rows[0];

    const jobResult = await client.query(`
      INSERT INTO processing_jobs (
        video_id,
        status,
        stage,
        progress
      )
      VALUES ($1, 'queued', 'waiting', 0)
      RETURNING id, status, stage, progress
    `, [video.id]);

    await client.query("COMMIT");

    return {
      ...video,
      file_size: Number(video.file_size),
      duration_ms: Number(video.duration_ms),
      job: {
        ...jobResult.rows[0],
        progress: Number(jobResult.rows[0].progress)
      }
    };

  } catch (error) {
    await client.query("ROLLBACK");
    throw error;
  } finally {
    client.release();
  }
}

export async function listVideos(
  page: number,
  limit: number,
  search?: string
) {
  const offset = (page - 1) * limit;
  const pattern = `%${search ?? ""}%`;

  const result = await pool.query(`
    SELECT
      id,
      title,
      original_filename,
      mime_type,
      file_size,
      duration_ms,
      width,
      height,
      fps,
      status,
      created_at,
      updated_at
    FROM videos
    WHERE title ILIKE $1
    ORDER BY created_at DESC, id DESC
    LIMIT $2 OFFSET $3
  `, [pattern, limit, offset]);

  const count = await pool.query(`
    SELECT COUNT(*) AS total
    FROM videos
    WHERE title ILIKE $1
  `, [pattern]);

  const total = Number(count.rows[0].total);

  return {
    videos: result.rows.map(video => ({
      ...video,
      file_size: Number(video.file_size),
      duration_ms: video.duration_ms === null
        ? null
        : Number(video.duration_ms),
      thumbnail_url: `/api/v1/videos/${video.id}/thumbnail`,
      stream_url: `/api/v1/videos/${video.id}/stream`
    })),
    pagination: {
      page,
      limit,
      total,
      total_pages: Math.ceil(total / limit)
    }
  };
}

export async function findVideoById(id: string) {
  const result = await pool.query(`
    SELECT *
    FROM videos
    WHERE id = $1
  `, [id]);

  return result.rows[0] ?? null;
}

export async function findVideoStatus(id: string) {
  const result = await pool.query(`
    SELECT
      v.id,
      v.status AS video_status,
      j.id AS job_id,
      j.status AS job_status,
      j.stage,
      j.progress,
      j.started_at,
      j.completed_at,
      j.updated_at
    FROM videos v
    LEFT JOIN LATERAL (
      SELECT *
      FROM processing_jobs
      WHERE video_id = v.id
      ORDER BY created_at DESC, id DESC
      LIMIT 1
    ) j ON TRUE
    WHERE v.id = $1
  `, [id]);

  const row = result.rows[0];

  if (!row) return null;

  return {
    ...row,
    progress: row.progress === null
      ? null
      : Number(row.progress)
  };
}
