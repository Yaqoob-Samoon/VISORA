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
