import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";

import { env } from "../config/env.js";
import { pool } from "../database/pool.js";
import { mlWorker } from "./ml.worker.js";

import {
  claimJob,
  updateProgress,
  saveAnalysis,
  failJob
} from "../repositories/processing.repository.js";

let stopping = false;

process.on("SIGINT", () => {
  console.log("\nStopping after current job...");
  stopping = true;
});

process.on("SIGTERM", () => {
  stopping = true;
});

async function main() {
  const client = await pool.connect();

  client.on("error", error => {
    console.error("Queue database connection lost:", error.message);
    stopping = true;
  });

  try {
    console.log("========================================");
    console.log("VISORA - VIDEO PROCESSING QUEUE");
    console.log("========================================");

    const lock = await client.query(`
      SELECT pg_try_advisory_lock(87654321) AS acquired
    `);

    if (!lock.rows[0].acquired) {
      throw new Error("Another VISORA queue worker is running");
    }

    const registry = await client.query(`
      SELECT id FROM model_versions WHERE name='visora-scene-mlp'
      AND version='3.0.0' AND is_active
    `);
    if (registry.rowCount !== 1) throw new Error("Activate Fusion V3 before starting queue");

    const recovered = await client.query(`
      WITH recovered AS (
        UPDATE processing_jobs
        SET status = 'queued',
            stage = 'recovered',
            progress = 0,
            started_at = NULL,
            completed_at = NULL
        WHERE status = 'running'
        RETURNING video_id
      )
      UPDATE videos
      SET status = 'queued'
      WHERE id IN (SELECT video_id FROM recovered)
    `);

    console.log("Recovered jobs:", recovered.rowCount);

    await mlWorker.start();

    console.log("Processing queue is ready.");
    console.log("Waiting for uploaded videos...");

    while (!stopping) {
      const job = await claimJob(client);

      if (!job) {
        await delay(2000);
        continue;
      }

      console.log("\n========================================");
      console.log("Processing video:", job.video_id);
      console.log("Job:", job.id);

      const started = Date.now();

      try {
        if (
          job.storage_path !== path.basename(job.storage_path) ||
          !/^[a-f0-9-]{36}\.(mp4|mov|avi|mkv|webm)$/i.test(
            job.storage_path
          )
        ) {
          throw new Error("Invalid video storage path");
        }

        const videoPath = path.resolve(
          env.VIDEO_STORAGE_PATH,
          job.storage_path
        );

        let progressWrites = Promise.resolve();
        let progressError: unknown;
        let lastProgress = 0;

        const result = await mlWorker.analyze(
          videoPath,
          progress => {
            if (
              !Number.isFinite(progress.progress) ||
              progress.progress < lastProgress + 1 ||
              progress.progress > 95
            ) {
              return;
            }

            lastProgress = progress.progress;

            console.log(
              `[${progress.progress}%] ${progress.stage}`
            );

            progressWrites = progressWrites
              .then(() => updateProgress(
                client,
                job.id,
                progress.stage,
                progress.progress
              ))
              .catch(error => {
                progressError = error;
              });
          }
        );

        await progressWrites;

        if (progressError) {
          throw progressError;
        }

        await updateProgress(
          client,
          job.id,
          "saving_results",
          98
        );

        await saveAnalysis(client, job, result);

        console.log("[100%] COMPLETED");
        console.log("Scenes:", result.total_scenes);
        console.log("Frames:", result.total_frames_analyzed);
        console.log("Embeddings:", result.total_frames_analyzed);
        console.log("Predictions:", result.total_scenes * 5);
        console.log("Duration:", Date.now() - started, "ms");

      } catch (error) {
        const message = error instanceof Error
          ? error.message
          : "Unknown processing failure";

        console.error("Processing failed:", message);

        await failJob(client, job, message);
      }

      console.log("Waiting for uploaded videos...");
    }

  } finally {
    try {
      await mlWorker.shutdown();
    } finally {
      client.release(true);
      await pool.end();
    }
  }
}

main().catch(error => {
  console.error("Queue worker failed:", error);
  process.exitCode = 1;
});
