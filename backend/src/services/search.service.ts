import { MLWorker } from "../workers/ml.worker.js";

import {
  searchScenes,
  saveSearchHistory
} from "../repositories/search.repository.js";

import { AppError } from "../middleware/errors.js";
import { pool } from "../database/pool.js";

export const searchWorker = new MLWorker();

let pendingSearches = 0;
let queue: Promise<void> = Promise.resolve();

async function encodeQuery(query: string) {
  if (pendingSearches >= 10) {
    throw new AppError(
      503,
      "SEARCH_BUSY",
      "Search service is busy. Please try again."
    );
  }

  pendingSearches++;

  const task = queue.then(
    () => searchWorker.encodeText(query)
  );

  queue = task.then(
    () => undefined,
    () => undefined
  );

  try {
    return await task;
  } finally {
    pendingSearches--;
  }
}

export async function semanticSearch(
  query: string,
  limit: number,
  videoId?: string
) {
  const started = performance.now();

  if (videoId) {
    const video = await pool.query(
      "SELECT id FROM videos WHERE id = $1",
      [videoId]
    );

    if (video.rowCount !== 1) {
      throw new AppError(
        404,
        "VIDEO_NOT_FOUND",
        "Video does not exist"
      );
    }
  }

  const embedding = await encodeQuery(query);

  const results = await searchScenes(
    embedding,
    limit,
    videoId
  );

  const executionMs = performance.now() - started;

  await saveSearchHistory(
    query,
    results.length,
    executionMs,
    videoId
  );

  return {
    query,
    result_count: results.length,
    execution_ms: Math.round(executionMs),
    results
  };
}
