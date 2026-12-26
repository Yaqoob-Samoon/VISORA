import type { Request, Response } from "express";
import path from "node:path";
import { stat } from "node:fs/promises";

import { env } from "../config/env.js";
import { AppError } from "../middleware/errors.js";

import {
  listVideos,
  findVideoById,
  findVideoStatus
} from "../repositories/video.repository.js";

import {
  videoIdSchema,
  videoListSchema
} from "../validators/video.validator.js";

async function requireVideo(req: Request) {
  const { id } = videoIdSchema.parse(req.params);
  const video = await findVideoById(id);

  if (!video) {
    throw new AppError(
      404,
      "VIDEO_NOT_FOUND",
      "Video does not exist"
    );
  }

  return video;
}

export async function getVideos(
  req: Request,
  res: Response
) {
  const { page, limit, search } = videoListSchema.parse(req.query);

  const result = await listVideos(page, limit, search);

  res.json({
    success: true,
    data: result
  });
}

export async function getVideo(
  req: Request,
  res: Response
) {
  const video = await requireVideo(req);

  res.json({
    success: true,
    data: {
      id: video.id,
      title: video.title,
      original_filename: video.original_filename,
      mime_type: video.mime_type,
      file_size: Number(video.file_size),
      duration_ms: video.duration_ms === null
        ? null
        : Number(video.duration_ms),
      width: video.width,
      height: video.height,
      fps: video.fps,
      status: video.status,
      created_at: video.created_at,
      updated_at: video.updated_at,
      thumbnail_url: `/api/v1/videos/${video.id}/thumbnail`,
      stream_url: `/api/v1/videos/${video.id}/stream`
    }
  });
}

export async function getVideoStatus(
  req: Request,
  res: Response
) {
  const { id } = videoIdSchema.parse(req.params);

  const status = await findVideoStatus(id);

  if (!status) {
    throw new AppError(
      404,
      "VIDEO_NOT_FOUND",
      "Video does not exist"
    );
  }

  res.json({
    success: true,
    data: status
  });
}

async function mediaPath(
  directory: string,
  filename: string
) {
  if (
    !filename ||
    filename !== path.basename(filename) ||
    filename === "." ||
    filename === ".."
  ) {
    throw new AppError(
      404,
      "MEDIA_NOT_FOUND",
      "Media file unavailable"
    );
  }

  const location = path.resolve(directory, filename);

  const file = await stat(location).catch(() => null);

  if (!file?.isFile()) {
    throw new AppError(
      404,
      "MEDIA_NOT_FOUND",
      "Media file unavailable"
    );
  }

  return location;
}

export async function streamVideo(
  req: Request,
  res: Response
) {
  const video = await requireVideo(req);

  const location = await mediaPath(
    env.VIDEO_STORAGE_PATH,
    video.storage_path
  );

  res.setHeader("Content-Type", video.mime_type);
  res.setHeader("Content-Disposition", "inline");
  res.setHeader("Cross-Origin-Resource-Policy", "cross-origin");

  res.sendFile(location, {
    acceptRanges: true,
    cacheControl: true,
    maxAge: 0
  });
}

export async function getThumbnail(
  req: Request,
  res: Response
) {
  const video = await requireVideo(req);

  const location = await mediaPath(
    env.THUMBNAIL_STORAGE_PATH,
    video.thumbnail_path
  );

  res.setHeader("Content-Type", "image/jpeg");
  res.setHeader("Cross-Origin-Resource-Policy", "cross-origin");

  res.sendFile(location, {
    maxAge: "1h"
  });
}
