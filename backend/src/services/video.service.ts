import path from "node:path";
import { rm } from "node:fs/promises";

import { env } from "../config/env.js";
import { AppError } from "../middleware/errors.js";
import { uploadVideoSchema } from "../validators/video.validator.js";
import { createVideoWithJob } from "../repositories/video.repository.js";

import {
  extractMetadata,
  generateThumbnail
} from "./ffmpeg.service.js";

const formats: Record<string, {
  mime: string;
  container: string;
}> = {
  ".mp4": { mime: "video/mp4", container: "mp4" },
  ".mov": { mime: "video/quicktime", container: "mov" },
  ".avi": { mime: "video/x-msvideo", container: "avi" },
  ".mkv": { mime: "video/x-matroska", container: "matroska" },
  ".webm": { mime: "video/webm", container: "webm" }
};

export async function uploadVideoService(
  file: Express.Multer.File,
  body: unknown
) {
  let thumbnail: string | undefined;

  try {
    const validated = uploadVideoSchema.parse(body);

    const metadata = await extractMetadata(file.path);

    const extension = path.extname(file.originalname).toLowerCase();
    const format = formats[extension];

    if (
      !format ||
      !metadata.format.split(",").includes(format.container)
    ) {
      throw new AppError(
        415,
        "INVALID_CONTAINER",
        "Video container is incompatible with its extension"
      );
    }

    const title = validated.title ||
      path.parse(file.originalname).name.trim().slice(0, 200) ||
      "Untitled video";

    thumbnail = await generateThumbnail(
      file.path,
      metadata.durationMs
    );

    const video = await createVideoWithJob({
      title,
      originalFilename: file.originalname,
      storagePath: file.filename,
      thumbnailPath: thumbnail,
      mimeType: format.mime,
      metadata
    });

    return video;

  } catch (error) {
    const cleanup = [
      rm(file.path, { force: true })
    ];

    if (thumbnail) {
      cleanup.push(
        rm(
          path.resolve(env.THUMBNAIL_STORAGE_PATH, thumbnail),
          { force: true }
        )
      );
    }

    const results = await Promise.allSettled(cleanup);

    for (const result of results) {
      if (result.status === "rejected") {
        console.error("File cleanup failed:", result.reason);
      }
    }

    throw error;
  }
}
