import multer from "multer";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { mkdirSync } from "node:fs";
import type { RequestHandler } from "express";

import { env } from "../config/env.js";
import { AppError } from "./errors.js";

const directory = path.resolve(env.VIDEO_STORAGE_PATH);

mkdirSync(directory, { recursive: true });

const formats = new Set([
  ".mp4", ".mov", ".avi", ".mkv", ".webm"
]);

const storage = multer.diskStorage({
  destination: directory,

  filename: (_req, file, callback) => {
    const extension = path.extname(file.originalname).toLowerCase();
    callback(null, `${randomUUID()}${extension}`);
  }
});

const upload = multer({
  storage,

  limits: {
    fileSize: 2 * 1024 * 1024 * 1024,
    files: 1,
    fields: 5,
    fieldSize: 4096,
    parts: 6
  },

  fileFilter: (_req, file, callback) => {
    const extension = path.extname(file.originalname).toLowerCase();

    if (!formats.has(extension)) {
      return callback(
        new AppError(
          415,
          "UNSUPPORTED_FORMAT",
          "Supported formats are MP4, MOV, AVI, MKV and WebM"
        )
      );
    }

    callback(null, true);
  }
}).single("video");

export const uploadVideo: RequestHandler = (req, res, next) => {
  upload(req, res, (error: unknown) => {
    if (error instanceof multer.MulterError) {
      if (error.code === "LIMIT_FILE_SIZE") {
        return next(
          new AppError(413, "FILE_TOO_LARGE", "Maximum video size is 2 GiB")
        );
      }

      return next(
        new AppError(400, "UPLOAD_ERROR", error.message)
      );
    }

    next(error);
  });
};
