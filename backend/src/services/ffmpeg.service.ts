import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { mkdir, stat, rm } from "node:fs/promises";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { env } from "../config/env.js";
import { AppError } from "../middleware/errors.js";

import type {
  VideoMetadata,
  VideoProbeResult
} from "../types/video.js";

const execute = promisify(execFile);

function parseFPS(value?: string): number {
  if (!value) return 0;

  const [numerator, denominator = "1"] = value.split("/");

  const result = Number(numerator) / Number(denominator);

  return Number.isFinite(result) && result > 0
    ? Number(result.toFixed(3))
    : 0;
}

export async function extractMetadata(
  filePath: string
): Promise<VideoMetadata> {
  const absolutePath = path.resolve(filePath);

  const file = await stat(absolutePath);

  if (!file.isFile() || file.size === 0) {
    throw new AppError(
      400,
      "INVALID_VIDEO",
      "Video file is empty or invalid"
    );
  }

  let probe: VideoProbeResult;

  try {
    const { stdout } = await execute("ffprobe", [
      "-v", "error",
      "-protocol_whitelist", "file",
      "-format_whitelist", "mov,matroska,webm,avi",
      "-print_format", "json",
      "-show_format",
      "-show_streams",
      absolutePath
    ], {
      timeout: 30000,
      maxBuffer: 4 * 1024 * 1024
    });

    probe = JSON.parse(stdout) as VideoProbeResult;
  } catch (error) {
    if (
      error instanceof Error &&
      "code" in error &&
      error.code === "ENOENT"
    ) {
      throw new AppError(
        500,
        "FFPROBE_UNAVAILABLE",
        "Video inspection service unavailable"
      );
    }

    throw new AppError(
      422,
      "VIDEO_PROBE_FAILED",
      "Unable to inspect video file"
    );
  }

  const video = probe.streams?.find(
    stream =>
      stream.codec_type === "video" &&
      stream.disposition?.attached_pic !== 1
  );

  if (!video) {
    throw new AppError(
      422,
      "NO_VIDEO_STREAM",
      "File does not contain a video stream"
    );
  }

  const duration = Number(
    probe.format?.duration ?? video.duration
  );

  const width = Number(video.width);
  const height = Number(video.height);

  const fps =
    parseFPS(video.avg_frame_rate) ||
    parseFPS(video.r_frame_rate);

  if (
    !Number.isFinite(duration) ||
    duration <= 0 ||
    !Number.isInteger(width) ||
    !Number.isInteger(height) ||
    width <= 0 ||
    height <= 0 ||
    fps <= 0
  ) {
    throw new AppError(
      422,
      "INVALID_VIDEO_METADATA",
      "Video metadata is incomplete or invalid"
    );
  }

  return {
    durationMs: Math.max(1, Math.round(duration * 1000)),
    width,
    height,
    fps,
    codec: video.codec_name ?? "unknown",
    format: probe.format.format_name ?? "unknown",
    fileSize: file.size,
    hasAudio: probe.streams.some(
      stream => stream.codec_type === "audio"
    )
  };
}

export async function generateThumbnail(
  filePath: string,
  durationMs: number
): Promise<string> {
  const directory = path.resolve(
    env.THUMBNAIL_STORAGE_PATH
  );

  await mkdir(directory, { recursive: true });

  const filename = `${randomUUID()}.jpg`;
  const output = path.join(directory, filename);

  const timestamp = Math.min(
    durationMs / 1000 * 0.15,
    10
  );

  try {
    await execute("ffmpeg", [
      "-nostdin",
      "-v", "error",
      "-protocol_whitelist", "file",
      "-format_whitelist", "mov,matroska,webm,avi",
      "-ss", timestamp.toFixed(3),
      "-i", path.resolve(filePath),
      "-map", "0:V:0",
      "-frames:v", "1",
      "-vf", "scale=640:360:force_original_aspect_ratio=decrease",
      "-q:v", "3",
      "-n",
      output
    ], {
      timeout: 45000,
      maxBuffer: 2 * 1024 * 1024
    });

    const thumbnail = await stat(output);

    if (thumbnail.size === 0) {
      throw new Error("Empty thumbnail");
    }

    return filename;

  } catch {
    await rm(output, { force: true });

    throw new AppError(
      422,
      "THUMBNAIL_FAILED",
      "Unable to generate video thumbnail"
    );
  }
}
