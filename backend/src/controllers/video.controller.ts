import type { Request, Response } from "express";

import { AppError } from "../middleware/errors.js";
import { uploadVideoService } from "../services/video.service.js";

export async function uploadVideoController(
  req: Request,
  res: Response
) {
  if (!req.file) {
    throw new AppError(
      400,
      "VIDEO_REQUIRED",
      "Please select a video to upload"
    );
  }

  const video = await uploadVideoService(
    req.file,
    req.body
  );

  res.status(201).json({
    success: true,
    message: "Video uploaded successfully",
    data: video
  });
}
